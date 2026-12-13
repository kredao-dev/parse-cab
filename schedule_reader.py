"""Чтение ячеек таблицы расписания через VLM.

Модуль получает готовую сетку (`schedule_grid.Grid`) и читает:

* названия групп в шапке — одним запросом на весь лист;
* каждую строку пары — отдельным запросом по паре «предмет | ауд».

Почему по ячейке, а не по всему листу: на фотографии 1280 px шириной колонка
«Ауд» занимает ~28 px, а рукописная цифра — ~12 px. На целом листе модель их
не различает и путает строки. Вырезанная и увеличенная ячейка решает обе
проблемы — модель видит и текст предмета, и оба кабинета рядом.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import rooms
from schedule_grid import Grid, Group, Row

# Подмена похожих символов, которые рукописный текст даёт вместо цифр.
ROOM_LOOKALIKES = str.maketrans(
    {
        "O": "0", "o": "0", "О": "0", "о": "0",
        "З": "3", "з": "3", "Z": "3",
        "Ч": "4", "ч": "4",
        "S": "5", "s": "5",
        "Б": "6", "б": "6", "b": "6",
        "У": "4", "у": "4",
        "В": "8", "B": "8",
        "9": "9",
    }
)
ROOM_RE = re.compile(r"^\d{1,3}(?:/[1-9])?$")

CELL_PROMPT = """Ты читаешь одну ячейку расписания колледжа.

Слева — колонка «Предмет, вид занятия, преподаватель». В ней может быть одна
или две записи; записи подгрупп начинаются с «1.» и «2.».
Справа, за красной полосой, — колонка «Ауд» с КАБИНЕТАМИ. Кабинет может быть
напечатан (как «86/4», «44/4») или написан от руки ручкой — наклонно,
перечёркнуто, выше или ниже центра, иногда прямо на линии рамки.

Верни строго JSON без пояснений:
{"items": [{"text": "<предмет, вид занятия, преподаватель>", "room": "<кабинет или пусто>"}]}

Правила:
- Порядок items — сверху вниз, как записи в левой колонке.
- Кабинет — номер, иногда с номером корпуса через косую черту:
  «43/4» значит кабинет 43 в 4 корпусе. Пиши так же: «21», «86/4», «10/3».
  Не превращай «43/4» в «434» и не отбрасывай корпус.
- Кабинет читай и в правой колонке, и в конце левого текста.
- Печатный прочерк «-» — не кабинет: если от руки ничего не написано, оставь "".
- Если справа два числа, верхнее относится к первой записи, нижнее — ко второй.
- Не придумывай кабинет, которого не видно."""

ROOMS_PROMPT = """На картинке колонка «Ауд» из расписания колледжа — одна или несколько строк.
Кабинет пишут от руки ручкой (наклонно, иногда бледно) или печатают.
Формат «43/4» значит кабинет 43 в 4 корпусе; пиши так же.
Печатный прочерк «-» кабинетом не является.

Выпиши ВСЕ кабинеты сверху вниз.
Ответ строго JSON без пояснений: {"rooms": ["21", "59"]}
Если кабинетов нет — {"rooms": []}."""

LABEL_PROMPT = """Ты читаешь шапку таблицы расписания колледжа.

Красные вертикальные линии делят шапку на колонки групп. В каждой колонке
напечатан код группы: например «11ВР», «21ИСР», «111Ю», «32ПКД».
Сверху напечатана дата: «День - Суббота, 12.12.2026».

Верни строго JSON без пояснений:
{"date": "ДД.ММ.ГГГГ или пусто", "labels": ["код первой колонки", "код второй колонки", ...]}

Правила:
- labels — слева направо, ровно столько элементов, сколько красных полос-колонок.
- Пиши код так, как напечатано, без пробелов.
- Если код колонки не читается, поставь пустую строку."""


# ---------------------------------------------------------------------------
# Подготовка изображений
# ---------------------------------------------------------------------------


def enhance(image: np.ndarray, target_height: int = 420, mode: str = "soft") -> np.ndarray:
    """Увеличивает и подтягивает контраст так, чтобы штрихи ручки были видны.

    mode="soft"     — мягко: печатный текст и ручка остаются серыми;
    mode="contrast" — растяжка по процентилям: бледная ручка становится тёмной;
    mode="hard"     — чёрно-белая бинаризация для самых слабых штрихов.
    """
    if image.size == 0:
        return image
    h, w = image.shape[:2]
    scale = max(2.0, min(8.0, target_height / max(1, h)))
    enlarged = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)

    if mode == "hard":
        flat = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4)).apply(gray)
        _, out = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    elif mode == "contrast":
        low, high = np.percentile(gray, 4), np.percentile(gray, 96)
        if high - low < 8:
            low, high = float(gray.min()), float(gray.max())
        stretched = np.clip((gray.astype(np.float32) - low) * 255.0 / max(1.0, high - low), 0, 255)
        flat = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(stretched.astype(np.uint8))
        out = np.power(flat / 255.0, 0.75) * 255
        out = out.astype(np.uint8)
    else:
        flat = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        out = cv2.addWeighted(gray, 0.6, flat, 0.4, 0)

    blurred = cv2.GaussianBlur(out, (0, 0), 1.2)
    out = cv2.addWeighted(out, 1.5, blurred, -0.5, 0)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def cell_pair_image(
    grid: Grid,
    group: Group,
    row: Row,
    target_height: int = 420,
    mode: str = "soft",
) -> np.ndarray:
    """Пара «предмет | ауд» одной строки, с красной разделительной полосой."""
    x0 = group.subject.x0 if group.subject else group.label_span[0]
    x1 = group.subject.x1 if group.subject else group.label_span[1]
    subject = grid.crop(x0 + 1, row.y0 + 1, x1, row.y1 - 1)
    subject = enhance(subject, target_height, mode)
    if group.aud is None:
        return subject
    # Кабинет часто пишут «на границе» — берём окно пошире с обеих сторон.
    aud = grid.crop(group.aud.x0 - 8, row.y0, group.aud.x1 + 5, row.y1)
    aud = enhance(aud, target_height, mode)
    aud = cv2.copyMakeBorder(aud, 0, 0, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    height = max(subject.shape[0], aud.shape[0])
    subject = _fit_height(subject, height)
    aud = _fit_height(aud, height)
    separator = np.full((height, 8, 3), (0, 0, 255), np.uint8)
    return np.hstack([subject, separator, aud])


def aud_cell_image(grid: Grid, group: Group, row: Row, target_height: int = 340, mode: str = "soft") -> np.ndarray:
    """Только колонка «Ауд»: когда текст пары уже известен из API, он не нужен."""
    if group.aud is None:
        x0 = group.subject.x0 if group.subject else group.label_span[0]
        x1 = group.subject.x1 if group.subject else group.label_span[1]
        crop = grid.crop(x0 + 1, row.y0 + 1, x1, row.y1 - 1)
    else:
        crop = grid.crop(group.aud.x0 - 8, row.y0, group.aud.x1 + 5, row.y1)
    return enhance(crop, target_height, mode)


def _fit_height(image: np.ndarray, height: int) -> np.ndarray:
    if image.shape[0] == height:
        return image
    return cv2.resize(image, (image.shape[1], height), interpolation=cv2.INTER_CUBIC)


def header_area(grid: Grid) -> tuple[int, int]:
    """Вертикальные границы шапки: от верха таблицы до первой пары."""
    bottom = grid.rows[0].y0
    row_height = max(1.0, float(np.median([r.height for r in grid.rows])))
    # Шапка бывает и в три строки (дата + код + «Предмет/Ауд»), поэтому берём
    # с запасом: лишнее модель просто проигнорирует.
    top = int(max(0, bottom - row_height * 3.0))
    return top, bottom


def date_strip(grid: Grid, target_height: int = 220) -> np.ndarray:
    """Верхняя полоса листа: там напечатана дата «День - Суббота, 12.12.2026»."""
    top, bottom = header_area(grid)
    strip = grid.crop(grid.table[0], top, grid.table[2], bottom)
    return enhance(strip, target_height)


def label_crop(grid: Grid, group: Group, target_height: int = 200, mode: str = "soft") -> np.ndarray:
    """Фрагмент шапки над одной колонкой — чтобы прочитать код группы."""
    top, bottom = header_area(grid)
    x0, x1 = group.label_span
    crop = grid.crop(x0, top, x1, bottom)
    return enhance(crop, target_height, mode)


LABEL_ONE_PROMPT = """Это фрагмент шапки таблицы расписания колледжа — верхняя часть одной
колонки. Где-то в нём напечатан код группы: например «11ВР», «21ИСР», «111Ю»,
«32ПКД». Иногда рядом стоит звёздочка, косая черта или подчёркивание.

Верни строго JSON: {"label": "<код группы>"} — только код, без слов и пробелов.
Если кода не видно: {"label": ""}."""

DATE_PROMPT = """Это верхняя часть листа с расписанием колледжа. Где-то в ней напечатана
строка вида «День - Суббота, 12.12.2026».

Верни строго JSON: {"date": "ДД.ММ.ГГГГ"}. Если даты не видно: {"date": ""}."""


# ---------------------------------------------------------------------------
# Разбор ответов модели
# ---------------------------------------------------------------------------


def normalize_room(value: Any) -> tuple[str, int, str]:
    """Возвращает (кабинет, штраф к уверенности, замечание).

    Кабинет приводится к формату колледжа: «43/4» — 43-й кабинет в 4 корпусе.
    Мусор и несколько чисел в одной ячейке снижают уверенность, а не роняют
    ответ: лучше показать «82» с пометкой, чем пусто.
    """
    raw = str(value or "").strip()
    if not raw:
        return "", 0, ""
    room = rooms.parse_room(raw)
    if room is None:
        return "", 0, ""

    text = room.format()
    if not room.number:
        return text, -25, "нечисловой кабинет"

    numbers = re.findall(r"\d{1,3}", raw)
    if len(numbers) > 1 and "/" not in room.format():
        return text, -20, "в ответе несколько чисел, взято первое"
    if "/" in raw and "/" not in text:
        return text, -20, "дробь не похожа на «кабинет/корпус»"
    if room.number and not room.corpus and len(room.number) == 3:
        # В колледже трёхзначные кабинеты пишут с корпусом: 203/3. Голое «203»
        # чаще всего потерянный корпус или склейка — лучше показать с пометкой.
        return text, -10, "трёхзначный номер без корпуса — проверьте"
    if raw.strip().lower() != text:
        return text, -8, "кабинет нормализован"
    return text, 0, ""


GROUP_CODE_RE = re.compile(r"\b[А-ЯЁA-Z]{1,5}[- ]?\d{1,3}\b|\b\d{1,3}[- ]?[А-ЯЁA-Z]{1,5}\b")


def guess_group_code(text: str) -> str:
    """Достаёт код группы из свободного ответа модели."""
    cleaned = (text or "").replace("`", " ").strip()
    match = GROUP_CODE_RE.search(cleaned)
    return match.group(0).replace(" ", "") if match else ""


def guess_date(text: str) -> str:
    match = re.search(r"\d{1,2}\.\d{1,2}\.\d{2,4}", text or "")
    return match.group(0) if match else ""


def parse_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return {}
    return {}


# ---------------------------------------------------------------------------
# Клиент модели
# ---------------------------------------------------------------------------


@dataclass
class CellRead:
    items: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class VlmReader:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        cache_dir: Path | None = None,
        use_cache: bool = True,
        temperature: float = 0.0,
        retries: int = 2,
        verbose: bool = True,
        fallback_models: Sequence[str] = (),
    ) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.use_cache = use_cache and cache_dir is not None
        self.temperature = temperature
        self.retries = retries
        self.verbose = verbose
        self.fallback_models = [name for name in fallback_models if name and name != model]
        self.used_models: set[str] = set()
        self.primary_failures = 0
        self.primary_blocked = False
        self._lock = threading.RLock()
        self.calls = 0
        self.cache_hits = 0
        self.cost_rub = 0.0

    # -- служебное ---------------------------------------------------------

    def _log(self, message: str) -> None:
        if self.verbose:
            with self._lock:
                print(message, file=__import__("sys").stderr, flush=True)

    def _cache_path(self, image: np.ndarray, prompt: str) -> Path | None:
        if not self.use_cache or self.cache_dir is None:
            return None
        payload = image.tobytes() + prompt.encode("utf-8") + self.model.encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()[:32]
        return self.cache_dir / f"{digest}.json"

    def _ask(self, image: np.ndarray, prompt: str, max_tokens: int = 1200) -> str:
        cache_path = self._cache_path(image, prompt)
        if cache_path is not None and cache_path.is_file():
            try:
                self.cache_hits += 1
                return json.loads(cache_path.read_text(encoding="utf-8")).get("content", "")
            except (json.JSONDecodeError, OSError):
                pass

        ok, buffer = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("не удалось закодировать изображение")
        data_url = "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode()

        last_error: Exception | None = None
        if self.primary_blocked and self.fallback_models:
            models = list(self.fallback_models)
        else:
            models = [self.model] + self.fallback_models
        for model in models:
            for attempt in range(self.retries + 1):
                try:
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": prompt},
                                    {"type": "image_url", "image_url": {"url": data_url}},
                                ],
                            }
                        ],
                        temperature=self.temperature,
                        max_tokens=max_tokens,
                    )
                    content = response.choices[0].message.content or ""
                    with self._lock:
                        self.calls += 1
                        self.used_models.add(model)
                        cost = getattr(response.usage, "cost_rub", None)
                        if cost:
                            self.cost_rub += float(cost)
                    if model != self.model:
                        self._log(f"  ответила запасная модель {model}")
                    if cache_path is not None:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        cache_path.write_text(
                            json.dumps(
                                {"prompt": prompt[:400], "content": content, "model": model},
                                ensure_ascii=False,
                            ),
                            encoding="utf-8",
                        )
                    return content
                except Exception as exc:  # noqa: BLE001 - сеть бывает разной
                    last_error = exc
                    if model == self.model:
                        with self._lock:
                            self.primary_failures += 1
                            if self.primary_failures >= 2 and self.fallback_models and not self.primary_blocked:
                                self.primary_blocked = True
                                self._log(f"  {self.model} недоступна — дальше работаю на {self.fallback_models[0]}")
                    time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"модель не ответила: {last_error}")

    # -- шапка -------------------------------------------------------------

    def read_group_list(self, grid: Grid) -> list[str]:
        """Коды групп из заголовка листа: «- 21Б, 22Б, 23Б…».

        Заголовок напечатан крупно, поэтому читается даже на мелких снимках,
        где коды в шапке таблицы уже не разобрать.
        """
        top = grid.table[1]
        crop = grid.crop(0, 0, grid.image.shape[1], max(40, top))
        image = enhance(crop, 260)
        prompt = (
            "В заголовке листа перечислены группы, например «- 21Б, 22Б, 23Б, 31Б».\n"
            'Верни строго JSON: {"groups": ["21Б", "22Б", ...]} — слева направо, как напечатано.'
        )
        answer = self._ask(image, prompt, 300)
        payload = parse_json(answer)
        raw = payload.get("groups")
        if not isinstance(raw, list):
            return []
        return [str(item).strip() for item in raw if str(item).strip()]

    def read_header(self, grid: Grid) -> tuple[str, list[str]]:
        """Дата и коды групп. Группы читаются по одной: в общей шапке модель путает колонки."""
        date = ""
        try:
            answer = self._ask(date_strip(grid), DATE_PROMPT, 120)
            payload = parse_json(answer)
            date = str(payload.get("date") or "").strip() or guess_date(answer)
        except RuntimeError as exc:
            self._log(f"  дата не прочитана: {exc}")

        # Сначала пробуем заголовок листа: там группы перечислены крупно.
        labels = self.read_group_list(grid)
        if len(labels) > len(grid.groups):
            # Обычно крайняя колонка обрезана кадром: заголовок перечисляет
            # больше групп, чем видно колонок.
            labels = labels[: len(grid.groups)]
        elif len(labels) < len(grid.groups):
            labels = []
        if not labels:
            for group in grid.groups:
                try:
                    labels.append(self._read_label(grid, group))
                except RuntimeError:
                    labels.append("")

        # Если по одной колонке коды почти не читаются (мелкий снимок),
        # пробуем один раз прочитать всю строку кодов целиком.
        if sum(1 for label in labels if label) <= len(labels) // 2:
            whole = self._read_labels_strip(grid)
            if sum(1 for label in whole if label) > sum(1 for label in labels if label):
                labels = whole

        # Одинаковые коды в разных колонках — почти всегда ошибка чтения.
        # Перечитываем такие колонки на контрастном варианте.
        seen: dict[str, int] = {}
        for index, label in enumerate(labels):
            key = re.sub(r"[^А-ЯЁA-Z0-9]", "", label.upper())
            if not key:
                continue
            if key in seen:
                try:
                    labels[index] = self._read_label(grid, grid.groups[index], mode="contrast")
                except RuntimeError:
                    pass
            else:
                seen[key] = index
        return date, labels

    def read_label_from_options(self, grid: Grid, group: Group, options: Sequence[str]) -> str:
        """Перечитывает код колонки с подсказкой: какие коды ещё не заняты.

        Нужен, когда модель прочитала две колонки одинаково: выбирать уже
        прочитанное нельзя, поэтому ей показывают оставшиеся варианты.
        """
        if not options:
            return ""
        top, bottom = header_area(grid)
        x0, x1 = group.label_span
        crop = grid.crop(max(0, x0 - 6), top, x1 + 6, bottom).copy()
        for x in (x0, x1):
            cv2.line(crop, (x - max(0, x0 - 6), 0), (x - max(0, x0 - 6), crop.shape[0]), (0, 0, 255), 2)
        image = enhance(crop, 200)
        prompt = (
            "Это шапка одной колонки расписания (между красными линиями). Найди код группы.\n"
            "Код — один из списка, другие колонки листа уже прочитаны:\n"
            + ", ".join(options)
            + "\nВерни строго JSON: {\"label\": \"<код из списка>\"}"
        )
        answer = self._ask(image, prompt, 120)
        payload = parse_json(answer)
        return str(payload.get("label") or "").strip() or guess_group_code(answer)

    def _read_labels_strip(self, grid: Grid) -> list[str]:
        """Читает коды всех групп одной полосой шапки."""
        top, bottom = header_area(grid)
        strip = grid.crop(grid.table[0], top, grid.table[2], bottom).copy()
        for group in grid.groups:
            for x in group.label_span:
                cv2.line(strip, (x - grid.table[0], 0), (x - grid.table[0], strip.shape[0]), (0, 0, 255), 2)
        image = enhance(strip, 340)
        prompt = (
            "Шапка расписания колледжа. Красные линии делят её на колонки групп.\n"
            "Верни строго JSON: {\"labels\": [\"код 1\", \"код 2\", ...]} — слева направо, "
            f"ровно {len(grid.groups)} элементов. Пустая строка, если код не виден."
        )
        answer = self._ask(image, prompt, 400)
        payload = parse_json(answer)
        raw = payload.get("labels")
        if isinstance(raw, list):
            return [str(x).strip() for x in raw][: len(grid.groups)]
        return [""] * len(grid.groups)

    def _read_label(self, grid: Grid, group: Group, mode: str = "soft") -> str:
        crop = label_crop(grid, group, mode=mode)
        answer = self._ask(crop, LABEL_ONE_PROMPT, 120)
        payload = parse_json(answer)
        label = str(payload.get("label") or "").strip()
        return label or guess_group_code(answer)

    # -- ячейка ------------------------------------------------------------

    def _read_items(self, image: np.ndarray) -> list[dict[str, Any]]:
        content = self._ask(image, CELL_PROMPT, max_tokens=900)
        payload = parse_json(content)
        items = payload.get("items")
        if not isinstance(items, list):
            return []
        return [item for item in items if isinstance(item, dict)]

    def read_rooms(self, grid: Grid, group: Group, row: Row, mode: str = "soft") -> CellRead:
        """Читает только кабинеты (колонка «Ауд»), без текста предмета."""
        result = CellRead()
        answer = self._ask(aud_cell_image(grid, group, row, mode=mode), ROOMS_PROMPT, 400)
        payload = parse_json(answer)
        rooms = payload.get("rooms")
        if not isinstance(rooms, list):
            result.notes.append("модель вернула не JSON")
            return result
        for raw in rooms:
            room, penalty, note = normalize_room(raw)
            result.items.append(
                {
                    "text": "",
                    "room": room,
                    "confidence": max(0, min(100, 88 + penalty)) if room else 0,
                    "note": note,
                }
            )
        return result

    def read_cell(self, grid: Grid, group: Group, row: Row, mode: str = "soft", aud_only: bool = False) -> CellRead:
        if aud_only:
            return self.read_rooms(grid, group, row, mode=mode)
        if mode != "soft":
            items = self._read_items(cell_pair_image(grid, group, row, mode=mode))
            result = CellRead()
            for item in items:
                room, penalty, note = normalize_room(item.get("room"))
                result.items.append(
                    {
                        "text": str(item.get("text") or "").strip(),
                        "room": room,
                        "confidence": max(0, min(100, 88 + penalty)) if room else 0,
                        "note": note,
                    }
                )
            return result
        """Читает строку пары. При необходимости — вторым, контрастным вариантом.

        Мягкий вариант хорошо видит печатный текст и большинство кабинетов.
        Если кабинет не прочитан, а в колонке «Ауд» есть штрихи, пробуем
        контрастный вариант: бледная ручка иногда видна только там.
        """
        result = CellRead()
        soft = self._read_items(cell_pair_image(grid, group, row, mode="soft"))
        if not soft:
            result.notes.append("модель вернула не JSON")
            return result

        missing = any(not normalize_room(item.get("room"))[0] for item in soft)
        contrast = (
            self._read_items(cell_pair_image(grid, group, row, mode="contrast")) if missing else []
        )

        for index, item in enumerate(soft):
            text = str(item.get("text") or "").strip()
            room, penalty, note = normalize_room(item.get("room"))
            confidence = 88 + penalty
            if missing:
                peer = contrast[index] if index < len(contrast) else {}
                peer_room = normalize_room(peer.get("room"))[0] if peer else ""
                if peer_room and not room:
                    room = peer_room
                    confidence = 70
                    note = (note + "; " if note else "") + "виден только в контрастном варианте"
                elif peer_room and room and peer_room != room:
                    confidence = 50
                    note = (note + "; " if note else "") + f"варианты расходятся: {room} / {peer_room}"
            if not room:
                confidence = 0
            result.items.append(
                {
                    "text": text,
                    "room": room,
                    "confidence": max(0, min(100, confidence)),
                    "note": note,
                }
            )
        return result


# ---------------------------------------------------------------------------
# Разбор текста предмета
# ---------------------------------------------------------------------------


def split_subject(text: str) -> tuple[str, str, str, str]:
    """«1. УП.08 (практика) Маслова Н. А.» -> (номер, предмет, вид занятия, преподаватель)."""
    value = text.strip()
    number = ""
    match = re.match(r"^(\d)\s*[.)]?\s*", value)
    if match:
        number = match.group(1)
        value = value[match.end():].strip()
    kind = ""
    kind_match = re.search(r"\(([^)]*)\)", value)
    if kind_match:
        kind = kind_match.group(1).strip()
        value = (value[: kind_match.start()] + " " + value[kind_match.end():]).strip()
    teacher = ""
    teacher_match = re.search(r"([А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ]\.\s*[А-ЯЁ]\.?)?)\s*$", value)
    if teacher_match and len(teacher_match.group(1)) > 4:
        teacher = teacher_match.group(1).strip()
        value = value[: teacher_match.start()].strip()
    value = re.sub(r"\s+", " ", value).strip(" .,;")
    return number, value, kind, teacher
