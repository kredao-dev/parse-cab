#!/usr/bin/env python3
"""Распознавание расписания занятий по фотографиям.

Пайплайн:
1. ImageMagick поднимает уровни (белый фон, контраст, резкость).
2. Из API берётся список допустимых групп (без преподавателей).
3. Polza.ai (OpenAI-совместимый API) сам находит группы на листе, сопоставляет
   их с кандидатами и читает печатные пары и рукописные кабинеты.
4. Результат собирается в JSON-массив формата ожидаемого.json:
   по объекту на каждую распознанную группу (+ client_confidence).

Подробности запуска: README.md
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_BASE_URL = "https://polza.ai/api/v1"
DEFAULT_MODEL = "openai/gpt-4o"
DEFAULT_CLIENTS_URL = "https://app.omsktec.ru/api/schedule/clients"
DEFAULT_CONTRAST = "1%x2%"
DEFAULT_RESIZE = 200
PROMPT_VERSION = "v3"
CLIENTS_TTL = 24 * 3600

# Группа выглядит как «ИСР-42», «ПК-11», «ТЭ-21». Фамилии преподавателей
# («Абилова Т. Н.») и прочие надписи под этот шаблон не попадают.
GROUP_RE = re.compile(r"^[А-ЯЁA-Z]{1,5}-\d{1,3}$")

IMAGE_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
}
SKIP_DIRS = {".venv", "preprocessed", "out", ".cache", "__pycache__", ".git"}


# ---------------------------------------------------------------------------
# .env и настройки окружения
# ---------------------------------------------------------------------------


def load_dotenv(path: Path | str = ".env") -> None:
    """Простой загрузчик .env без внешних зависимостей.

    Уже установленные переменные окружения имеют приоритет.
    """
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def env_first(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return default


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------


def natural_key(path: Path) -> list[Any]:
    """Сортировка 1.jpg, 2.jpg, 10.jpg (а не 1, 10, 2)."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\u00a0", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def clean_location(value: Any) -> str:
    """Аккуратно чистит кабинет, не меняя его смысл."""
    text = clean_text(value)
    text = re.sub(r"^[\-–—:;,.]+|[\-–—:;,.]+$", "", text).strip()
    return text


def is_false(value: Any) -> bool:
    if value is False:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"false", "0", "no", "нет"}
    if isinstance(value, (int, float)):
        return value == 0
    return False


def parse_confidence(value: Any) -> int:
    if value is None or value == "":
        return 0
    if isinstance(value, str):
        match = re.search(r"-?\d+(?:[.,]\d+)?", value)
        if not match:
            return 0
        number = float(match.group(0).replace(",", "."))
    else:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0
    if 0 < number <= 1:
        number *= 100
    return max(0, min(100, int(round(number))))


def looks_like_date(value: str) -> bool:
    value = value.strip()
    return bool(
        re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)
        or re.fullmatch(r"\d{1,2}[./]\d{1,2}[./]\d{2,4}", value)
    )


def normalize_date(value: Any) -> str:
    """Приводит дату к YYYY-MM-DD, если это возможно."""
    text = clean_text(value)
    if not text:
        return ""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text
    match = re.fullmatch(r"(\d{1,2})[./](\d{1,2})[./](\d{2,4})", text)
    if match:
        day, month, year = match.groups()
        if len(year) == 2:
            year = "20" + year
        return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    return text


def short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def die(message: str, code: int = 1) -> None:
    log(f"Ошибка: {message}")
    raise SystemExit(code)


# ---------------------------------------------------------------------------
# Кандидаты групп из API
# ---------------------------------------------------------------------------


def group_canonical(text: str) -> tuple[str, str]:
    """Канонический вид группы: (буквы, цифры).

    Позволяет сопоставить «42ИСР» и «ИСР-42» — порядок частей не важен.
    """
    upper = clean_text(text).upper()
    letters = "".join(ch for ch in upper if ch.isalpha())
    digits = "".join(ch for ch in upper if ch.isdigit())
    return letters, digits


def extract_groups_from_clients(payload: Any) -> list[str]:
    """Достаёт только группы из ответа API, отсекая преподавателей и прочее."""
    if isinstance(payload, dict):
        raw = (
            payload.get("groups")
            or payload.get("clients")
            or payload.get("group")
            or []
        )
    elif isinstance(payload, list):
        raw = payload
    else:
        raw = []

    result: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            item = (
                item.get("name")
                or item.get("group")
                or item.get("title")
                or item.get("client")
                or ""
            )
        text = clean_text(item).upper()
        if not text:
            continue
        # Оставляем только строки вида «ИСР-42», без фамилий и прочего мусора.
        if GROUP_RE.match(text) and text not in result:
            result.append(text)
    result.sort()
    return result


def load_clients_file(path: Path) -> list[str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        die(f"не удалось прочитать --clients-file: {exc}")
    groups = extract_groups_from_clients(payload)
    if not groups:
        die("в --clients-file нет групп вида «ИСР-42»")
    log(f"Кандидаты групп: {len(groups)} (из {path})")
    return groups


def fetch_candidate_groups(
    url: str,
    cache_dir: Path,
    *,
    ttl: float = CLIENTS_TTL,
    refresh: bool = False,
    timeout: float = 30.0,
) -> list[str]:
    """Загружает список групп из API с кэшем; при сбое отдаёт старый кэш."""
    cache_path = cache_dir / f"clients_{short_hash(url)}.json"
    cached: dict[str, Any] | None = None
    if cache_path.is_file():
        try:
            value = json.loads(cache_path.read_text(encoding="utf-8"))
            cached = value if isinstance(value, dict) else None
        except (OSError, json.JSONDecodeError):
            cached = None

    now = time.time()
    if not refresh and cached:
        age = now - float(cached.get("fetched_at", 0) or 0)
        groups = cached.get("groups")
        if age < ttl and isinstance(groups, list) and groups:
            log(f"Кандидаты групп: {len(groups)} (из кэша)")
            return [str(group) for group in groups]

    try:
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "parse-cab/0.1",
            },
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        groups = extract_groups_from_clients(payload)
        if not groups:
            raise ValueError("в ответе API не найдено групп вида «ИСР-42»")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {"fetched_at": now, "url": url, "groups": groups},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        log(f"Кандидаты групп: {len(groups)} (загружено с {url})")
        return groups
    except Exception as exc:  # noqa: BLE001 - сеть не должна ронять разбор
        groups = cached.get("groups") if cached else None
        if isinstance(groups, list) and groups:
            log(f"Не удалось обновить список групп ({exc}); использую кэш")
            return [str(group) for group in groups]
        log(f"Не удалось получить список групп ({exc}); работаю без кандидатов")
        return []


def resolve_group_name(
    raw: str, candidates: Sequence[str]
) -> tuple[str, bool]:
    """Сопоставляет прочитанную метку с кандидатом. Возвращает (имя, найдено)."""
    text = clean_text(raw).upper().replace(" ", "")
    if not text:
        return "", False
    for candidate in candidates:
        if text == candidate.upper():
            return candidate.upper(), True
    canonical = group_canonical(text)
    if canonical[0] or canonical[1]:
        for candidate in candidates:
            if group_canonical(candidate) == canonical:
                return candidate.upper(), True
    return text, False


# ---------------------------------------------------------------------------
# Препроцессинг ImageMagick
# ---------------------------------------------------------------------------


def find_magick() -> str:
    for program in ("magick", "convert"):
        path = shutil.which(program)
        if path:
            return path
    die("не найден ImageMagick (magick/convert). Установите его и повторите запуск.")


def run_magick(
    magick: str, args: Sequence[str], input_path: Path, output_path: Path
) -> None:
    command = [magick, str(input_path), *args, str(output_path)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        details = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(
            f"ImageMagick не смог обработать {input_path.name}: {details}"
        )


@dataclass
class PreprocessOptions:
    resize: int = DEFAULT_RESIZE
    contrast: str = DEFAULT_CONTRAST
    hard: bool = False
    header_crop: bool = True
    hard_contrast: str = "3%x6%"
    hard_gamma: str = "0.85"


def safe_stem(path: Path) -> str:
    stem = re.sub(r"[^\w.-]+", "_", path.stem, flags=re.UNICODE)
    return f"{stem}_{short_hash(str(path.resolve()))}"


def preprocess_image(
    magick: str,
    image_path: Path,
    output_dir: Path,
    options: PreprocessOptions,
) -> dict[str, Path]:
    """Создаёт цветной и ч/б варианты с поднятыми уровнями."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = safe_stem(image_path)
    variant_paths: dict[str, Path] = {}

    color_path = output_dir / f"{prefix}_color.png"
    run_magick(
        magick,
        [
            "-auto-orient",
            "-resize",
            f"{options.resize}%",
            "-colorspace",
            "sRGB",
            "-contrast-stretch",
            options.contrast,
            "-modulate",
            "100,110",
            "-unsharp",
            "0x1+0.6+0.02",
        ],
        image_path,
        color_path,
    )
    variant_paths["color"] = color_path

    gray_path = output_dir / f"{prefix}_gray.png"
    run_magick(
        magick,
        [
            "-auto-orient",
            "-resize",
            f"{options.resize}%",
            "-colorspace",
            "Gray",
            "-contrast-stretch",
            options.contrast,
            "-unsharp",
            "0x1+0.8+0.02",
        ],
        image_path,
        gray_path,
    )
    variant_paths["gray"] = gray_path

    if options.header_crop:
        # Увеличенная шапка помогает найти метки групп среди соседних колонок.
        header_path = output_dir / f"{prefix}_header.png"
        run_magick(
            magick,
            [
                "-auto-orient",
                "-resize",
                f"{options.resize}%",
                "-crop",
                "100%x25%+0+0",
                "+repage",
                "-colorspace",
                "Gray",
                "-contrast-stretch",
                options.contrast,
                "-unsharp",
                "0x1+0.8+0.02",
            ],
            image_path,
            header_path,
        )
        variant_paths["header"] = header_path

    if options.hard:
        hard_path = output_dir / f"{prefix}_hard.png"
        run_magick(
            magick,
            [
                "-auto-orient",
                "-resize",
                f"{options.resize}%",
                "-colorspace",
                "Gray",
                "-contrast-stretch",
                options.hard_contrast,
                "-gamma",
                options.hard_gamma,
                "-unsharp",
                "0x1+1.0+0.02",
            ],
            image_path,
            hard_path,
        )
        variant_paths["hard"] = hard_path

    return variant_paths


# ---------------------------------------------------------------------------
# Промпт и вызов модели
# ---------------------------------------------------------------------------


SYSTEM_PROMPT = """Ты — очень внимательный OCR-ассистент. Ты распознаёшь фотографии
расписания занятий. Отвечай только корректным JSON без markdown и пояснений."""


def format_candidates(candidates: Sequence[str]) -> str:
    if not candidates:
        return "(список недоступен — читай код группы так, как напечатано)"
    return ", ".join(candidates)


def build_user_prompt(
    target_group: str,
    date: str,
    candidates: Sequence[str],
) -> str:
    date_hint = date or "(не задана)"
    if target_group:
        target = (
            f"Целевая группа: {target_group}. Нужна ТОЛЬКО её колонка; "
            "остальные группы не возвращай."
        )
    else:
        target = (
            "Целевая группа не задана. Верни ВСЕ группы, расписание которых "
            "видно на листе, — по одному элементу на колонку."
        )

    return f"""На изображениях — печатное расписание занятий на один день. Лист может содержать
расписание НЕСКОЛЬКИХ групп, каждая в своей колонке.

Список допустимых групп (кандидатов) из внешней системы:
{format_candidates(candidates)}

Тебе дают несколько вариантов одной и той же страницы:
1) цветной вариант с поднятыми уровнями;
2) ч/б высококонтрастный вариант;
3) увеличенный фрагмент шапки — используй его, чтобы точнее прочитать метки групп;
4) иногда дополнительный «жёсткий» вариант для бледных рукописных пометок.

Кабинеты вписаны от руки (ручка или карандаш): они могут быть в правой колонке, рядом
с предметом, над/под строкой, на полях, с префиксом «каб.», «ауд.», «к.», просто числом
или числом с буквой. Именно рукописные кабинеты нужно распознать максимально внимательно.

{target}

Верни JSON строго такой структуры:
{{
  "date": "YYYY-MM-DD или null",
  "weekday": "строка или null",
  "groups": [
    {{
      "group": "ИСР-42",
      "group_confidence": 0,
      "group_label_seen": "как выглядит метка группы на листе",
      "lessons": [
        {{
          "number": 1,
          "time": "08:45 - 10:15 или null",
          "items": [
            {{
              "subgroup": "подпись подгруппы или null",
              "subject": "предмет или null",
              "type": "лекция/практика/... или null",
              "teacher": "преподаватель или null",
              "location": "кабинет как написано, или пустая строка",
              "raw_location_text": "что именно видно в месте кабинета",
              "confidence": 0
            }}
          ]
        }}
      ]
    }}
  ],
  "warnings": ["что вызвало сомнение"]
}}

Правила:
1. Сначала прочитай метку группы в шапке каждой колонки. Метка может быть записана
   как «42ИСР», «ИСР-42», «ИСР 42», «21ИСР» и т.п. Сопоставь её с одним из кандидатов:
   порядок букв и цифр может отличаться, «42ИСР» = «ИСР-42».
2. НЕ путай группы с фамилиями преподавателей и другими надписями. Группа — это
   буквы-цифры без точек, например «ИСР-42», «ПК-11», «ТЭ-21». Фамилии содержат точки
   и пробелы («Абилова Т. Н.») — это НЕ группа.
3. Для каждой найденной группы читай только её колонку: предметы, преподавателей,
   подгруппы и рукописные кабинеты. Не бери данные из соседних колонок.
4. group — имя группы из списка кандидатов (например «ИСР-42»). Если метка не совпала
   ни с одним кандидатом, верни то, что видно, и добавь warning.
5. group_confidence — целое 0–100: насколько уверенно метка на листе соответствует
   выбранному кандидату. 90–100 — однозначно; 70–89 — вероятно; 40–69 — сомнительно;
   1–39 — догадка; 0 — метка не читается.
6. Если колонка группы не читается или её нет на листе — не добавляй её в groups,
   а при целевой группе верни groups = [] и warning.
7. Внутри группы найди все строки расписания и сгруппируй их по номеру пары.
   Если номер пары не виден — определи порядок сверху вниз и пронумеруй с 1.
8. Несколько строк под одним номером — это подгруппы/параллельные занятия. Каждая
   строка — отдельный элемент items. Не склеивай строки с разными кабинетами,
   преподавателями или подписями подгрупп. Сохраняй порядок сверху вниз.
9. Если у двух подгрупп одинаковый кабинет, но это две разные строки — верни два
   элемента. Полностью идентичный дубль одной строки без признака подгруппы — один.
10. Ищи подписи подгрупп: «1 подгруппа», «2 подгруппа», «I/II», «а/б», «ин.яз.» и т.п.
    Если подписи нет — subgroup = null, но порядок строк всё равно сохраняй.
11. Кабинет — только рукописная пометка. Не путай его с номером пары, временем,
    номером группы, количеством человек, датой. Если сомневаешься — снижай confidence.
12. Внимательно различай похожие символы: 3/8, 1/7, 5/6, 0/6, 9/4, буквы «а», «б», «в».
13. location — аккуратно очищенный текст, как написано (например, «каб. 305», «412а»,
    «305/412»). Если кабинет не виден вообще — пустая строка.
14. confidence — целое 0–100 и относится ТОЛЬКО к чтению кабинета:
    90–100 — однозначно читается; 70–89 — вероятно; 40–69 — сомнительно;
    1–39 — догадка; 0 — кабинет отсутствует или не читается.
15. Не выдумывай. Если кабинет читается частично — дай наиболее вероятное прочтение
    с низким confidence и добавь предупреждение в warnings.
16. Игнорируй тени, пальцы, телефон, фон за пределами листа. Учитывай только расписание.
17. time — как написано на листе. subject/teacher — печатный текст, он помогает привязать
    рукописный кабинет к нужной строке.
18. Верни только JSON, без markdown, без комментариев."""


def image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("в ответе модели нет JSON-объекта")
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("ответ модели — не JSON-объект")
    return value


def create_completion(
    client: Any,
    model: str,
    variants: dict[str, Path],
    target_group: str,
    date: str,
    candidates: Sequence[str],
) -> str:
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": build_user_prompt(target_group, date, candidates),
        }
    ]
    for label, path in variants.items():
        if label == "header":
            note = (
                "Фрагмент шапки той же страницы (увеличен). Нужен для чтения "
                "меток групп; данные пар бери с полного изображения."
            )
        else:
            note = f"Вариант изображения: {label}"
        content.append({"type": "text", "text": note})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": image_data_url(path), "detail": "high"},
            }
        )

    request: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        "temperature": 0,
        "max_tokens": 8192,
    }

    try:
        completion = client.chat.completions.create(
            **request, response_format={"type": "json_object"}
        )
    except Exception as exc:  # noqa: BLE001 - нужен fallback для провайдера
        message = str(exc).lower()
        if "response_format" in message or "json_object" in message:
            log("  провайдер не принял response_format, повторяю без него")
            completion = client.chat.completions.create(**request)
        else:
            raise

    if not completion.choices:
        raise RuntimeError("модель вернула пустой ответ")
    text = completion.choices[0].message.content
    if isinstance(text, list):
        text = "".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in text
        )
    if not text:
        raise RuntimeError("модель вернула пустой content")
    return str(text)


# ---------------------------------------------------------------------------
# Кэш ответов
# ---------------------------------------------------------------------------


def cache_key(
    image_path: Path,
    model: str,
    variant_names: Iterable[str],
    preprocess: PreprocessOptions,
    target_group: str,
    date: str,
    candidates: Sequence[str],
) -> str:
    parts = [
        file_sha256(image_path),
        model,
        PROMPT_VERSION,
        target_group.upper(),
        date,
        short_hash("\n".join(candidates)),
        ",".join(sorted(variant_names)),
        str(preprocess.resize),
        preprocess.contrast,
        str(preprocess.hard),
        str(preprocess.header_crop),
        preprocess.hard_contrast,
        preprocess.hard_gamma,
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def read_cache(cache_dir: Path, key: str) -> str | None:
    path = cache_dir / f"{key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        content = data.get("content")
        return content if isinstance(content, str) else None
    except (OSError, json.JSONDecodeError):
        return None


def write_cache(
    cache_dir: Path, key: str, content: str, meta: dict[str, Any]
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    path.write_text(
        json.dumps(
            {"content": content, "meta": meta},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Нормализация ответа модели
# ---------------------------------------------------------------------------


def normalize_items(
    raw_items: Any, raw_lesson: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    if not isinstance(raw_items, list):
        raw_items = []
        if raw_lesson is not None and raw_lesson.get("location") is not None:
            raw_items = [raw_lesson]

    items: list[dict[str, Any]] = []
    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            continue
        location = clean_location(
            raw_item.get("location")
            or raw_item.get("room")
            or raw_item.get("cabinet")
            or ""
        )
        confidence = parse_confidence(raw_item.get("confidence"))
        if not location:
            confidence = 0
        subject = clean_text(raw_item.get("subject"))
        subgroup = clean_text(raw_item.get("subgroup"))
        if not location and not subject and not subgroup:
            continue
        items.append(
            {
                "subgroup": subgroup or None,
                "subject": subject or None,
                "type": clean_text(raw_item.get("type")) or None,
                "teacher": clean_text(raw_item.get("teacher")) or None,
                "location": location,
                "raw_location_text": clean_text(
                    raw_item.get("raw_location_text")
                ),
                "confidence": confidence,
            }
        )
    return items


def normalize_lesson_rows(raw_lessons: Any) -> list[dict[str, Any]]:
    """Один список строк -> список пар, склеенных по номеру."""
    if not isinstance(raw_lessons, list):
        return []

    merged: dict[int, dict[str, Any]] = {}
    order: list[int] = []
    auto_number = 0

    for raw_lesson in raw_lessons:
        if not isinstance(raw_lesson, dict):
            continue

        raw_number = raw_lesson.get("number")
        try:
            number = int(raw_number)
        except (TypeError, ValueError):
            auto_number += 1
            number = auto_number

        items = normalize_items(raw_lesson.get("items"), raw_lesson)
        if not items:
            continue

        if number not in merged:
            merged[number] = {
                "number": number,
                "time": clean_text(raw_lesson.get("time")) or None,
                "items": [],
            }
            order.append(number)
        if not merged[number].get("time"):
            merged[number]["time"] = clean_text(raw_lesson.get("time")) or None
        merged[number]["items"].extend(items)

    return [merged[number] for number in sorted(order)]


def page_group_entries(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    """Возвращает группы со страницы, поддерживая новый и старый формат."""
    groups = parsed.get("groups")
    if isinstance(groups, list):
        return [entry for entry in groups if isinstance(entry, dict)]

    # Совместимость со старым ответом, где группа была на верхнем уровне.
    if "lessons" in parsed:
        return [
            {
                "group": parsed.get("group"),
                "group_confidence": parsed.get("group_confidence"),
                "group_label_seen": parsed.get("group_label_seen"),
                "group_found": parsed.get("group_found", True),
                "lessons": parsed.get("lessons"),
            }
        ]
    return []


def build_group_result(
    group: str,
    confidence: int,
    date: str,
    lessons: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "client_name": group,
        "client_confidence": confidence,
        "schedule": {
            "date": date,
            "lessons": [
                {
                    "number": lesson["number"],
                    "items": [
                        {
                            "location": item["location"],
                            "confidence": item["confidence"],
                        }
                        for item in lesson["items"]
                    ],
                }
                for lesson in lessons
            ],
        },
    }


def dedupe_warnings(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = clean_text(value)
        if text and text not in result:
            result.append(text)
    return result


def build_group_warnings(
    group: str,
    confidence: int,
    matched: bool,
    labels: Iterable[str],
    lessons: Sequence[dict[str, Any]],
    page_warnings: Iterable[str],
) -> list[str]:
    warnings: list[str] = list(page_warnings)

    if confidence and confidence < 70:
        warnings.append(
            f"низкая уверенность в группе «{group}»: {confidence}%"
        )
    if not matched:
        seen = ", ".join(sorted(set(labels))) or "—"
        warnings.append(
            f"группа «{group}» не найдена среди кандидатов (видно на листе: {seen})"
        )

    for lesson in lessons:
        for index, item in enumerate(lesson["items"], start=1):
            if not item["location"]:
                warnings.append(
                    f"группа {group}, пара {lesson['number']}, строка {index}: "
                    "кабинет не распознан"
                )
            elif item["confidence"] < 70:
                warnings.append(
                    f"группа {group}, пара {lesson['number']}, строка {index}: "
                    f"низкая уверенность {item['confidence']}% "
                    f"({item['raw_location_text'] or item['location']})"
                )
    return dedupe_warnings(warnings)


def collect_results(
    processed: Sequence[dict[str, Any]],
    target_group: str,
    candidates: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Собирает итоговые результаты по (дата, группа) из обработанных страниц."""
    target, _ = resolve_group_name(target_group, candidates) if target_group else ("", False)

    # key -> accumulator
    accumulators: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    # группы, которые встретились, но не подошли под целевую
    target_seen_on: set[str] = set()

    for page in processed:
        parsed = page["parsed"]
        page_date = (
            normalize_date(page.get("date_hint"))
            or normalize_date(parsed.get("date"))
            or "unknown"
        )
        raw_page_warnings = parsed.get("warnings")
        page_warnings = (
            [clean_text(w) for w in raw_page_warnings]
            if isinstance(raw_page_warnings, list)
            else []
        )

        entries = page_group_entries(parsed)
        if not entries:
            entries = [
                {
                    "group": target or "",
                    "group_confidence": 0,
                    "group_label_seen": "",
                    "group_found": False,
                    "lessons": [],
                }
            ]

        for entry in entries:
            label_text = clean_text(
                entry.get("group") or entry.get("group_label_seen")
            )
            resolved, matched = resolve_group_name(label_text, candidates)
            if not resolved:
                continue

            if target and resolved.upper() != target.upper():
                # Не целевая группа — пропускаем (но запоминаем, что видели).
                target_seen_on.add(label_text)
                continue

            if is_false(entry.get("group_found")) and not label_text:
                continue

            key = (page_date, resolved)
            if key not in accumulators:
                accumulators[key] = {
                    "group": resolved,
                    "date": page_date,
                    "confidence": 0,
                    "matched": True,
                    "labels": set(),
                    "lessons": {},
                    "lesson_order": [],
                    "seen_signatures": set(),
                    "pages": [],
                    "warnings": [],
                }
                order.append(key)

            acc = accumulators[key]
            confidence = parse_confidence(entry.get("group_confidence"))
            acc["confidence"] = max(acc["confidence"], confidence)
            acc["matched"] = acc["matched"] and matched
            if label_text:
                acc["labels"].add(label_text)
            acc["warnings"].extend(page_warnings)

            if is_false(entry.get("group_found")) and not entry.get("lessons"):
                acc["warnings"].append(
                    f"на листе не удалось выделить колонку группы «{resolved}»"
                )
                continue

            lessons = normalize_lesson_rows(entry.get("lessons"))
            signature = hashlib.sha1(
                json.dumps(
                    lessons, ensure_ascii=False, sort_keys=True
                ).encode("utf-8")
            ).hexdigest()
            if signature in acc["seen_signatures"]:
                continue
            acc["seen_signatures"].add(signature)
            acc["pages"].append(page)

            for lesson in lessons:
                number = lesson["number"]
                if number not in acc["lessons"]:
                    acc["lessons"][number] = {
                        "number": number,
                        "time": lesson.get("time"),
                        "items": [],
                    }
                    acc["lesson_order"].append(number)
                if not acc["lessons"][number].get("time"):
                    acc["lessons"][number]["time"] = lesson.get("time")
                acc["lessons"][number]["items"].extend(lesson["items"])

    # Целевая группа задана, но на листах не найдена — пустой результат с warning.
    if target and not any(key[1].upper() == target.upper() for key in order):
        found = ", ".join(sorted(target_seen_on)) or "—"
        default_date = next(
            (
                normalize_date(page.get("date_hint"))
                for page in processed
                if normalize_date(page.get("date_hint"))
            ),
            "unknown",
        )
        key = (default_date, target)
        accumulators[key] = {
            "group": target,
            "date": default_date,
            "confidence": 0,
            "matched": False,
            "labels": set(),
            "lessons": {},
            "lesson_order": [],
            "seen_signatures": set(),
            "pages": [],
            "warnings": [
                f"на листах не найдена колонка группы «{target}» "
                f"(видно: {found}); кабинеты не извлечены"
            ],
        }
        order.append(key)

    results: list[dict[str, Any]] = []
    raw_results: list[dict[str, Any]] = []

    order.sort(key=lambda item: (item[0], item[1]))
    for key in order:
        acc = accumulators[key]
        lessons = [
            acc["lessons"][number] for number in sorted(acc["lesson_order"])
        ]
        result = build_group_result(
            acc["group"], acc["confidence"], acc["date"], lessons
        )
        warnings = build_group_warnings(
            acc["group"],
            acc["confidence"],
            acc["matched"],
            acc["labels"],
            lessons,
            acc["warnings"],
        )
        results.append(result)
        raw_results.append(
            {
                "group": acc["group"],
                "group_confidence": acc["confidence"],
                "date": acc["date"],
                "warnings": warnings,
                "images": [
                    {
                        "file": page["file"],
                        "date_hint": page.get("date_hint", ""),
                        "parsed": page["parsed"],
                        "raw_response": page["raw_response"],
                    }
                    for page in acc["pages"]
                ],
            }
        )

    return results, raw_results


# ---------------------------------------------------------------------------
# Обработка одного изображения
# ---------------------------------------------------------------------------


@dataclass
class RuntimeOptions:
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    preprocessed_dir: Path = Path("preprocessed")
    cache_dir: Path = Path(".cache")
    no_cache: bool = False
    preprocess: PreprocessOptions = field(default_factory=PreprocessOptions)
    timeout: float = 180.0


def process_image(
    client: Any,
    image_path: Path,
    target_group: str,
    date: str,
    magick: str,
    options: RuntimeOptions,
    candidates: Sequence[str],
) -> dict[str, Any]:
    log(f"[{image_path.name}] препроцессинг...")
    variants = preprocess_image(
        magick, image_path, options.preprocessed_dir, options.preprocess
    )

    key = cache_key(
        image_path,
        options.model,
        variants.keys(),
        options.preprocess,
        target_group,
        date,
        candidates,
    )
    content = None if options.no_cache else read_cache(options.cache_dir, key)
    if content is not None:
        log(f"[{image_path.name}] ответ из кэша")
    else:
        log(
            f"[{image_path.name}] запрос к {options.model} "
            f"({', '.join(variants.keys())})..."
        )
        content = create_completion(
            client, options.model, variants, target_group, date, candidates
        )
        if not options.no_cache:
            write_cache(
                options.cache_dir,
                key,
                content,
                {
                    "file": str(image_path),
                    "model": options.model,
                    "target_group": target_group,
                    "date_hint": date,
                },
            )

    parsed = extract_json(content)
    groups = page_group_entries(parsed)
    log(
        f"[{image_path.name}] групп на листе: {len(groups)}"
        + (
            " (" + ", ".join(clean_text(g.get('group')) for g in groups) + ")"
            if groups
            else ""
        )
    )

    return {
        "file": str(image_path),
        "date_hint": date,
        "parsed": parsed,
        "raw_response": content,
    }


# ---------------------------------------------------------------------------
# Сбор изображений и mapping
# ---------------------------------------------------------------------------


def collect_images(paths: Sequence[str], input_dir: Path) -> list[Path]:
    result: list[Path] = []
    seen: set[Path] = set()

    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            die(f"файл не найден: {raw}")
        if path.suffix.lower() in IMAGE_EXTS and path.resolve() not in seen:
            result.append(path)
            seen.add(path.resolve())

    # Если файлы переданы явно — не подмешиваем всё содержимое папки.
    if not paths and input_dir:
        if not input_dir.is_dir():
            die(f"папка не найдена: {input_dir}")
        for path in input_dir.iterdir():
            if (
                path.is_file()
                and path.suffix.lower() in IMAGE_EXTS
                and path.parent.name not in SKIP_DIRS
                and path.resolve() not in seen
            ):
                result.append(path)
                seen.add(path.resolve())

    result.sort(key=natural_key)
    if not result:
        die(
            f"в {input_dir} не найдено изображений "
            f"({', '.join(sorted(IMAGE_EXTS))})"
        )
    return result


def resolve_mapping_path(
    name: str, mapping_dir: Path, input_dir: Path
) -> Path:
    path = Path(name)
    if path.is_absolute():
        return path
    for base in (mapping_dir, input_dir):
        candidate = base / path
        if candidate.is_file():
            return candidate
    return input_dir / path


def load_mapping(
    mapping_path: Path, input_dir: Path
) -> list[tuple[Path, str]]:
    if not mapping_path.is_file():
        die(f"mapping не найден: {mapping_path}")
    try:
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        die(f"mapping — некорректный JSON: {exc}")

    mapping_dir = mapping_path.parent
    entries: list[tuple[Path, str]] = []

    def add(file_name: str, date_value: str) -> None:
        entries.append(
            (
                resolve_mapping_path(file_name, mapping_dir, input_dir),
                normalize_date(date_value),
            )
        )

    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            file_name = (
                item.get("file") or item.get("image") or item.get("path")
            )
            date_value = item.get("date")
            if file_name and date_value:
                add(str(file_name), str(date_value))
    elif isinstance(data, dict):
        # Вариант 1: {"1.jpg": "2026-12-11"}
        if all(
            isinstance(v, str) and looks_like_date(v) for v in data.values()
        ):
            for file_name, date_value in data.items():
                add(str(file_name), str(date_value))
        # Вариант 2: {"2026-12-11": "1.jpg"} или {"2026-12-11": ["1.jpg"]}
        elif all(looks_like_date(str(k)) for k in data.keys()):
            for date_value, files in data.items():
                if isinstance(files, str):
                    files = [files]
                if isinstance(files, list):
                    for file_name in files:
                        add(str(file_name), str(date_value))
        else:
            die(
                "непонятный mapping. Ожидается {\"file.jpg\": \"2026-12-11\"} "
                "или {\"2026-12-11\": \"file.jpg\"}"
            )
    else:
        die("mapping должен быть объектом или массивом")

    if not entries:
        die("в mapping нет ни одной пары файл/дата")
    for path, _ in entries:
        if not path.is_file():
            die(f"изображение из mapping не найдено: {path}")
    entries.sort(key=lambda pair: (pair[1], natural_key(pair[0])))
    return entries


def resolve_candidates(
    *,
    clients_file: Path | None,
    clients_url: str,
    cache_dir: Path,
    refresh: bool,
    no_clients: bool,
) -> list[str]:
    if no_clients:
        log("Кандидаты групп отключены (--no-clients)")
        return []
    if clients_file:
        return load_clients_file(clients_file)
    if not clients_url:
        return []
    return fetch_candidate_groups(
        clients_url, cache_dir, refresh=refresh
    )


# ---------------------------------------------------------------------------
# Публичная функция для вызова из кода (VK-колбэк)
# ---------------------------------------------------------------------------


def parse_schedule_images(
    images: Sequence[str | Path],
    group: str = "",
    date: str = "",
    *,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    clients_url: str | None = None,
    clients: Sequence[str] | None = None,
    no_clients: bool = False,
    refresh_clients: bool = False,
    preprocessed_dir: str | Path = "preprocessed",
    cache_dir: str | Path = ".cache",
    no_cache: bool = False,
    hard: bool = False,
) -> dict[str, Any]:
    """Распознаёт один или несколько снимков расписания.

    Если ``group`` не задан, модель сама находит все группы на листе и
    сопоставляет их со списком кандидатов. Возвращает dict с ключами
    ``result`` (массив как в ожидаемом.json) и ``raw`` (отладка).
    """
    load_dotenv()
    key = api_key or env_first(
        "POLZA_AI_API_KEY", "POLZA_API_KEY", "OPENAI_API_KEY", default=""
    )
    if not key:
        die(
            "не задан API-ключ. Добавьте POLZA_AI_API_KEY в .env "
            "или передайте api_key"
        )
    resolved_model = model or env_first(
        "POLZA_AI_MODEL", "POLZA_MODEL_ID", "MODEL_ID", "OPENAI_MODEL",
        default=DEFAULT_MODEL,
    )
    resolved_base_url = base_url or env_first(
        "POLZA_AI_BASE_URL", "POLZA_BASE_URL", "OPENAI_BASE_URL",
        default=DEFAULT_BASE_URL,
    )
    resolved_clients_url = clients_url or env_first(
        "SCHEDULE_CLIENTS_URL", "CLIENTS_URL", default=DEFAULT_CLIENTS_URL
    )

    cache_path = Path(cache_dir)
    if clients is not None:
        candidate_groups = [
            clean_text(g).upper() for g in clients if clean_text(g)
        ]
    else:
        candidate_groups = resolve_candidates(
            clients_file=None,
            clients_url=resolved_clients_url or "",
            cache_dir=cache_path,
            refresh=refresh_clients,
            no_clients=no_clients,
        )

    magick = find_magick()
    from openai import OpenAI

    client = OpenAI(
        base_url=resolved_base_url,
        api_key=key,
        timeout=180.0,
        max_retries=3,
    )
    options = RuntimeOptions(
        model=resolved_model or DEFAULT_MODEL,
        base_url=resolved_base_url or DEFAULT_BASE_URL,
        api_key=key,
        preprocessed_dir=Path(preprocessed_dir),
        cache_dir=cache_path,
        no_cache=no_cache,
        preprocess=PreprocessOptions(hard=hard),
    )

    processed = [
        process_image(
            client,
            Path(image),
            group,
            date,
            magick,
            options,
            candidate_groups,
        )
        for image in images
    ]
    results, raw_results = collect_results(processed, group, candidate_groups)
    return {"result": results, "raw": raw_results}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Распознавание расписания занятий с фотографий: поднимает уровни, "
            "сам находит группы на листе и читает рукописные кабинеты через Polza.ai."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "images",
        nargs="*",
        help="изображения (если не указаны — берутся из --input-dir)",
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        default=Path("."),
        help="папка с изображениями",
    )
    parser.add_argument(
        "-g",
        "--group",
        default="",
        help=(
            "целевая группа (необязательно); если не задана — модель сама "
            "находит все группы на листе"
        ),
    )
    parser.add_argument(
        "-d",
        "--date",
        default="",
        help="дата дня в формате YYYY-MM-DD или DD.MM.YYYY",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        help="JSON-файл сопоставления файл→дата для пакетного режима",
    )
    parser.add_argument(
        "--infer-date",
        action="store_true",
        help="если дата не задана — попробовать прочитать её с листа",
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("result.json"),
        help="файл результата (JSON-массив по группам)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out"),
        help="папка для разбивки по датам, если дат несколько",
    )
    parser.add_argument(
        "--raw-out",
        type=Path,
        default=None,
        help="файл с полным ответом модели (по умолчанию рядом с результатом)",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="также вывести результат в stdout",
    )
    parser.add_argument(
        "--preprocess-only",
        action="store_true",
        help="только улучшить изображения и выйти",
    )
    parser.add_argument(
        "--hard",
        action="store_true",
        help="добавить более жёсткий вариант для бледных пометок",
    )
    parser.add_argument(
        "--no-header-crop",
        action="store_true",
        help="не отправлять отдельный увеличенный фрагмент шапки",
    )
    parser.add_argument(
        "--contrast",
        default=DEFAULT_CONTRAST,
        help="параметры -contrast-stretch для ImageMagick",
    )
    parser.add_argument(
        "--resize",
        type=int,
        default=DEFAULT_RESIZE,
        help="масштаб в процентах",
    )
    parser.add_argument(
        "--preprocessed-dir",
        type=Path,
        default=Path("preprocessed"),
        help="куда складывать улучшенные изображения",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache"),
        help="кэш ответов модели и списка групп",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="не читать и не писать кэш ответов модели",
    )
    parser.add_argument(
        "--clients-url",
        default=None,
        help=(
            "API со списком групп "
            f"(по умолчанию {DEFAULT_CLIENTS_URL} или env SCHEDULE_CLIENTS_URL)"
        ),
    )
    parser.add_argument(
        "--clients-file",
        type=Path,
        default=None,
        help="локальный JSON со списком групп (вместо запроса к API)",
    )
    parser.add_argument(
        "--no-clients",
        action="store_true",
        help="не запрашивать список групп, читать метки групп с листа",
    )
    parser.add_argument(
        "--refresh-clients",
        action="store_true",
        help="принудительно обновить список групп из API",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="ID модели (по умолчанию из .env или openai/gpt-4o)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API-ключ (по умолчанию из .env)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="base_url OpenAI-совместимого API",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="сколько изображений обрабатывать параллельно",
    )
    return parser


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def log_results(
    results: Sequence[dict[str, Any]],
    raw_results: Sequence[dict[str, Any]],
) -> None:
    warnings_by_group = {
        (raw["date"], raw["group"]): raw["warnings"] for raw in raw_results
    }
    for result in results:
        date = result["schedule"]["date"]
        group = result["client_name"]
        lessons = result["schedule"]["lessons"]
        rooms = sum(len(lesson["items"]) for lesson in lessons)
        low = sum(
            1
            for lesson in lessons
            for item in lesson["items"]
            if item["location"] and item["confidence"] < 70
        )
        missing = sum(
            1
            for lesson in lessons
            for item in lesson["items"]
            if not item["location"]
        )
        log(
            f"{date} · {group} (уверенность группы "
            f"{result['client_confidence']}%): пар {len(lessons)}, "
            f"кабинетов {rooms}, низкая уверенность {low}, пустых {missing}"
        )
        for warning in warnings_by_group.get((date, group), []):
            log(f"  ! {warning}")


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)

    input_dir = args.input_dir
    if args.mapping and args.date:
        die("нельзя одновременно указывать --mapping и --date")
    if args.concurrency < 1:
        die("--concurrency должен быть >= 1")

    preprocess_options = PreprocessOptions(
        resize=args.resize,
        contrast=args.contrast,
        hard=args.hard,
        header_crop=not args.no_header_crop,
    )
    magick = find_magick()

    # Режим только препроцессинга
    if args.preprocess_only:
        if args.mapping:
            entries = load_mapping(args.mapping, input_dir)
            images = [path for path, _ in entries]
        else:
            images = collect_images(args.images, input_dir)
        for image in images:
            log(f"[{image.name}] улучшаю...")
            preprocess_image(
                magick, image, args.preprocessed_dir, preprocess_options
            )
        log(
            f"Готово. Улучшенные изображения: {args.preprocessed_dir.resolve()}"
        )
        return 0

    api_key = args.api_key or env_first(
        "POLZA_AI_API_KEY", "POLZA_API_KEY", "OPENAI_API_KEY", default=""
    )
    if not api_key:
        die(
            "не задан API-ключ. Добавьте POLZA_AI_API_KEY в .env "
            "или передайте --api-key"
        )
    model = args.model or env_first(
        "POLZA_AI_MODEL", "POLZA_MODEL_ID", "MODEL_ID", "OPENAI_MODEL",
        default=DEFAULT_MODEL,
    )
    base_url = args.base_url or env_first(
        "POLZA_AI_BASE_URL", "POLZA_BASE_URL", "OPENAI_BASE_URL",
        default=DEFAULT_BASE_URL,
    )
    clients_url = args.clients_url or env_first(
        "SCHEDULE_CLIENTS_URL", "CLIENTS_URL", default=DEFAULT_CLIENTS_URL
    )

    candidate_groups = resolve_candidates(
        clients_file=args.clients_file,
        clients_url=clients_url or "",
        cache_dir=args.cache_dir,
        refresh=args.refresh_clients,
        no_clients=args.no_clients,
    )

    if args.group:
        log(
            f"Целевая группа: {args.group} "
            "(остальные группы с листа будут проигнорированы)"
        )
    else:
        log("Целевая группа не задана: модель найдёт все группы на листах")

    if args.mapping:
        entries = load_mapping(args.mapping, input_dir)
    else:
        images = collect_images(args.images, input_dir)
        if args.date:
            entries = [(image, normalize_date(args.date)) for image in images]
        elif args.infer_date:
            entries = [(image, "") for image in images]
        else:
            die(
                "не задана дата. Укажите --date, --mapping, --infer-date "
                "или вызовите parse_schedule_images() из кода"
            )

    from openai import OpenAI

    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=180.0,
        max_retries=3,
    )
    options = RuntimeOptions(
        model=model or DEFAULT_MODEL,
        base_url=base_url or DEFAULT_BASE_URL,
        api_key=api_key,
        preprocessed_dir=args.preprocessed_dir,
        cache_dir=args.cache_dir,
        no_cache=args.no_cache,
        preprocess=preprocess_options,
    )

    log(
        f"Модель: {options.model}; изображений: {len(entries)}; "
        f"параллельно: {args.concurrency}"
    )

    def task(entry: tuple[Path, str]) -> dict[str, Any]:
        image, date = entry
        return process_image(
            client,
            image,
            args.group,
            date,
            magick,
            options,
            candidate_groups,
        )

    processed: list[dict[str, Any]] = []
    if args.concurrency == 1:
        for entry in entries:
            processed.append(task(entry))
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {pool.submit(task, entry): entry for entry in entries}
            for future in as_completed(futures):
                processed.append(future.result())

    processed.sort(key=lambda item: natural_key(Path(item["file"])))

    results, raw_results = collect_results(
        processed, args.group, candidate_groups
    )

    # Основной результат — всегда JSON-массив (как в ожидаемом.json).
    write_json(args.out, results)
    raw_path = args.raw_out or args.out.with_name(
        f"{args.out.stem}_raw.json"
    )
    write_json(raw_path, raw_results)
    log(f"Результат: {args.out.resolve()}")
    log(f"Отладочный ответ: {raw_path.resolve()}")

    # Если дат несколько — дополнительно разложим по файлам.
    dates = sorted({result["schedule"]["date"] for result in results})
    if len(dates) > 1:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for date in dates:
            date_results = [
                result
                for result in results
                if result["schedule"]["date"] == date
            ]
            date_raw = [
                raw for raw in raw_results if raw["date"] == date
            ]
            write_json(args.out_dir / f"{date}.json", date_results)
            write_json(args.out_dir / f"{date}_raw.json", date_raw)
        write_json(args.out_dir / "all.json", results)
        write_json(args.out_dir / "all_raw.json", raw_results)
        log(f"Разбивка по датам: {args.out_dir.resolve()}")

    log_results(results, raw_results)

    if args.stdout:
        print(json.dumps(results, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("Прервано пользователем")
        raise SystemExit(130)
