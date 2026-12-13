#!/usr/bin/env python3
"""Распознавание расписания занятий по фотографиям (табличный пайплайн).

Как это работает:

1. `schedule_grid` находит на фотографии сетку таблицы: выпрямляет лист,
   находит колонки и строки, отделяет узкие колонки «Ауд» от широких колонок
   предмета. Код группы и номер пары при этом читать не нужно.
2. `schedule_reader` читает каждую ячейку отдельно: текст предмета и кабинеты
   ручкой. Ячейка вырезается и увеличивается, поэтому рукописные цифры видно
   так же хорошо, как на экране.
3. Здесь результаты собираются в JSON формата `ожидаемый.json`: по объекту на
   каждую группу с листа, `items` — подгруппы сверху вниз.

Почему по ячейкам, а не целым листом: на фото 1280 px колонка «Ауд» занимает
~28 px, а рукописная цифра — ~12 px. На целом листе модель путает строки и не
видит, к какой подгруппе относится кабинет. Вырезанная ячейка решает и то, и
другое.

Подробности запуска: README.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2

import schedule_api as api_mod
import schedule_grid as grid_mod
import schedule_reader as reader_mod

DEFAULT_BASE_URL = "https://polza.ai/api/v1"
DEFAULT_MODEL = "qwen/qwen3-vl-8b-instruct"
DEFAULT_CLIENTS_URL = "https://app.omsktec.ru/api/schedule/clients"
PROMPT_VERSION = "v4"
CLIENTS_TTL = 24 * 3600

# Группа выглядит как «ИСР-42», «ПК-11», «ТЭ-21».
GROUP_RE = re.compile(r"^[А-ЯЁA-Z]{1,5}-\d{1,3}$")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
SKIP_DIRS = {".venv", "preprocessed", "out", ".cache", "__pycache__", ".git", "debug"}


# ---------------------------------------------------------------------------
# .env и мелкие утилиты
# ---------------------------------------------------------------------------


def load_dotenv(path: Path | str = ".env") -> None:
    """Простой загрузчик .env без внешних зависимостей."""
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
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def env_first(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def die(message: str, code: int = 1) -> None:
    log(f"Ошибка: {message}")
    raise SystemExit(code)


def natural_key(path: Path) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def looks_like_date(value: str) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()))


def normalize_date(value: Any) -> str:
    text = clean_text(value)
    if not text:
        return ""
    match = re.search(r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})", text)
    if match:
        return f"{int(match.group(1)):04d}-{int(match.group(2)):02d}-{int(match.group(3)):02d}"
    match = re.search(r"(\d{1,2})[-./](\d{1,2})[-./](\d{2,4})", text)
    if match:
        year = int(match.group(3))
        if year < 100:
            year += 2000
        return f"{year:04d}-{int(match.group(2)):02d}-{int(match.group(1)):02d}"
    return ""


def short_hash(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Список групп из API
# ---------------------------------------------------------------------------


def group_canonical(text: str) -> tuple[str, str]:
    """Канонический вид группы: (буквы, цифры). «42ИСР» = «ИСР-42»."""
    upper = clean_text(text).upper()
    letters = "".join(ch for ch in upper if ch.isalpha())
    digits = "".join(ch for ch in upper if ch.isdigit())
    return letters, digits


def extract_groups_from_clients(payload: Any) -> list[str]:
    if isinstance(payload, dict):
        raw = payload.get("groups") or payload.get("clients") or payload.get("group") or []
    elif isinstance(payload, list):
        raw = payload
    else:
        raw = []
    result: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            item = item.get("name") or item.get("group") or item.get("title") or item.get("client") or ""
        text = clean_text(item).upper()
        if text and GROUP_RE.match(text) and text not in result:
            result.append(text)
    result.sort()
    return result


def fetch_candidate_groups(
    url: str,
    cache_dir: Path,
    *,
    ttl: float = CLIENTS_TTL,
    refresh: bool = False,
    timeout: float = 30.0,
) -> list[str]:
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
            return [str(g) for g in groups]

    try:
        request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "parse-cab/0.2"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        groups = extract_groups_from_clients(payload)
        if not groups:
            raise ValueError("в ответе API не найдено групп вида «ИСР-42»")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"fetched_at": now, "url": url, "groups": groups}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        log(f"Кандидаты групп: {len(groups)} (загружено с {url})")
        return groups
    except Exception as exc:
        groups = cached.get("groups") if cached else None
        if isinstance(groups, list) and groups:
            log(f"Не удалось обновить список групп ({exc}); использую кэш")
            return [str(g) for g in groups]
        log(f"Не удалось получить список групп ({exc}); работаю без кандидатов")
        return []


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


LATIN_TO_CYRILLIC = str.maketrans(
    {
        "A": "А", "B": "В", "E": "Е", "K": "К", "M": "М", "H": "Н",
        "O": "О", "P": "Р", "C": "С", "T": "Т", "X": "Х", "Y": "У",
    }
)


def clean_group_label(raw: str) -> str:
    """Убирает звёздочки, слэши и двойники: латиницу и «З/О» вместо цифр."""
    text = clean_text(raw).upper().translate(LATIN_TO_CYRILLIC)
    text = re.sub(r"[^А-ЯЁ0-9]", "", text)
    text = text.replace("З", "3").replace("О", "0")
    return text


def resolve_group_name(raw: str, candidates: Sequence[str]) -> tuple[str, int]:
    """Сопоставляет прочитанный код группы с кандидатом.

    На листе код печатают в «листовом» виде: «42ИСР», «111Ю», «123ПК».
    Кандидаты — «ИСР-42», «Ю-11», «ПК-23». Порядок частей не важен, а лишние
    ведущие цифры (курс) отбрасываются: «111Ю» -> «Ю-11».
    """
    text = clean_group_label(raw)
    if not text:
        return "", 0

    letters = "".join(ch for ch in text if ch.isalpha())
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        return text, 50

    for candidate in candidates:
        if clean_group_label(candidate) == text:
            return candidate.upper(), 96

    if letters:
        exact = [c for c in candidates if group_canonical(c) == (letters, digits)]
        if exact:
            return exact[0].upper(), 92

        # Ведущая цифра курса: «111Ю» -> «11» -> «Ю-11».
        matches: list[tuple[int, str]] = []
        for candidate in candidates:
            cand_letters, cand_digits = group_canonical(candidate)
            if cand_letters != letters or not cand_digits:
                continue
            if digits.endswith(cand_digits) and len(digits) - len(cand_digits) <= 1:
                matches.append((len(cand_digits), candidate))
        if matches:
            matches.sort(reverse=True)
            return matches[0][1].upper(), 88

    if letters:
        return f"{letters}-{digits}", 75
    return text, 55


# ---------------------------------------------------------------------------
# Разбор одного листа
# ---------------------------------------------------------------------------


@dataclass
class LessonItem:
    location: str
    confidence: int
    subject: str = ""
    kind: str = ""
    teacher: str = ""
    subgroup: str = ""
    note: str = ""
    source: str = ""

    def public(self) -> dict[str, Any]:
        return {"location": self.location, "confidence": self.confidence}


@dataclass
class Lesson:
    number: int
    items: list[LessonItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class GroupResult:
    client_name: str
    client_confidence: int
    raw_label: str
    lessons: list[Lesson] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _cell_has_ink(grid: grid_mod.Grid, box: tuple[int, int, int, int], threshold: float = 0.006) -> bool:
    return grid.ink_ratio(*box) > threshold


def _has_content(grid: grid_mod.Grid, group: grid_mod.Group, row: grid_mod.Row) -> bool:
    if group.subject and _cell_has_ink(grid, (group.subject.x0 + 2, row.y0 + 2, group.subject.x1 - 2, row.y1 - 2)):
        return True
    if group.aud and _cell_has_ink(grid, (group.aud.x0 + 2, row.y0 + 2, group.aud.x1 - 2, row.y1 - 2), 0.01):
        return True
    return False


def _aud_has_ink(grid: grid_mod.Grid, group: grid_mod.Group, row: grid_mod.Row) -> bool:
    if not group.aud:
        return False
    return _cell_has_ink(grid, (group.aud.x0 + 2, row.y0 + 2, group.aud.x1 - 2, row.y1 - 2), 0.008)


def process_image(
    path: Path,
    *,
    reader: reader_mod.VlmReader,
    candidates: Sequence[str],
    date: str = "",
    target_group: str = "",
    debug_dir: Path | None = None,
    use_api: bool = True,
    api_url: str = api_mod.DEFAULT_API_URL,
    cache_dir: Path | None = None,
    api_ttl: float = api_mod.CACHE_TTL,
    refresh_api: bool = False,
) -> dict[str, Any]:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"не удалось открыть изображение {path}")

    started = time.time()
    grid = grid_mod.detect_grid(image)
    header_date, labels = reader.read_header(grid)
    resolved_date = date or normalize_date(header_date) or ""

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / f"{path.stem}_grid.png"), grid_mod.draw_debug(grid))

    # Коды групп нужны до запроса к API: по ним забираем расписание.
    resolved: list[tuple[str, int, str]] = []
    for index in range(len(grid.groups)):
        raw_label = labels[index] if index < len(labels) else ""
        name, confidence = resolve_group_name(raw_label, candidates)
        resolved.append((name, confidence, raw_label))

    # Пустые коды: модель не разобрала надпись. Просим выбрать из ещё не
    # занятых кандидатов — с подсказкой это получается почти всегда.
    if candidates:
        taken = {name.upper() for name, _, _ in resolved if name}
        for index, (name, confidence, raw_label) in enumerate(resolved):
            if name:
                continue
            left = [c for c in candidates if c.upper() not in taken]
            if not left:
                break
            fresh = reader.read_label_from_options(grid, grid.groups[index], left)
            new_name, new_confidence = resolve_group_name(fresh, candidates) if fresh else ("", 0)
            if new_name and new_name.upper() not in taken:
                resolved[index] = (new_name, new_confidence, fresh or raw_label)
                taken.add(new_name.upper())

    # Одинаковые коды на листе (модель прочитала две колонки как одну) —
    # перечитываем вторую с подсказкой из ещё не занятых кандидатов.
    if candidates:
        used: dict[str, int] = {}
        for index, (name, confidence, raw_label) in enumerate(resolved):
            if not name:
                continue
            key = name
            if key in used:
                left = [c for c in candidates if c.upper() not in {n.upper() for n, _, _ in resolved[:index]} and c.upper() not in {n.upper() for n, _, _ in resolved[index+1:]}]
                fresh = reader.read_label_from_options(grid, grid.groups[index], left) if left else ""
                new_name, new_confidence = resolve_group_name(fresh, candidates) if fresh else ("", 0)
                if new_name and new_name.upper() not in {n.upper() for n, _, _ in resolved}:
                    resolved[index] = (new_name, new_confidence, fresh)
                    key = new_name
            used[key] = index

    api_map: dict[str, api_mod.ApiSchedule] = {}
    if use_api and resolved_date:
        wanted = [name for name, _, _ in resolved if name and not name.endswith("*")]
        if wanted:
            api_map = api_mod.fetch_many(
                wanted,
                resolved_date,
                base_url=api_url,
                cache_dir=cache_dir,
                ttl=api_ttl,
                refresh=refresh_api,
            )

    results: list[GroupResult] = []
    used_names: dict[str, int] = {}
    for index, group in enumerate(grid.groups):
        name, confidence, raw_label = resolved[index]
        duplicate_warning = ""
        if not name:
            name = f"колонка-{index + 1}"
            confidence = 0
        elif name in used_names:
            # Два одинаковых кода на одном листе — вторая колонка прочитана неверно.
            duplicate_warning = f"код «{raw_label}» совпал с колонкой {used_names[name] + 1}"
            name = f"{name}*"
            confidence = min(confidence, 40)
        used_names.setdefault(name, index)
        if target_group:
            wanted = group_canonical(target_group)
            if group_canonical(name) != wanted and group_canonical(raw_label) != wanted:
                continue

        api_schedule = api_map.get(name) if name else None
        api_lessons = {
            lesson.number: lesson.items
            for lesson in (api_schedule.lessons if api_schedule and api_schedule.ok else [])
        }

        rows_by_number = {row.number: row for row in grid.rows}
        lesson_numbers = sorted(set(rows_by_number) | set(api_lessons))

        lessons: list[Lesson] = []
        group_warnings: list[str] = []
        if api_schedule is not None and api_schedule.error and use_api:
            group_warnings.append(f"API: {api_schedule.error}")

        for number in lesson_numbers:
            row = rows_by_number.get(number)
            cell = reader_mod.CellRead()
            api_items_for_row = api_lessons.get(number, [])
            if row is not None and _has_content(grid, group, row):
                # Если текст пары уже есть в API, читаем только колонку «Ауд»:
                # это втрое дешевле и точнее, чем тащить картинку с текстом.
                cell = reader.read_cell(grid, group, row, aud_only=bool(api_items_for_row))
            sheet_rooms = [
                (str(item.get("room", "")), int(item.get("confidence", 88)))
                for item in cell.items
                if item.get("room")
            ]
            api_items = api_lessons.get(number, [])
            # API знает, что подгрупп две, а с листа прочитан один кабинет —
            # пробуем ещё раз на контрастном варианте.
            if api_items and row is not None and len(sheet_rooms) < len(api_items):
                retry = reader.read_cell(grid, group, row, mode="contrast", aud_only=True)
                retry_rooms = [
                    (str(item.get("room", "")), int(item.get("confidence", 88)))
                    for item in retry.items
                    if item.get("room")
                ]
                if len(retry_rooms) > len(sheet_rooms):
                    sheet_rooms = retry_rooms

            items: list[LessonItem] = []
            if api_items:
                merged, merge_notes = api_mod.merge_lesson(api_items, sheet_rooms)
                group_warnings.extend(f"пара {number}: {note}" for note in merge_notes)
                for position, item in enumerate(merged, start=1):
                    if not item.location and row is not None and _aud_has_ink(grid, group, row):
                        item.note = (item.note + "; " if item.note else "") + "кабинет написан, но не прочитан"
                        item.confidence = min(item.confidence, 20)
                        group_warnings.append(f"пара {number}: кабинет написан, но не прочитан")
                    items.append(
                        LessonItem(
                            location=item.location,
                            confidence=item.confidence,
                            subject=item.title,
                            kind=item.kind,
                            teacher=item.teacher,
                            subgroup=item.subgroup or (str(position) if len(merged) > 1 else ""),
                            note=item.note,
                            source=item.source,
                        )
                    )
                if sheet_rooms and len(sheet_rooms) < len(api_items):
                    group_warnings.append(
                        f"пара {number}: на листе {len(sheet_rooms)} кабинет(ов), в API {len(api_items)}"
                    )
            else:
                # API не знает эту пару — работает прежнее чтение с листа.
                for position, item in enumerate(cell.items, start=1):
                    number_text, subject, kind, teacher = reader_mod.split_subject(str(item.get("text", "")))
                    location = str(item.get("room", ""))
                    item_confidence = int(item.get("confidence", 0))
                    note = str(item.get("note", ""))
                    if not location and row is not None and _aud_has_ink(grid, group, row):
                        item_confidence = min(item_confidence, 20)
                        note = (note + "; " if note else "") + "рукописный кабинет не прочитан"
                        group_warnings.append(f"пара {number}: кабинет написан, но не прочитан")
                    items.append(
                        LessonItem(
                            location=location,
                            confidence=item_confidence,
                            subject=subject,
                            kind=kind,
                            teacher=teacher,
                            subgroup=number_text or (str(position) if len(cell.items) > 1 else ""),
                            note=note,
                            source="sheet" if location else "",
                        )
                    )
                if cell.notes and row is not None and cell.items:
                    group_warnings.append(f"пара {number}: {'; '.join(cell.notes)}")

            items = [item for item in items if item.location or item.subject]
            if not items:
                if not api_items and (not use_api or api_schedule is None):
                    group_warnings.append(f"пара {number}: пустая ячейка")
                continue
            lessons.append(Lesson(number=number, items=items))

        if duplicate_warning:
            group_warnings.append(duplicate_warning)

        results.append(
            GroupResult(
                client_name=name,
                client_confidence=confidence,
                raw_label=raw_label,
                lessons=lessons,
                warnings=group_warnings,
            )
        )

    return {
        "file": str(path),
        "file_sha": file_sha256(path),
        "date": resolved_date,
        "header_date": header_date,
        "labels": labels,
        "api": {
            "used": bool(api_map),
            "groups": {
                name: {"error": schedule.error, "last_update": schedule.last_update}
                for name, schedule in api_map.items()
            },
        },
        "groups": results,
        "grid": {
            "skew": round(grid.skew, 2),
            "rows": [{"number": r.number, "y0": r.y0, "y1": r.y1} for r in grid.rows],
            "groups": [
                {
                    "label_span": list(g.label_span),
                    "subject": [g.subject.x0, g.subject.x1] if g.subject else None,
                    "aud": [g.aud.x0, g.aud.x1] if g.aud else None,
                }
                for g in grid.groups
            ],
            "notes": grid.notes,
        },
        "seconds": round(time.time() - started, 1),
    }


# ---------------------------------------------------------------------------
# Сборка результата
# ---------------------------------------------------------------------------


def merge_dates(pages: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Склеивает группы с разных листов одной даты."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for page in pages:
        date = page.get("date") or ""
        for group in page["groups"]:
            # Колонку без кода нельзя склеивать с такой же с другого листа:
            # «колонка-1» есть на каждом листе, и это разные группы.
            name_key = group.client_name
            if name_key.startswith("колонка-") or name_key.endswith("*"):
                name_key = f"{name_key}@{Path(page['file']).name}"
            key = (date, name_key)
            entry = merged.get(key)
            if entry is None:
                entry = {
                    "client_name": group.client_name,
                    "client_confidence": group.client_confidence,
                    "date": date,
                    "lessons": {},
                    "warnings": [],
                    "labels": set(),
                }
                merged[key] = entry
            entry["client_confidence"] = max(entry["client_confidence"], group.client_confidence)
            entry["labels"].add(group.raw_label)
            for warning in group.warnings:
                if warning not in entry["warnings"]:
                    entry["warnings"].append(warning)
            for lesson in group.lessons:
                target = entry["lessons"].setdefault(lesson.number, [])
                for item in lesson.items:
                    key = (item.location, item.subject, item.kind, item.teacher, item.subgroup)
                    if any(
                        (existing.location, existing.subject, existing.kind, existing.teacher, existing.subgroup) == key
                        for existing in target
                    ):
                        continue
                    target.append(item)
    return merged


def build_result(pages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    merged = merge_dates(pages)
    result: list[dict[str, Any]] = []
    raw_groups: list[dict[str, Any]] = []
    for (date, name), entry in merged.items():
        lessons = []
        raw_lessons = []
        for number in sorted(entry["lessons"]):
            items = entry["lessons"][number]
            lessons.append(
                {
                    "number": number,
                    "items": [item.public() for item in items],
                }
            )
            raw_lessons.append(
                {
                    "number": number,
                    "items": [
                        {
                            "location": item.location,
                            "confidence": item.confidence,
                            "subject": item.subject,
                            "kind": item.kind,
                            "teacher": item.teacher,
                            "subgroup": item.subgroup,
                            "note": item.note,
                            "source": item.source,
                        }
                        for item in items
                    ],
                }
            )
        result.append(
            {
                "client_name": name,
                "client_confidence": entry["client_confidence"],
                "schedule": {"date": date, "lessons": lessons},
            }
        )
        raw_groups.append(
            {
                "client_name": name,
                "labels": sorted(label for label in entry["labels"] if label),
                "client_confidence": entry["client_confidence"],
                "date": date,
                "lessons": raw_lessons,
                "warnings": entry["warnings"],
            }
        )
    result.sort(key=lambda item: (item["schedule"]["date"], item["client_name"]))
    raw_groups.sort(key=lambda item: (item["date"], item["client_name"]))
    return result, raw_groups


def collect_warnings(pages: list[dict[str, Any]]) -> list[str]:
    warnings: list[str] = []
    for page in pages:
        for group in page["groups"]:
            for warning in group.warnings:
                text = f"{Path(page['file']).name}: {group.client_name}: {warning}"
                if text not in warnings:
                    warnings.append(text)
    return warnings


# ---------------------------------------------------------------------------
# Пакетный разбор и API
# ---------------------------------------------------------------------------


def collect_images(paths: Sequence[str], input_dir: Path) -> list[Path]:
    images: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            for child in sorted(path.iterdir(), key=natural_key):
                if child.suffix.lower() in IMAGE_EXTS:
                    images.append(child)
        elif path.is_file():
            images.append(path)
    if not images and input_dir.is_dir():
        for child in sorted(input_dir.iterdir(), key=natural_key):
            if child.suffix.lower() in IMAGE_EXTS and child.parent.name not in SKIP_DIRS:
                images.append(child)
    unique: list[Path] = []
    seen = set()
    for path in images:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def load_mapping(path: Path) -> dict[str, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        die(f"не удалось прочитать --mapping: {exc}")
    mapping: dict[str, str] = {}

    def add(file_name: str, date_value: Any) -> None:
        file_name = clean_text(file_name)
        date_text = normalize_date(date_value)
        if file_name and date_text:
            mapping[file_name] = date_text

    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, str) and looks_like_date(value):
                add(key, value)
            elif isinstance(value, list):
                for file_name in value:
                    add(file_name, key)
    elif isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                add(item.get("file", ""), item.get("date", ""))
    if not mapping:
        die("в --mapping не нашлось пар «файл — дата»")
    return mapping


def make_reader(args: argparse.Namespace) -> reader_mod.VlmReader:
    api_key = args.api_key or env_first("POLZA_AI_API_KEY", "POLZA_AI_KEY")
    if not api_key:
        die("не задан API-ключ: укажите POLZA_AI_API_KEY в .env или --api-key")
    model = args.model or env_first("POLZA_AI_MODEL", default=DEFAULT_MODEL)
    base_url = args.base_url or env_first("POLZA_AI_BASE_URL", default=DEFAULT_BASE_URL)
    fallbacks = [name.strip() for name in (args.fallback_models or env_first("POLZA_AI_FALLBACK", default="") or "").split(",") if name.strip()]
    use_cache = not args.no_cache
    return reader_mod.VlmReader(
        api_key=api_key,
        model=model,
        base_url=base_url,
        cache_dir=args.cache_dir,
        use_cache=use_cache,
        verbose=not args.quiet,
        fallback_models=fallbacks,
    )


def parse_schedule_images(
    paths: Sequence[str],
    *,
    date: str = "",
    group: str = "",
    clients: Sequence[str] | None = None,
    model: str = "",
    api_key: str = "",
    base_url: str = "",
    cache_dir: Path | str = ".cache",
    concurrency: int = 4,
    debug_dir: Path | str | None = None,
    quiet: bool = True,
    use_api: bool = True,
    api_url: str = api_mod.DEFAULT_API_URL,
    fallback_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Разбирает фотографии и возвращает {'result': [...], 'raw': {...}}."""
    load_dotenv()
    key = api_key or env_first("POLZA_AI_API_KEY", "POLZA_AI_KEY")
    if not key:
        raise RuntimeError("не задан API-ключ (POLZA_AI_API_KEY)")
    reader = reader_mod.VlmReader(
        api_key=key,
        model=model or env_first("POLZA_AI_MODEL", default=DEFAULT_MODEL),
        base_url=base_url or env_first("POLZA_AI_BASE_URL", default=DEFAULT_BASE_URL),
        cache_dir=Path(cache_dir),
        use_cache=True,
        verbose=not quiet,
        fallback_models=list(fallback_models or []),
    )
    candidates = list(clients or [])
    image_paths = [Path(p) for p in paths]
    pages = _process_pages(
        image_paths,
        mapping={},
        fallback_date=normalize_date(date),
        reader=reader,
        candidates=candidates,
        target_group=group,
        debug_dir=Path(debug_dir) if debug_dir else None,
        concurrency=concurrency,
        use_api=use_api,
        api_url=api_url,
        cache_dir=Path(cache_dir),
    )
    result, raw_groups = build_result(pages)
    return {
        "result": result,
        "raw": {
            "model": reader.model,
            "models_used": sorted(reader.used_models),
            "cost_rub": round(reader.cost_rub, 2),
            "calls": reader.calls,
            "pages": [p["file"] for p in pages],
            "groups": raw_groups,
            "warnings": collect_warnings(pages),
        },
    }


def _process_pages(
    images: Sequence[Path],
    *,
    mapping: dict[str, str],
    fallback_date: str,
    reader: reader_mod.VlmReader,
    candidates: Sequence[str],
    target_group: str,
    debug_dir: Path | None,
    concurrency: int,
    use_api: bool = True,
    api_url: str = api_mod.DEFAULT_API_URL,
    cache_dir: Path | None = None,
    api_ttl: float = api_mod.CACHE_TTL,
    refresh_api: bool = False,
) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    workers = max(1, min(concurrency, len(images) or 1))

    def job(path: Path) -> dict[str, Any]:
        date = mapping.get(path.name, "") or mapping.get(path.stem, "") or fallback_date
        return process_image(
            path,
            reader=reader,
            candidates=candidates,
            date=date,
            target_group=target_group,
            debug_dir=debug_dir,
            use_api=use_api,
            api_url=api_url,
            cache_dir=cache_dir,
            api_ttl=api_ttl,
            refresh_api=refresh_api,
        )

    if workers == 1:
        for path in images:
            pages.append(job(path))
        return pages

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(job, path): path for path in images}
        for future in as_completed(futures):
            path = futures[future]
            try:
                pages.append(future.result())
            except Exception as exc:
                log(f"{path.name}: {exc}")
    pages.sort(key=lambda page: page["file"])
    return pages


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Распознавание расписания занятий по фотографиям (табличный пайплайн)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Примеры:\n"
            "  python parse_schedule.py --date 2026-12-11 1.jpg -o result.json\n"
            "  python parse_schedule.py --mapping mapping.json --input-dir . --out-dir out\n"
            "  python parse_schedule.py --group ИСР-42 2.jpg --stdout\n"
        ),
    )
    parser.add_argument("images", nargs="*", help="фотографии расписания")
    parser.add_argument("--date", default="", help="дата в формате ГГГГ-ММ-ДД")
    parser.add_argument("--group", default="", help="оставить только эту группу")
    parser.add_argument("--mapping", default="", help="JSON: файл -> дата")
    parser.add_argument("--input-dir", default=".", help="папка с фотографиями")
    parser.add_argument("--out-dir", default="", help="куда положить разбивку по дням")
    parser.add_argument("-o", "--out", default="result.json", help="итоговый JSON")
    parser.add_argument("--raw-out", default="result_raw.json", help="отладочный JSON")
    parser.add_argument("--stdout", action="store_true", help="напечатать результат")
    parser.add_argument("--api-key", default="", help="ключ Polza.ai (или POLZA_AI_API_KEY)")
    parser.add_argument("--model", default="", help="ID модели (по умолчанию POLZA_AI_MODEL)")
    parser.add_argument("--fallback-models", default="", help="запасные модели через запятую, если основная недоступна")
    parser.add_argument("--base-url", default="", help="базовый URL OpenAI-совместимого API")
    parser.add_argument("--clients-url", default=DEFAULT_CLIENTS_URL, help="API со списком групп")
    parser.add_argument("--clients-file", default="", help="локальный JSON со списком групп")
    parser.add_argument("--no-clients", action="store_true", help="не запрашивать список групп")
    parser.add_argument("--refresh-clients", action="store_true", help="обновить список групп")
    parser.add_argument("--cache-dir", default=".cache", help="папка кэша ответов модели и API")
    parser.add_argument("--no-api", action="store_true", help="не брать предметы из электронного расписания")
    parser.add_argument("--api-url", default=api_mod.DEFAULT_API_URL, help="API электронного расписания")
    parser.add_argument("--api-ttl", type=float, default=api_mod.CACHE_TTL, help="сколько секунд держать кэш API")
    parser.add_argument("--refresh-api", action="store_true", help="обновить кэш API")
    parser.add_argument("--no-cache", action="store_true", help="игнорировать кэш")
    parser.add_argument("--concurrency", type=int, default=3, help="сколько листов обрабатывать параллельно")
    parser.add_argument("--debug-dir", default="", help="куда сохранить картинки с найденной сеткой")
    parser.add_argument("--preprocess-only", action="store_true", help="только найти сетку и сохранить картинки")
    parser.add_argument("--quiet", action="store_true", help="меньше сообщений")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    load_dotenv()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    images = collect_images(args.images, Path(args.input_dir))
    if not images:
        die("не найдено ни одной фотографии")

    if args.preprocess_only:
        out = Path(args.debug_dir or "debug")
        out.mkdir(parents=True, exist_ok=True)
        for path in images:
            image = cv2.imread(str(path))
            if image is None:
                log(f"{path.name}: не читается")
                continue
            try:
                grid = grid_mod.detect_grid(image)
            except ValueError as exc:
                log(f"{path.name}: {exc}")
                continue
            cv2.imwrite(str(out / f"{path.stem}_grid.png"), grid_mod.draw_debug(grid))
            log(f"{path.name}: лист выпрямлен, сетка сохранена в {out / (path.stem + '_grid.png')}")
        return 0

    if args.no_clients:
        candidates: list[str] = []
    elif args.clients_file:
        candidates = load_clients_file(Path(args.clients_file))
    else:
        candidates = fetch_candidate_groups(args.clients_url, cache_dir, refresh=args.refresh_clients)

    mapping: dict[str, str] = {}
    if args.mapping:
        mapping = load_mapping(Path(args.mapping))

    reader = make_reader(args)
    pages = _process_pages(
        images,
        mapping=mapping,
        fallback_date=normalize_date(args.date),
        reader=reader,
        candidates=candidates,
        target_group=args.group,
        debug_dir=Path(args.debug_dir) if args.debug_dir else None,
        concurrency=args.concurrency,
        use_api=not args.no_api,
        api_url=args.api_url,
        cache_dir=cache_dir,
        api_ttl=args.api_ttl,
        refresh_api=args.refresh_api,
    )
    if not pages:
        die("ни один лист не удалось разобрать")

    result, raw_groups = build_result(pages)
    warnings = collect_warnings(pages)
    raw_payload = {
        "model": reader.model,
        "fallback_models": reader.fallback_models,
        "models_used": sorted(reader.used_models),
        "prompt_version": PROMPT_VERSION,
        "api": [page.get("api") for page in pages],
        "calls": reader.calls,
        "cache_hits": reader.cache_hits,
        "cost_rub": round(reader.cost_rub, 2),
        "pages": [
            {
                "file": page["file"],
                "date": page["date"],
                "header_date": page["header_date"],
                "labels": page["labels"],
                "seconds": page["seconds"],
                "grid": page["grid"],
            }
            for page in pages
        ],
        "groups": raw_groups,
        "warnings": warnings,
    }

    write_json(Path(args.out), result)
    write_json(Path(args.raw_out), raw_payload)

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dates = sorted({item["schedule"]["date"] for item in result if item["schedule"]["date"]})
        for date in dates:
            day = [item for item in result if item["schedule"]["date"] == date]
            write_json(out_dir / f"{date}.json", day)
            write_json(
                out_dir / f"{date}_raw.json",
                {
                    "groups": [g for g in raw_groups if g["date"] == date],
                    "warnings": [w for w in warnings if True],
                },
            )
        write_json(out_dir / "all.json", result)

    log(
        f"Готово: {len(images)} лист(ов), групп: {len(result)}, "
        f"запросов: {reader.calls}, из кэша: {reader.cache_hits}, "
        f"стоимость: {reader.cost_rub:.2f} ₽"
    )
    for warning in warnings:
        log(f"  ! {warning}")

    if args.stdout:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
