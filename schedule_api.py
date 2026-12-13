"""Электронное расписание с app.omsktec.ru.

Модуль забирает расписание группы из API колледжа и приводит его к виду,
удобному для сборки: номер пары, предмет, вид занятия, преподаватель и кабинет,
если он уже вписан в систему.

Кабинеты в API заполнены примерно на треть (остальные на листе дописывают
ручкой), поэтому API — источник предметов и структуры подгрупп, а не кабинетов.

Эндпоинт тот же, что использует сайт: `GET /api/schedule?client_name=<группа>`.
Ответ кэшируется на час: расписание меняется редко, а при повторном прогоне
папки запросы к API заметны.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import rooms

DEFAULT_API_URL = "https://app.omsktec.ru/api/schedule"
CACHE_TTL = 3600.0


@dataclass
class ApiItem:
    title: str
    kind: str
    teacher: str
    location: str
    subgroup: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "kind": self.kind,
            "teacher": self.teacher,
            "location": self.location,
            "subgroup": self.subgroup,
        }


@dataclass
class ApiLesson:
    number: int
    time: str = ""
    items: list[ApiItem] = field(default_factory=list)


@dataclass
class ApiSchedule:
    client_name: str
    date: str
    lessons: list[ApiLesson] = field(default_factory=list)
    last_update: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and bool(self.lessons)


# ---------------------------------------------------------------------------
# Нормализация
# ---------------------------------------------------------------------------


def split_api_title(raw: str) -> tuple[str, str]:
    """«1.уп.08» -> («1», «уп.08»)."""
    text = re.sub(r"\s+", " ", str(raw or "")).strip()
    match = re.match(r"^(\d)\s*[.)]\s*", text)
    if match:
        return match.group(1), text[match.end() :].strip()
    return "", text


def clean_api_location(raw: Any) -> str:
    """Кабинет из API в формате «кабинет/корпус»: «17./4» -> «17/4»."""
    return rooms.format_room(raw)


def _parse_items(payload: list[Any]) -> list[ApiItem]:
    items: list[ApiItem] = []
    for raw in payload or []:
        if not isinstance(raw, dict):
            continue
        subgroup, title = split_api_title(raw.get("title", ""))
        items.append(
            ApiItem(
                title=title,
                kind=str(raw.get("type") or "").strip(),
                teacher=str(raw.get("partner") or "").strip(),
                location=clean_api_location(raw.get("location")),
                subgroup=subgroup,
            )
        )
    return items


# ---------------------------------------------------------------------------
# Запрос к API
# ---------------------------------------------------------------------------


def _cache_path(cache_dir: Path, base_url: str, client_name: str) -> Path:
    import hashlib

    digest = hashlib.sha256(f"{base_url}|{client_name}".encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"api_{digest}.json"


def fetch_schedule(
    client_name: str,
    date: str,
    *,
    base_url: str = DEFAULT_API_URL,
    cache_dir: Path | None = None,
    ttl: float = CACHE_TTL,
    timeout: float = 20.0,
    refresh: bool = False,
) -> ApiSchedule:
    """Расписание группы на дату (YYYY-MM-DD). Ошибки не бросает — отдаёт .error."""
    if not client_name or not date:
        return ApiSchedule(client_name, date, error="нет группы или даты")

    cache_path = _cache_path(cache_dir, base_url, client_name) if cache_dir else None
    payload: dict[str, Any] | None = None
    if cache_path is not None and cache_path.is_file() and not refresh:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if time.time() - float(cached.get("fetched_at", 0)) < ttl:
                payload = cached.get("payload")
        except (OSError, json.JSONDecodeError):
            payload = None

    if payload is None:
        url = f"{base_url}?client_name={urllib.parse.quote(client_name)}"
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "X-CLIENT-TIME": datetime.now(timezone.utc).isoformat(),
                "User-Agent": "parse-cab/0.3",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(
                    json.dumps({"fetched_at": time.time(), "payload": payload}, ensure_ascii=False),
                    encoding="utf-8",
                )
        except Exception as exc:  # noqa: BLE001 - сеть не должна ронять разбор
            return ApiSchedule(client_name, date, error=f"API недоступно: {exc}")

    return parse_payload(payload, client_name, date)


def parse_payload(payload: Any, client_name: str, date: str) -> ApiSchedule:
    if not isinstance(payload, dict):
        return ApiSchedule(client_name, date, error="неожиданный ответ API")
    if payload.get("detail"):
        return ApiSchedule(client_name, date, error=str(payload["detail"]))
    schedules = payload.get("schedules") or []
    day = next((s for s in schedules if str(s.get("date")) == date), None)
    if day is None:
        return ApiSchedule(client_name, date, error=f"нет расписания на {date}")
    lessons: list[ApiLesson] = []
    for raw in day.get("lessons") or []:
        try:
            number = int(raw.get("number"))
        except (TypeError, ValueError):
            continue
        lessons.append(
            ApiLesson(number=number, time=str(raw.get("time") or ""), items=_parse_items(raw.get("items")))
        )
    lessons.sort(key=lambda lesson: lesson.number)
    return ApiSchedule(
        client_name=str(payload.get("client_name") or client_name),
        date=date,
        lessons=lessons,
        last_update=str(payload.get("last_update") or ""),
    )


def fetch_many(
    names: Iterable[str], date: str, **kwargs: Any
) -> dict[str, ApiSchedule]:
    """Параллельно забирает расписание нескольких групп."""
    from concurrent.futures import ThreadPoolExecutor

    unique = list(dict.fromkeys(name for name in names if name))
    if not unique:
        return {}
    with ThreadPoolExecutor(max_workers=min(6, len(unique))) as pool:
        return dict(zip(unique, pool.map(lambda name: fetch_schedule(name, date, **kwargs), unique)))


# ---------------------------------------------------------------------------
# Склейка API и листа
# ---------------------------------------------------------------------------


@dataclass
class MergedItem:
    title: str = ""
    kind: str = ""
    teacher: str = ""
    location: str = ""
    confidence: int = 0
    subgroup: str = ""
    note: str = ""
    source: str = ""  # "sheet" | "api" | "both"


def merge_lesson(
    api_items: list[ApiItem],
    sheet_rooms: list[str | tuple[str, int]],
) -> tuple[list[MergedItem], list[str]]:
    """Сводит записи API и кабинеты, прочитанные с листа.

    Приоритет кабинета — у листа: на бумаге его правят ручкой уже после того,
    как расписание ввели в систему. API заполняет пробелы (и подсказывает
    кабинет, если на листе прочерк).
    """
    notes: list[str] = []
    merged: list[MergedItem] = []
    api_count = len(api_items)

    # Лист отдаёт (кабинет, уверенность): штрафы за «203» без корпуса и прочее
    # должны дойти до результата, а не раствориться в сборке.
    sheet_values: list[tuple[str, int]] = []
    for entry in sheet_rooms:
        if isinstance(entry, tuple):
            value, confidence = entry
        else:
            value, confidence = entry, 88
        if value:
            sheet_values.append((value, confidence))

    # Один кабинет на две одинаковые подгруппы — так пишут в колонке «Ауд»,
    # когда обе подгруппы сидят в одном кабинете.
    same_titles = api_count >= 2 and len({item.title.lower() for item in api_items}) == 1
    shared_room = sheet_values[0][0] if (api_count >= 2 and len(sheet_values) == 1 and same_titles) else ""

    for index in range(max(api_count, len(sheet_values))):
        api = api_items[index] if index < api_count else None
        sheet, sheet_confidence = sheet_values[index] if index < len(sheet_values) else ("", 88)
        if shared_room:
            sheet = sheet or shared_room
        if not api and not sheet:
            continue

        item = MergedItem(
            title=api.title if api else "",
            kind=api.kind if api else "",
            teacher=api.teacher if api else "",
            subgroup=api.subgroup if api else (str(index + 1) if len(sheet_values) > 1 else ""),
        )
        if api and api.location and sheet:
            if rooms.same_room(sheet, api.location):
                location, hint = rooms.merge_notation(sheet, api.location)
                item.location = location
                item.confidence = 90 if hint else 95
                item.source = "both"
                if hint:
                    item.note = hint
            else:
                item.location = rooms.format_room(sheet)
                item.confidence = 72
                item.source = "sheet"
                item.note = f"в API «{api.location}»"
                notes.append(f"кабинет на листе «{sheet}», в API «{api.location}»")
        elif sheet:
            item.location = rooms.format_room(sheet)
            item.confidence = max(0, min(100, sheet_confidence))
            item.source = "sheet"
            if shared_room:
                item.confidence = min(item.confidence, 75)
                item.note = "кабинет один на две подгруппы — проверьте"
        elif api and api.location:
            item.location = api.location
            item.confidence = 85
            item.source = "api"
        else:
            item.location = ""
            item.confidence = 0
            item.source = ""
        if not item.title:
            item.note = "кабинет есть на листе, пары нет в API"
            item.confidence = min(item.confidence, 60)
        merged.append(item)

    if len(sheet_values) > api_count and api_count:
        notes.append(f"на листе {len(sheet_values)} каб., в API {api_count} записи")
    if sheet_values and len(sheet_values) < api_count:
        notes.append(f"на листе {len(sheet_values)} каб., в API {api_count} записи")
    return merged, notes
