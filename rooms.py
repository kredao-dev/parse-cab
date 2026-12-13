"""Кабинеты в формате колледжа: «43/4» — кабинет 43 в 4 корпусе.

Обозначение двузначное по смыслу: до косой черты номер кабинета, после —
номер корпуса. Люди привыкли читать именно так, поэтому в результате строка
остаётся в том же виде («43/4»), а модуль лишь приводит к нему все варианты
написания: «43 / 4», «43.4», «4З/4», «каб. 43 корп. 4».

Отдельно поддерживаются нечисловые места: «сп. зал», «упп-1» — это не
кабинет, но и терять их нельзя.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Похожие на цифры буквы, которые встречаются в рукописи и в ответах модели.
LOOKALIKES = str.maketrans(
    {
        "O": "0", "o": "0", "О": "0", "о": "0",
        "З": "3", "з": "3", "Z": "3",
        "Ч": "4", "ч": "4",
        "S": "5", "s": "5",
        "Б": "6", "б": "6", "b": "6",
        "В": "8", "B": "8",
    }
)

ROOM_WORDS = re.compile(
    r"(?i)(кабинет|аудитория|каб\.?|ауд\.?|корпус|корп\.?|room|building)"
)

LOOKALIKE_LETTERS = set("OoОоЗзZЧчSsБбbВB")

MAX_ROOM = 999
MAX_CORPUS = 9


@dataclass(frozen=True)
class Room:
    number: str = ""
    corpus: str = ""
    text: str = ""  # для «сп. зал» и подобных мест

    @property
    def ok(self) -> bool:
        return bool(self.number or self.text)

    def format(self) -> str:
        if self.number:
            return f"{self.number}/{self.corpus}" if self.corpus else self.number
        return self.text

    @property
    def key(self) -> tuple[str, str]:
        """Ключ для сравнения: «43/4» и «43 . 4» дают одно и то же."""
        if self.number:
            return self.number, self.corpus
        text = self.text.lower().replace(" ", "").replace(".", "")
        return text, ""

    @property
    def same_room_other_corpus(self) -> bool:
        return False


def parse_room(value: object) -> Room | None:
    """Разбирает кабинет из ответа модели или из API.

    «43/4», «43 / 4», «43.4», «каб. 43 корп. 4», «4З/4» -> 43 в 4 корпусе.
    Если цифр нет вовсе или остались обычные буквы («сп. зал», «упп-1»),
    это текстовое место, а не кабинет.
    """
    raw = str(value or "").strip()
    if not raw:
        return None
    raw = raw.replace("—", "-").replace("–", "-").replace("\\", "/")
    raw = ROOM_WORDS.sub(" ", raw)
    raw = re.sub(r"\s+", " ", raw).strip(" .,;:")
    if not raw or raw in {"-", "нет", "0"}:
        return None

    letters = {ch for ch in raw if ch.isalpha()}
    if letters - LOOKALIKE_LETTERS:
        text = re.sub(r"\s+", " ", raw.lower()).strip()
        return Room(text=text) if text else None
    if not re.search(r"\d", raw):
        return None

    digits = raw.translate(LOOKALIKES)

    # «каб. 43 корп. 4» после вырезания слов: «43 4» — корпус отдельно.
    spaced = re.fullmatch(r"(\d{2,3})\s+(\d)", digits.strip())
    if spaced:
        number, corpus = spaced.group(1), spaced.group(2)
        if 1 <= int(corpus) <= MAX_CORPUS and int(number) <= MAX_ROOM:
            return Room(number=str(int(number)), corpus=corpus)

    digits = re.sub(r"\s*[/.,]+\s*", "/", digits)
    digits = re.sub(r"\s+", "", digits)

    match = re.fullmatch(r"(\d{1,3})/(\d)", digits)
    if match:
        number, corpus = match.group(1), match.group(2)
        if 1 <= int(corpus) <= MAX_CORPUS and int(number) <= MAX_ROOM:
            return Room(number=str(int(number)), corpus=corpus)

    match = re.fullmatch(r"(\d{1,3})", digits)
    if match and int(match.group(1)) <= MAX_ROOM:
        return Room(number=str(int(match.group(1))))

    # Мусор: несколько чисел или недопустимая дробь — берём первое число.
    match = re.search(r"\d{1,3}", digits)
    if match and int(match.group(0)) <= MAX_ROOM:
        return Room(number=str(int(match.group(0))))
    return None


def format_room(value: object) -> str:
    room = parse_room(value)
    return room.format() if room else ""


def room_key(value: object) -> tuple[str, str]:
    room = parse_room(value)
    return room.key if room else ("", "")


def same_room(left: object, right: object) -> bool:
    """Совпадают ли кабинеты, если писать их по-разному."""
    a, b = parse_room(left), parse_room(right)
    if a is None or b is None:
        return False
    if not a.number or not b.number:
        return a.key == b.key
    if a.number != b.number:
        return False
    if a.corpus and b.corpus:
        return a.corpus == b.corpus
    return True


def merge_notation(sheet: object, api: object) -> tuple[str, str]:
    """Как показать кабинет, если на листе нет корпуса, а в API есть.

    Возвращает (строка, пометка). Пометка пустая, если уточнять нечего.
    """
    a, b = parse_room(sheet), parse_room(api)
    if a is None:
        return (format_room(api), "")
    if b is None or not a.number or not b.number:
        return (a.format(), "")
    if a.number == b.number and not a.corpus and b.corpus:
        return (b.format(), "корпус взят из API")
    return (a.format(), "")
