"""Геометрия таблицы расписания.

Модуль ничего не знает про модели и API: он только находит на фотографии
таблицу, выпрямляет её и возвращает координаты всех ячеек. Дальше эти ячейки
читает распознаватель (`schedule_reader.py`).

Схема работы:

1. Оценка наклона листа по длинным отрезкам (Hough) и поворот на этот угол.
2. Бинаризация через black-hat: тонкие линии сетки видны даже на тёмных и
   засвеченных участках.
3. Морфологическое выделение длинных горизонтальных и вертикальных линий.
4. Узкие колонки «Ауд» отделяются от широких колонок предмета по ширине, поэтому
   шапку не нужно распознавать, чтобы понять структуру.
5. Полосы строк чинятся по медианной высоте: пропущенная линия
   восстанавливается, случайная — отбрасывается. Пары нумеруются с конца
   таблицы, так что обрезанный сверху лист не сдвигает нумерацию.
6. Названия групп читаются из шапки отдельным вызовом.

Всё, что модуль делает, можно посмотреть глазами: `python schedule_grid.py
--debug-dir debug 1.jpg`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Структуры данных
# ---------------------------------------------------------------------------


@dataclass
class Column:
    x0: int
    x1: int
    kind: str  # "num" | "subject" | "aud"

    @property
    def width(self) -> int:
        return self.x1 - self.x0


@dataclass
class Row:
    y0: int
    y1: int
    number: int | None  # None для шапки

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def center(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class Group:
    label_span: tuple[int, int]
    subject: Column | None
    aud: Column | None
    label: str = ""

    @property
    def x0(self) -> int:
        return self.label_span[0]

    @property
    def x1(self) -> int:
        return self.label_span[1]


@dataclass
class Grid:
    image: np.ndarray
    ink: np.ndarray
    table: tuple[int, int, int, int]
    rows: list[Row] = field(default_factory=list)
    cols: list[Column] = field(default_factory=list)
    groups: list[Group] = field(default_factory=list)
    header: tuple[int, int] | None = None  # полоса с названиями групп
    subheader: tuple[int, int] | None = None
    skew: float = 0.0
    notes: list[str] = field(default_factory=list)
    hlines: list[int] = field(default_factory=list)
    vlines: list[int] = field(default_factory=list)

    @property
    def lessons(self) -> list[Row]:
        return [r for r in self.rows if r.number is not None]

    def crop(self, x0: int, y0: int, x1: int, y1: int, pad: int = 0) -> np.ndarray:
        h, w = self.image.shape[:2]
        x0 = max(0, int(x0) - pad)
        y0 = max(0, int(y0) - pad)
        x1 = min(w, int(x1) + pad)
        y1 = min(h, int(y1) + pad)
        if x1 <= x0 or y1 <= y0:
            return np.zeros((1, 1, 3), np.uint8)
        return self.image[y0:y1, x0:x1]

    def ink_crop(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        h, w = self.ink.shape[:2]
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(x1)), min(h, int(y1))
        if x1 <= x0 or y1 <= y0:
            return np.zeros((1, 1), np.uint8)
        return self.ink[y0:y1, x0:x1]

    def ink_ratio(self, x0: int, y0: int, x1: int, y1: int) -> float:
        crop = self.ink_crop(x0, y0, x1, y1)
        if crop.size == 0:
            return 0.0
        return float((crop > 0).mean())


# ---------------------------------------------------------------------------
# Предобработка
# ---------------------------------------------------------------------------


def estimate_skew(gray: np.ndarray) -> float:
    h, w = gray.shape
    edges = cv2.Canny(gray, 50, 150)
    # Линии таблицы длинные, текст — короткий: на маленьких снимках фильтр по
    # длине должен быть от меньшей стороны, иначе наклон не оценивается.
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 1800,
        threshold=50,
        minLineLength=int(0.30 * min(h, w)),
        maxLineGap=10,
    )
    if lines is None:
        return 0.0
    angles: list[float] = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        ang = math.degrees(math.atan2(float(y2 - y1), float(x2 - x1)))
        if abs(ang) > 60:  # почти вертикальный отрезок
            a = ang - 90 if ang > 0 else ang + 90
            if abs(a) < 20:
                angles.append(a)
        elif abs(ang) < 20:  # почти горизонтальный
            angles.append(ang)
    if not angles:
        return 0.0
    return float(np.median(angles))


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.02:
        return image
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(image, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def ink_mask(gray: np.ndarray) -> np.ndarray:
    """Чёрные штрихи на светлом фоне без учёта освещённости.

    black-hat вычитает локальный фон, поэтому тени и пересветы почти не мешают.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, thresh = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return thresh


def _line_mask(ink: np.ndarray, horizontal: bool, frac: float) -> np.ndarray:
    h, w = ink.shape
    length = max(20, int((w if horizontal else h) * frac))
    kernel = (
        cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1))
        if horizontal
        else cv2.getStructuringElement(cv2.MORPH_RECT, (1, length))
    )
    return cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)


def _segments(mask: np.ndarray, horizontal: bool, min_len: int) -> list[tuple[float, int, int, int]]:
    """Возвращает (центр, длина, начало, конец) найденных отрезков."""
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    items: list[tuple[float, int, int, int]] = []
    for i in range(1, count):
        x, y, w, h, _area = stats[i]
        if horizontal:
            if w >= min_len:
                items.append((y + h / 2.0, int(w), int(x), int(x + w)))
        else:
            if h >= min_len:
                items.append((x + w / 2.0, int(h), int(y), int(y + h)))
    return items


def _cluster(items: Iterable[tuple[float, int, int, int]], gap: int = 8) -> list[tuple[float, int, int, int]]:
    ordered = sorted(items, key=lambda v: v[0])
    clusters: list[list[tuple[float, int, int, int]]] = []
    for item in ordered:
        if clusters and item[0] - clusters[-1][-1][0] <= gap:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    result: list[tuple[float, int, int, int]] = []
    for cluster in clusters:
        weight = sum(c[1] for c in cluster)
        pos = sum(c[0] * c[1] for c in cluster) / weight if weight else cluster[0][0]
        start = min(c[2] for c in cluster)
        end = max(c[3] for c in cluster)
        result.append((pos, int(weight), start, end))
    return result


def _median(values: Sequence[float], fallback: float = 0.0) -> float:
    values = [v for v in values if v > 0]
    if not values:
        return fallback
    return float(np.median(values))


# ---------------------------------------------------------------------------
# Поиск сетки
# ---------------------------------------------------------------------------


def detect_grid(image: np.ndarray) -> Grid:
    # Мелкие снимки (640×480): апскейл и более частые зонды линий. На таком
    # размере штрихи сетки тонкие и рвутся, поэтому ядра короче обычных.
    small = min(image.shape[:2]) < 700
    if small:
        image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    skew = estimate_skew(gray)
    rectified = rotate(image, skew)
    gray_r = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
    ink = ink_mask(gray_r)
    height, width = ink.shape

    frac, min_len = (0.05, 0.05) if small else (0.10, 0.08)
    hmask = _line_mask(ink, True, frac)
    vmask = _line_mask(ink, False, frac)
    h_raw = _segments(hmask, True, int(min_len * width))
    v_raw = _segments(vmask, False, int(min_len * height))
    if not h_raw or not v_raw:
        raise ValueError("не найдены линии таблицы")

    v_clusters = _cluster(v_raw, gap=10)
    h_clusters = _cluster(h_raw, gap=10)
    vx = _merge_close([int(round(c[0])) for c in v_clusters], 10)
    ys = _merge_close([int(round(c[0])) for c in h_clusters], 10)
    if len(vx) < 4 or len(ys) < 4:
        raise ValueError("слишком мало линий таблицы")

    top = _median([c[2] for c in v_clusters], 0)
    bottom = _median([c[3] for c in v_clusters], height)
    grid = Grid(
        image=rectified,
        ink=ink,
        table=(vx[0], int(top), vx[-1], int(bottom)),
        skew=skew,
    )

    grid.vlines = list(vx)
    grid.hlines = list(ys)
    grid.cols, grid.groups = _build_columns(grid, vx)
    grid.rows, header_bottom = _build_rows(grid, ys)
    if not grid.rows:
        raise ValueError("не найдены строки пар")

    grid.subheader = (grid.rows[0].y0 - min(60, max(20, int(grid.rows[0].height * 0.5))),
                      grid.rows[0].y0)
    grid.header = (max(grid.table[1], grid.subheader[0] - max(16, int(grid.rows[0].height * 0.45))),
                   grid.subheader[0])
    return grid


def _merge_close(values: list[int], gap: int) -> list[int]:
    merged: list[int] = []
    for value in sorted(values):
        if merged and value - merged[-1] <= gap:
            merged[-1] = int(round((merged[-1] + value) / 2))
        else:
            merged.append(value)
    return merged


def _split_threshold(widths: Sequence[int]) -> float:
    """Порог «узкая колонка / широкая»: ищем наибольший разрыв в ширинах.

    Колонки «Ауд» в 3-5 раз уже колонок предмета, поэтому в отсортированном
    ряду есть очевидный скачок. Это устойчивее k-средних: один «широкий»
    артефакт (склеенные колонки) не сдвигает порог.
    """
    values = sorted(w for w in widths if w >= 8)
    if len(values) >= 2:
        best_ratio, best_index = 0.0, -1
        for i in range(len(values) - 1):
            ratio = values[i + 1] / max(1, values[i])
            if ratio > best_ratio:
                best_ratio, best_index = ratio, i
        if best_ratio >= 1.6 and best_index >= 0:
            return math.sqrt(values[best_index] * values[best_index + 1])
    return _kmeans_split(widths)


def _kmeans_split(widths: Sequence[int]) -> float:
    """Возвращает порог, делящий ширины на «предмет» и «Ауд»."""
    if not widths:
        return 0.0
    small, large = float(min(widths)), float(max(widths))
    if large - small < 6:
        return large
    for _ in range(24):
        mid = (small + large) / 2
        a = [w for w in widths if w <= mid]
        b = [w for w in widths if w > mid]
        if not a or not b:
            break
        small = float(np.mean(a))
        large = float(np.mean(b))
    return (small + large) / 2


def _column_ink(grid: Grid, column: Column) -> float:
    """Доля чёрных пикселей в колонке по всей высоте таблицы."""
    y0 = grid.rows[0].y0 if grid.rows else grid.table[1]
    y1 = grid.rows[-1].y1 if grid.rows else grid.table[3]
    return grid.ink_ratio(column.x0 + 2, y0, column.x1 - 2, y1)


def _build_columns(grid: Grid, vx: list[int]) -> tuple[list[Column], list[Group]]:
    """Колонки: «№», затем пары «предмет» + узкая «Ауд»."""
    left = vx[0]
    num_right = vx[1]
    columns: list[Column] = [Column(left, num_right, "num")]

    rest = vx[1:]
    widths = [b - a for a, b in zip(rest, rest[1:]) if b - a >= 8]
    if not widths:
        raise ValueError("не удалось измерить ширину колонок")
    threshold = _split_threshold(widths)

    for x0, x1 in zip(rest, rest[1:]):
        w = x1 - x0
        if w < 8:
            continue
        columns.append(Column(x0, x1, "aud" if w <= threshold else "subject"))

    # Слишком узкие «предметы» — обычно след текста, а не граница колонки:
    # приклеиваем такую полосу к соседней широкой.
    subject_widths = [c.width for c in columns if c.kind == "subject"]
    if subject_widths:
        min_subject = _median(subject_widths) * 0.55
        cleaned: list[Column] = []
        for col in columns:
            if (
                col.kind == "subject"
                and col.width < min_subject
                and cleaned
                and cleaned[-1].kind in ("subject", "aud")
            ):
                prev = cleaned[-1]
                cleaned[-1] = Column(prev.x0, col.x1, prev.kind)
            else:
                cleaned.append(col)
        columns = cleaned

    # Артефакты у края листа: справа иногда ловится пустая полоса-рамка.
    median_width = _median(widths)
    while len(columns) > 3:
        last = columns[-1]
        if last.width < median_width * 0.75 and _column_ink(grid, last) < 0.004:
            columns.pop()
        else:
            break

    groups: list[Group] = []
    i = 1
    while i < len(columns):
        col = columns[i]
        if col.kind == "aud":
            # Осиротевшая «Ауд» без колонки предмета — артефакт у края листа.
            i += 1
            continue
        aud = columns[i + 1] if i + 1 < len(columns) and columns[i + 1].kind == "aud" else None
        groups.append(Group(label_span=(col.x0, (aud or col).x1), subject=col, aud=aud))
        i += 2 if aud else 1
    if not groups:
        raise ValueError("не найдены колонки групп")
    return columns, groups


def _has_digit(grid: Grid, column: Column, band: tuple[int, int]) -> bool:
    """Есть ли в полосе цифра номера пары (а не знак «№» и не штрих)."""
    y0, y1 = band
    if y1 - y0 < 8:
        return False
    sub = grid.ink_crop(column.x0 + 3, y0 + 2, column.x1 - 3, y1 - 2)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(sub, 8)
    best = 0
    for i in range(1, count):
        _x, _y, w, h, area = stats[i]
        if 6 <= h <= 28 and 2 <= w <= 16 and area >= 10 and w / max(1, h) < 1.15:
            best = max(best, int(area))
    return best > 0


def _build_rows(grid: Grid, ys: list[int]) -> tuple[list[Row], int]:
    num = next((c for c in grid.cols if c.kind == "num"), grid.cols[0])
    lines = [float(y) for y in ys if grid.table[1] - 10 <= y <= grid.table[3] + 10]
    if not lines:
        raise ValueError("не найдены горизонтальные линии")
    if lines[0] > grid.table[1] + 6:
        lines.insert(0, float(grid.table[1]))
    if lines[-1] < grid.table[3] - 6:
        lines.append(float(grid.table[3]))
    bands = [(int(a), int(b)) for a, b in zip(lines, lines[1:]) if b - a >= 8]
    if not bands:
        raise ValueError("не найдены полосы строк")

    heights = [b - a for a, b in bands]
    median_h = _median([h for h in heights if h >= 20], _median(heights, 1.0))
    digit_flags = [_has_digit(grid, num, band) for band in bands]

    if sum(digit_flags) >= 3:
        rows: list[tuple[int, int]] = []
        prev_index: int | None = None
        for i, has in enumerate(digit_flags):
            if not has:
                continue
            if prev_index is not None and i > prev_index + 1:
                gap = sum(bands[k][1] - bands[k][0] for k in range(prev_index + 1, i))
                if gap >= median_h * 0.45:
                    prev_index = None
            if prev_index is not None and i > prev_index + 1:
                merged_h = bands[i][1] - rows[-1][0]
                if merged_h <= median_h * 1.4:
                    rows[-1] = (rows[-1][0], bands[i][1])
                else:
                    rows.append(bands[i])
            else:
                rows.append(bands[i])
            prev_index = i
        # Знак «№» в шапке иногда проходит фильтр цифры — убираем лишние сверху.
        if len(rows) > 6:
            rows = rows[-6:]
        # Нижняя пара могла быть обрезана краем листа — тянем её до края.
        if rows and rows[-1][1] - rows[-1][0] < median_h * 0.6:
            bottom = int(min(grid.image.shape[0] - 4, rows[-1][0] + median_h))
            if bottom > rows[-1][1]:
                rows[-1] = (rows[-1][0], bottom)
        result = [Row(a, b, i + 1) for i, (a, b) in enumerate(rows)]
        if result:
            return result, result[0].y0

    # Запасной вариант: последние шесть высоких полос.
    tall = [(a, b) for a, b in bands if (b - a) >= median_h * 0.55][-6:]
    if not tall:
        raise ValueError("не найдены полосы строк")
    rows2 = [Row(a, b, i + 1) for i, (a, b) in enumerate(tall)]
    grid.notes.append("пары разбиты по линиям, а не по цифрам")
    return rows2, rows2[0].y0


# ---------------------------------------------------------------------------
# Отладочная визуализация
# ---------------------------------------------------------------------------


def draw_debug(grid: Grid) -> np.ndarray:
    vis = grid.image.copy()
    for row in grid.rows:
        cv2.rectangle(vis, (grid.table[0], row.y0), (grid.table[2], row.y1), (0, 0, 255), 1)
        cv2.putText(vis, str(row.number), (grid.table[0] + 3, row.y0 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    if grid.header:
        cv2.rectangle(vis, (grid.table[0], grid.header[0]), (grid.table[2], grid.header[1]),
                      (255, 0, 0), 2)
    for group in grid.groups:
        x0, x1 = group.label_span
        if group.aud is not None:
            for row in grid.lessons:
                cv2.rectangle(vis, (group.aud.x0, row.y0), (group.aud.x1, row.y1), (0, 200, 0), 1)
    return vis


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Отладка поиска таблицы расписания")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--debug-dir", default="debug_grid")
    args = parser.parse_args(argv)
    out = Path(args.debug_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.images:
        path = Path(name)
        image = cv2.imread(str(path))
        if image is None:
            print(f"{name}: не читается")
            continue
        try:
            grid = detect_grid(image)
        except ValueError as exc:
            print(f"{name}: ОШИБКА {exc}")
            continue
        print(f"{name}: skew={grid.skew:.2f} groups={len(grid.groups)} rows={len(grid.rows)}")
        print(f"  rows={[(r.number, r.y0, r.y1) for r in grid.rows]}")
        print(f"  cols={[(c.kind, c.width) for c in grid.cols]}")
        print(f"  notes={grid.notes}")
        cv2.imwrite(str(out / f"{path.stem}_grid.png"), draw_debug(grid))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
