"""Тесты разбора: нормализация кабинетов, текст предмета, группы, сетка.

Запуск:  python -m unittest discover -s tests -v
Интеграционный тест с моделью требует POLZA_AI_API_KEY и пропускается без него.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import parse_schedule as ps
import rooms
import schedule_api as api_mod
import schedule_grid as sg
import schedule_reader as sr


class RoomNormalizationTest(unittest.TestCase):
    def test_plain_room(self) -> None:
        self.assertEqual(sr.normalize_room("21")[0], "21")
        self.assertEqual(sr.normalize_room(" 305 ") [0], "305")

    def test_room_with_corpus(self) -> None:
        self.assertEqual(sr.normalize_room("86/4")[0], "86/4")
        self.assertEqual(sr.normalize_room("10 / 3")[0], "10/3")

    def test_dash_is_not_room(self) -> None:
        self.assertEqual(sr.normalize_room("-")[0], "")
        self.assertEqual(sr.normalize_room("")[0], "")
        self.assertEqual(sr.normalize_room("нет")[0], "")

    def test_handwritten_lookalikes(self) -> None:
        self.assertEqual(sr.normalize_room("З4")[0], "34")
        self.assertEqual(sr.normalize_room("О5")[0], "5")

    def test_prefixed_room(self) -> None:
        self.assertEqual(sr.normalize_room("каб. 305")[0], "305")
        self.assertEqual(sr.normalize_room("ауд. 21")[0], "21")

    def test_two_numbers_take_first(self) -> None:
        room, penalty, _ = sr.normalize_room("82/50")
        self.assertEqual(room, "82")
        self.assertLess(penalty, 0)

    def test_non_numeric_place(self) -> None:
        self.assertEqual(sr.normalize_room("сп. зал")[0], "сп. зал")
        self.assertEqual(sr.normalize_room("упп-1")[0], "упп-1")

    def test_corpus_notation(self) -> None:
        # «43/4» — кабинет 43 в 4 корпусе.
        self.assertEqual(sr.normalize_room("43 / 4")[0], "43/4")
        self.assertEqual(sr.normalize_room("43.4")[0], "43/4")
        self.assertEqual(sr.normalize_room("каб. 43 корп. 4")[0], "43/4")
        self.assertEqual(sr.normalize_room("4З/4")[0], "43/4")
        self.assertEqual(sr.normalize_room("110/3")[0], "110/3")


class SubjectParsingTest(unittest.TestCase):
    def test_split_subgroup_marker(self) -> None:
        number, subject, kind, teacher = sr.split_subject("1. Физика (практика) Полошков Н. В.")
        self.assertEqual(number, "1")
        self.assertEqual(kind, "практика")
        self.assertTrue(subject.startswith("Физика"))
        self.assertIn("Полошков", teacher)

    def test_split_without_marker(self) -> None:
        number, subject, kind, _teacher = sr.split_subject("биология (лекция) Кутикова Т. Ю.")
        self.assertEqual(number, "")
        self.assertEqual(kind, "лекция")
        self.assertEqual(subject, "биология")


class GroupNameTest(unittest.TestCase):
    def test_heading_style_matches_candidate(self) -> None:
        candidates = ["ИСР-42", "ИСР-32", "ПК-11"]
        name, confidence = ps.resolve_group_name("42ИСР", candidates)
        self.assertEqual(name, "ИСР-42")
        self.assertGreaterEqual(confidence, 90)

    def test_unknown_group_formats_itself(self) -> None:
        name, confidence = ps.resolve_group_name("11ВР", [])
        self.assertEqual(name, "ВР-11")
        self.assertLess(confidence, 90)

    def test_decorated_label(self) -> None:
        self.assertEqual(ps.resolve_group_name("*21ИСР", ["ИСР-21"])[0], "ИСР-21")
        self.assertEqual(ps.resolve_group_name("/11ТЭ", ["ТЭ-11"])[0], "ТЭ-11")


class ApiParsingTest(unittest.TestCase):
    def test_location_formatting(self) -> None:
        self.assertEqual(api_mod.clean_api_location("17./4"), "17/4")
        self.assertEqual(api_mod.clean_api_location("10./4"), "10/4")
        self.assertEqual(api_mod.clean_api_location("сп. зал"), "сп. зал")
        self.assertEqual(api_mod.clean_api_location(""), "")

    def test_title_split(self) -> None:
        self.assertEqual(api_mod.split_api_title("1.уп.08"), ("1", "уп.08"))
        self.assertEqual(api_mod.split_api_title("Физика"), ("", "Физика"))

    def test_payload_picks_date(self) -> None:
        payload = {
            "client_name": "ИСР-42",
            "schedules": [
                {"date": "2026-12-11", "lessons": [{"number": 1, "items": []}]},
                {"date": "2026-12-12", "lessons": [{"number": 1, "items": [{"title": "1.физика", "type": "практика", "partner": "Полошков Н. В.", "location": "21"}]}]},
            ],
        }
        schedule = api_mod.parse_payload(payload, "ИСР-42", "2026-12-12")
        self.assertTrue(schedule.ok)
        self.assertEqual(len(schedule.lessons), 1)
        self.assertEqual(schedule.lessons[0].items[0].location, "21")

    def test_payload_error(self) -> None:
        schedule = api_mod.parse_payload({"detail": "Client not found"}, "32ПКД", "2026-12-12")
        self.assertFalse(schedule.ok)
        self.assertIn("Client not found", schedule.error)


class MergeTest(unittest.TestCase):
    def test_sheet_room_wins_over_api(self) -> None:
        items = [api_mod.ApiItem("физика", "практика", "Полошков", "21")]
        merged, notes = api_mod.merge_lesson(items, ["35"])
        self.assertEqual(merged[0].location, "35")
        self.assertEqual(merged[0].source, "sheet")
        self.assertLess(merged[0].confidence, 80)
        self.assertTrue(notes)

    def test_api_fills_empty_sheet(self) -> None:
        items = [api_mod.ApiItem("Русский язык", "лекция", "Завалий", "53")]
        merged, _ = api_mod.merge_lesson(items, [])
        self.assertEqual(merged[0].location, "53")
        self.assertEqual(merged[0].source, "api")

    def test_both_sources_agree(self) -> None:
        items = [api_mod.ApiItem("физика", "лекция", "Полошков", "21")]
        merged, _ = api_mod.merge_lesson(items, ["21"])
        self.assertEqual(merged[0].confidence, 95)
        self.assertEqual(merged[0].source, "both")

    def test_two_subgroups_two_rooms(self) -> None:
        items = [
            api_mod.ApiItem("физика", "практика", "Полошков", ""),
            api_mod.ApiItem("ин. язык", "лекция", "Лобурец", ""),
        ]
        merged, _ = api_mod.merge_lesson(items, ["21", "59"])
        self.assertEqual([m.location for m in merged], ["21", "59"])

    def test_one_room_for_two_identical_subgroups(self) -> None:
        items = [api_mod.ApiItem("Биология", "лекция", "Кутикова", "") for _ in range(2)]
        merged, _ = api_mod.merge_lesson(items, ["44"])
        self.assertEqual([m.location for m in merged], ["44", "44"])
        self.assertTrue(all(m.confidence <= 75 for m in merged))

    def test_room_without_api_item(self) -> None:
        merged, _ = api_mod.merge_lesson([], ["50/1"])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].location, "50/1")
        self.assertEqual(merged[0].title, "")


class RoomsNotationTest(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(rooms.parse_room("43/4").format(), "43/4")
        self.assertEqual(rooms.parse_room("43").format(), "43")
        self.assertEqual(rooms.parse_room("43/9").format(), "43/9")

    def test_bad_digit_does_not_parse_as_corpus(self) -> None:
        # «82/50» — не «кабинет 82 в 50 корпусе»: корпусов больше 9 не бывает.
        self.assertEqual(rooms.parse_room("82/50").format(), "82")

    def test_compare(self) -> None:
        self.assertTrue(rooms.same_room("17./4", "17/4"))
        self.assertTrue(rooms.same_room("43", "43/4"))
        self.assertFalse(rooms.same_room("43/4", "43/5"))

    def test_merge_notation(self) -> None:
        text, note = rooms.merge_notation("43", "43/4")
        self.assertEqual(text, "43/4")
        self.assertTrue(note)


class JsonParseTest(unittest.TestCase):
    def test_fenced_json(self) -> None:
        payload = sr.parse_json('```json\n{"rooms": ["21"]}\n```')
        self.assertEqual(payload["rooms"], ["21"])

    def test_json_with_leading_text(self) -> None:
        payload = sr.parse_json('Вот ответ: {"room": "5"} — готово')
        self.assertEqual(payload["room"], "5")


@unittest.skipUnless((ROOT / "2.jpg").is_file(), "нет 2.jpg для проверки сетки")
class GridDetectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.grid = sg.detect_grid(cv2.imread(str(ROOT / "2.jpg")))

    def test_six_lessons(self) -> None:
        self.assertEqual(len(self.grid.rows), 6)
        self.assertEqual([row.number for row in self.grid.rows], [1, 2, 3, 4, 5, 6])

    def test_groups(self) -> None:
        self.assertEqual(len(self.grid.groups), 8)

    def test_every_group_has_aud_column(self) -> None:
        for group in self.grid.groups:
            self.assertIsNotNone(group.aud, f"у группы {group.label_span} нет колонки Ауд")
            self.assertLess(group.aud.width, group.subject.width)

    def test_columns_are_adjacent(self) -> None:
        for group in self.grid.groups:
            self.assertEqual(group.subject.x1, group.aud.x0)
            self.assertEqual(group.aud.x1, group.label_span[1])

    def test_rows_do_not_overlap(self) -> None:
        for first, second in zip(self.grid.rows, self.grid.rows[1:]):
            self.assertLessEqual(first.y1, second.y0)


@unittest.skipUnless((ROOT / "1.jpg").is_file(), "нет 1.jpg для проверки сетки")
class GridOtherPhotoTest(unittest.TestCase):
    def test_first_photo_structure(self) -> None:
        grid = sg.detect_grid(cv2.imread(str(ROOT / "1.jpg")))
        self.assertEqual(len(grid.rows), 6)
        self.assertEqual(len(grid.groups), 7)


@unittest.skipUnless(os.environ.get("POLZA_AI_API_KEY"), "нет POLZA_AI_API_KEY")
class IntegrationTest(unittest.TestCase):
    def test_two_photo(self) -> None:
        payload = ps.parse_schedule_images([str(ROOT / "2.jpg")], clients=["ИСР-42"], quiet=True)
        result = payload["result"]
        self.assertIsInstance(result, list)
        self.assertTrue(result, "пустой результат")
        names = {item["client_name"] for item in result}
        self.assertIn("ИСР-42", names)
        group = next(item for item in result if item["client_name"] == "ИСР-42")
        self.assertEqual(group["schedule"]["date"], "2026-12-12")
        self.assertTrue(group["schedule"]["lessons"], "у группы нет пар")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class ServiceFlatTest(unittest.TestCase):
    def test_flat_rows(self):
        # service.app требует ключ при импорте; для этого теста хватает
        # разрешения работать без авторизации и пустого ENV_FILE.
        import os

        os.environ.setdefault("ALLOW_NO_AUTH", "1")
        os.environ.setdefault("ENV_FILE", os.devnull)
        from service.app import _flatten

        result = [
            {"client_name": "Б-21", "schedule": {"date": "2026-12-14", "lessons": [
                {"number": 1, "items": [{"location": "56", "confidence": 88}]},
            ]}},
        ]
        raw = {"groups": [{
            "client_name": "Б-21", "date": "2026-12-14",
            "lessons": [{"number": 1, "items": [
                {"location": "56", "confidence": 88, "subject": "Экономика организации",
                 "kind": "лекция", "teacher": "Ковалева Е. А.", "source": "sheet"},
            ]}],
        }]}
        rows = _flatten(result, raw)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["client_name"], "Б-21")
        self.assertEqual(rows[0]["lesson"], 1)
        self.assertEqual(rows[0]["location"], "56")
        self.assertEqual(rows[0]["source"], "sheet")


class VkTest(unittest.TestCase):
    def test_photos_from_post(self):
        from service import vk

        post = {
            "attachments": [
                {"type": "photo", "photo": {"sizes": [
                    {"width": 320, "height": 240, "url": "u320"},
                    {"width": 1280, "height": 960, "url": "u1280"},
                ]}},
                {"type": "link", "link": {"url": "x"}},
                {"type": "photo", "photo": {"sizes": [{"width": 800, "height": 600, "url": "u800"}]}},
            ]
        }
        self.assertEqual(vk.photos_from_post(post), ["u1280", "u800"])

    def test_date_from_text(self):
        from service import vk

        self.assertEqual(vk.date_from_text("Расписание на 14.12.2026"), "14.12.2026")
        self.assertEqual(vk.date_from_text("на 14.12.26"), "14.12.2026")
        self.assertEqual(vk.date_from_text("14/12/2026"), "14.12.2026")
        self.assertEqual(vk.date_from_text("без даты"), "")
