"""Тесты микросервиса (service/app.py): без сети и без модели.

Парсер, скачивание фото и список групп подменяются заглушками.
Запуск:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Окружение — до импорта service.app (он читает переменные при загрузке).
_TMP = tempfile.mkdtemp()
os.environ["DATA_DIR"] = os.path.join(_TMP, "data")
os.environ["SERVICE_API_KEY"] = "test-key"
os.environ["ENV_FILE"] = os.path.join(_TMP, "no-such.env")  # не читать настоящий .env
os.environ.pop("ALLOW_NO_AUTH", None)

from fastapi.testclient import TestClient  # noqa: E402

import service.app as a  # noqa: E402

TAG = "#Расписаниезанятий@couples_schedul"
H = {"X-API-Key": "test-key"}


def item(location: str, confidence: int, subgroup: str = "", subject: str = "физика") -> dict:
    return {
        "location": location, "confidence": confidence, "subject": subject, "kind": "лек",
        "teacher": "А. Б.", "subgroup": subgroup, "note": "", "source": "sheet",
    }


def payload(groups: list[dict], pages: int = 1) -> dict:
    result = [
        {"client_name": g["client_name"], "client_confidence": g["client_confidence"],
         "schedule": {"date": g["date"], "lessons": []}}
        for g in groups
    ]
    return {"result": result,
            "raw": {"groups": groups, "warnings": [], "cost_rub": 0.5, "pages": [f"{i}.jpg" for i in range(pages)]}}


GROUP = {
    "client_name": "ИСР-42", "client_confidence": 96, "date": "2026-12-14", "labels": [], "warnings": [],
    "lessons": [
        {"number": 1, "items": [item("21", 88, "1"), item("59", 40, "2", "информатика")]},
        {"number": 2, "items": [item("43/4", 95)]},
        {"number": 3, "items": [item("", 0)]},
    ],
}


def event(text: str = TAG, photos: int = 1, post_id: int = 5) -> dict:
    attachments = [
        {"type": "photo", "photo": {"sizes": [{"url": f"https://x/{i}.jpg", "width": 100, "height": 100}]}}
        for i in range(photos)
    ]
    return {"type": "wall_post_new", "event_id": f"ev{post_id}",
            "object": {"id": post_id, "owner_id": -1, "date": 1765500000, "text": text, "attachments": attachments}}


def fake_download(url, target, **kwargs):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"x")
    return target


class ServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        a._jobs.clear()
        a._post_jobs.clear()
        self.parse = mock.patch.object(a.ps, "parse_schedule_images", return_value=payload([GROUP])).start()
        mock.patch.object(a.vk_mod, "download", side_effect=fake_download).start()
        mock.patch.object(a, "_candidates", return_value=[]).start()
        self.addCleanup(mock.patch.stopall)
        self.client = TestClient(a.app)

    def wait(self, job_id: str) -> dict:
        status: dict = {}
        for _ in range(100):
            status = self.client.get(f"/jobs/{job_id}", headers=H).json()
            if status["status"] in ("done", "failed"):
                return status
            time.sleep(0.05)
        self.fail(f"задание не завершилось: {status}")

    def post_event(self, **kwargs) -> dict:
        r = self.client.post("/vk/event", json=event(**kwargs), headers=H)
        self.assertEqual(r.status_code, 202, r.text)
        return r.json()

    # --- доступ -----------------------------------------------------------

    def test_requires_api_key(self) -> None:
        self.assertEqual(self.client.post("/vk/event", json=event()).status_code, 401)
        self.assertEqual(self.client.get("/jobs").status_code, 401)
        self.assertEqual(self.client.get("/jobs", headers={"X-API-Key": "wrong"}).status_code, 401)
        self.assertEqual(self.client.get("/jobs", headers=H).status_code, 200)
        self.assertEqual(self.client.get("/health").status_code, 200)  # health без ключа

    def test_health_does_not_leak_paths(self) -> None:
        body = self.client.get("/health").json()
        self.assertNotIn("data_dir", body)
        self.assertTrue(body["auth"])

    # --- ВК ---------------------------------------------------------------

    def test_post_without_tag_is_skipped(self) -> None:
        r = self.client.post("/vk/event", json=event(text="просто новости"), headers=H)
        self.assertTrue(r.json()["skipped"])
        self.parse.assert_not_called()
        self.assertEqual(a._jobs, {})

    def test_tag_without_photo_is_400(self) -> None:
        r = self.client.post("/vk/event", json=event(photos=0), headers=H)
        self.assertEqual(r.status_code, 400)

    def test_tag_is_case_insensitive_and_date_from_text(self) -> None:
        resp = self.post_event(text="Расписание на 14.12.2026 " + TAG.lower())
        self.wait(resp["job_id"])
        self.assertEqual(self.parse.call_args.kwargs["date"], "14.12.2026")

    def test_same_post_twice_runs_once(self) -> None:
        first = self.post_event()
        second = self.post_event()
        self.assertEqual(first["job_id"], second["job_id"])
        self.assertTrue(second["duplicate"])
        self.wait(first["job_id"])
        third = self.post_event()  # и после завершения — тот же результат, без нового разбора
        self.assertEqual(third["job_id"], first["job_id"])
        self.assertEqual(self.parse.call_count, 1)
        self.assertEqual(len(a._jobs), 1)

    def test_different_posts_run_separately(self) -> None:
        one = self.post_event(post_id=1)
        two = self.post_event(post_id=2)
        self.assertNotEqual(one["job_id"], two["job_id"])
        self.wait(one["job_id"])
        self.wait(two["job_id"])

    def test_failed_post_can_be_retried(self) -> None:
        self.parse.side_effect = RuntimeError("модель недоступна")
        first = self.post_event()
        self.assertEqual(self.wait(first["job_id"])["status"], "failed")
        self.parse.side_effect = None
        self.parse.return_value = payload([GROUP])
        retry = self.post_event()
        self.assertNotEqual(retry["job_id"], first["job_id"])
        self.assertNotIn("duplicate", retry)
        self.assertEqual(self.wait(retry["job_id"])["status"], "done")

    def test_delete_frees_post_for_rerun(self) -> None:
        first = self.post_event()
        self.wait(first["job_id"])
        self.assertEqual(self.client.delete(f"/jobs/{first['job_id']}", headers=H).status_code, 200)
        again = self.post_event()
        self.assertNotEqual(again["job_id"], first["job_id"])
        self.wait(again["job_id"])

    # --- результат --------------------------------------------------------

    def test_flat_is_one_row_per_subgroup_with_review_flag(self) -> None:
        job_id = self.post_event()["job_id"]
        self.assertEqual(self.wait(job_id)["status"], "done")
        rows = self.client.get(f"/jobs/{job_id}/flat", headers=H).json()
        by_key = {(r["lesson"], r["item_index"]): r for r in rows}
        self.assertEqual(len(rows), 4)  # две подгруппы + ещё две пары
        self.assertEqual(by_key[(1, 0)]["location"], "21")
        self.assertFalse(by_key[(1, 0)]["needs_review"])
        self.assertEqual(by_key[(1, 1)]["location"], "59")  # вторая подгруппа не теряется
        self.assertTrue(by_key[(1, 1)]["needs_review"])
        self.assertIn("40", by_key[(1, 1)]["review_reason"])
        self.assertFalse(by_key[(2, 0)]["needs_review"])
        self.assertTrue(by_key[(3, 0)]["needs_review"])  # кабинет не прочитан
        self.assertIn("не прочитан", by_key[(3, 0)]["review_reason"])

    def test_unsure_group_flags_all_rows(self) -> None:
        group = dict(GROUP, client_confidence=50)
        self.parse.return_value = payload([group])
        job_id = self.post_event()["job_id"]
        self.wait(job_id)
        rows = self.client.get(f"/jobs/{job_id}/flat", headers=H).json()
        self.assertTrue(all(r["needs_review"] for r in rows))

    def test_empty_result_is_failed_not_done(self) -> None:
        self.parse.return_value = payload([])
        status = self.wait(self.post_event()["job_id"])
        self.assertEqual(status["status"], "failed")
        self.assertIn("ни одной группы", status["error"])

    def test_dropped_page_produces_warning(self) -> None:
        self.parse.return_value = payload([GROUP], pages=1)  # прочитан 1 лист из 2
        status = self.wait(self.post_event(photos=2)["job_id"])
        self.assertEqual(status["status"], "done")
        self.assertTrue(any("1 из 2" in w for w in status["warnings"]), status["warnings"])


class StartupTest(unittest.TestCase):
    """Проверки загрузки конфигурации — в отдельном процессе, как при реальном запуске."""

    def run_app(self, env_file_text: str | None, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items()
               if k not in {"SERVICE_API_KEY", "POLZA_AI_MODEL", "ALLOW_NO_AUTH", "ENV_FILE", "VK_REQUIRED_HASHTAG"}}
        env["DATA_DIR"] = tempfile.mkdtemp()
        if env_file_text is not None:
            path = Path(tempfile.mkdtemp()) / ".env"
            path.write_text(env_file_text, encoding="utf-8")
            env["ENV_FILE"] = str(path)
        else:
            env["ENV_FILE"] = os.path.join(tempfile.mkdtemp(), "none.env")
        env.update(extra_env or {})
        code = "import service.app as a; print(repr(a.API_KEY), a.MODEL)"
        return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=60)

    def test_key_and_model_from_dotenv_are_applied(self) -> None:
        proc = self.run_app("SERVICE_API_KEY=from-dotenv\nPOLZA_AI_MODEL=my/model\n")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.split(), ["'from-dotenv'", "my/model"])

    def test_real_env_wins_over_dotenv(self) -> None:
        proc = self.run_app("SERVICE_API_KEY=from-dotenv\n", {"SERVICE_API_KEY": "from-env"})
        self.assertIn("'from-env'", proc.stdout)

    def test_refuses_to_start_without_key(self) -> None:
        proc = self.run_app("POLZA_AI_API_KEY=x\n")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("SERVICE_API_KEY", proc.stderr)

    def test_allow_no_auth_escape_hatch(self) -> None:
        proc = self.run_app("ALLOW_NO_AUTH=1\n")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("''", proc.stdout)


if __name__ == "__main__":
    unittest.main()
