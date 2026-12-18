"""Микросервис разбора расписания по фото.

Один HTTP-сервис: принимает фотографии, отдаёт JSON с кабинетами в формате
электронного расписания. Задания выполняются в фоне (разбор 10 листов занимает
несколько минут), результат лежит на диске и переживает перезапуск.

Запуск:
    uvicorn service.app:app --host 0.0.0.0 --port 8080

Эндпоинты:
    GET  /health                     — жив ли, какая модель
    POST /jobs                       — загрузить фото (multipart, несколько файлов)
    GET  /jobs                       — список заданий
    GET  /jobs/{id}                  — статус и прогресс
    GET  /jobs/{id}/result           — результат в формате ожидаемого JSON
    GET  /jobs/{id}/flat             — плоский список для загрузки в базу (строка = кабинет одной подгруппы)
    DELETE /jobs/{id}                — удалить задание и его файлы
    GET  /groups                     — список групп из электронного расписания

Доступ: SERVICE_API_KEY обязателен, все запросы (кроме /health) требуют
заголовок X-API-Key. Для локальной отладки без ключа: ALLOW_NO_AUTH=1.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

import parse_schedule as ps  # noqa: E402
import schedule_api as api_mod  # noqa: E402
from service import vk as vk_mod  # noqa: E402

# .env читаем до любых os.environ.get ниже, иначе ключ и модель из него не подхватятся.
# Уже заданные переменные окружения (Docker, systemd) не перезаписываются.
ps.load_dotenv(os.environ.get("ENV_FILE") or BASE_DIR / ".env")

log = logging.getLogger("parse-cab")

DATA_DIR = Path(os.environ.get("DATA_DIR", BASE_DIR / "data"))
JOBS_DIR = DATA_DIR / "jobs"
MODEL = os.environ.get("POLZA_AI_MODEL", ps.DEFAULT_MODEL)
FALLBACKS = [name.strip() for name in os.environ.get("POLZA_AI_FALLBACK", "").split(",") if name.strip()]
SCHEDULE_API = os.environ.get("SCHEDULE_API_URL", api_mod.DEFAULT_API_URL)
CLIENTS_URL = os.environ.get("CLIENTS_URL", ps.DEFAULT_CLIENTS_URL)
API_KEY = os.environ.get("SERVICE_API_KEY", "")
REQUIRED_HASHTAG = os.environ.get("VK_REQUIRED_HASHTAG", vk_mod.REQUIRED_HASHTAG)
VK_TOKEN = os.environ.get("VK_ACCESS_TOKEN", "")
VK_CONFIRMATION_CODE = os.environ.get("VK_CONFIRMATION_CODE", "")
VK_SECRET = os.environ.get("VK_SECRET", "")
SCHEDULE_BACKEND_URL = os.environ.get("SCHEDULE_BACKEND_URL", "").rstrip("/")
SCHEDULE_BACKEND_TOKEN = os.environ.get("SCHEDULE_BACKEND_TOKEN", "")
WORKERS = int(os.environ.get("WORKERS", "1"))
MAX_FILES = int(os.environ.get("MAX_FILES", "20"))
MAX_FILE_MB = int(os.environ.get("MAX_FILE_MB", "25"))

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}

ALLOW_NO_AUTH = os.environ.get("ALLOW_NO_AUTH", "") == "1"
# Ниже этой уверенности строка помечается needs_review (проверить глазами)
REVIEW_THRESHOLD = int(os.environ.get("REVIEW_THRESHOLD", "70"))

if not API_KEY and not ALLOW_NO_AUTH:
    raise RuntimeError(
        "не задан SERVICE_API_KEY: без него любой сможет запускать платные разборы. "
        "Задайте ключ в .env (для локальной отладки — ALLOW_NO_AUTH=1)."
    )
if not API_KEY:
    log.warning("SERVICE_API_KEY не задан, авторизация отключена (ALLOW_NO_AUTH=1)")

JOBS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="parse-cab", version="1.0.0", description="Разбор расписания по фотографиям")
_pool = ThreadPoolExecutor(max_workers=WORKERS)
_lock = threading.Lock()
_jobs: dict[str, "Job"] = {}
_post_jobs: dict[str, str] = {}  # «owner_id_post_id» -> job_id: один пост = один разбор


# ---------------------------------------------------------------------------
# Задания
# ---------------------------------------------------------------------------


@dataclass
class Job:
    id: str
    status: str = "queued"  # queued | running | done | failed
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    date: str = ""
    group: str = ""
    files: list[str] = field(default_factory=list)
    photo_urls: list[str] = field(default_factory=list)
    post: str = ""
    pages_total: int = 0
    pages_done: int = 0
    groups: int = 0
    rooms: int = 0
    items: int = 0
    cost_rub: float = 0.0
    error: str = ""
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0
    upload_status: str = ""  # skipped | done | failed
    upload_error: str = ""
    upload_result: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("files", None)
        data.pop("photo_urls", None)
        data["files_count"] = len(self.files) or len(self.photo_urls)
        return data

    def save(self) -> None:
        path = JOBS_DIR / self.id / "job.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @property
    def dir(self) -> Path:
        return JOBS_DIR / self.id


def _load_jobs() -> None:
    for job_file in sorted(JOBS_DIR.glob("*/job.json")):
        try:
            payload = json.loads(job_file.read_text(encoding="utf-8"))
            job = Job(**payload)
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        if job.status in ("running", "queued"):
            job.status = "failed"
            job.error = "сервис перезапущен во время разбора"
            job.save()
        _jobs[job.id] = job
        if job.post and job.status != "failed":
            _post_jobs[job.post] = job.id


_load_jobs()


def _require_key(x_api_key: str | None = Header(default=None)) -> None:
    if API_KEY and not secrets.compare_digest((x_api_key or "").encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="неверный или отсутствующий X-API-Key")


# ---------------------------------------------------------------------------
# Разбор
# ---------------------------------------------------------------------------


def _candidates() -> list[str]:
    try:
        return ps.fetch_candidate_groups(CLIENTS_URL, DATA_DIR / "cache")
    except Exception:  # noqa: BLE001 - без списка тоже работаем
        return []


def _upload_to_backend(result: list[dict[str, Any]]) -> dict[str, Any]:
    """Отправляет распознанные кабинеты в backend расписания."""
    if not SCHEDULE_BACKEND_URL:
        return {"skipped": True, "reason": "SCHEDULE_BACKEND_URL не задан"}
    url = f"{SCHEDULE_BACKEND_URL}/api/schedule/ai/locations"
    body = json.dumps(result, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if SCHEDULE_BACKEND_TOKEN:
        headers["X-API-TOKEN"] = SCHEDULE_BACKEND_TOKEN
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"backend {exc.code}: {detail[:500]}") from exc
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {"raw": raw[:500]}


def _flatten(result: list[dict[str, Any]], raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Плоский список для базы: одна строка = кабинет одной подгруппы одной пары.

    `item_index` — порядок подгруппы в паре сверху вниз (0 — верхняя строка).
    `needs_review` = true, если кабинет не прочитан, уверенность ниже порога
    (REVIEW_THRESHOLD, по умолчанию 70) или код группы распознан неуверенно.
    """
    rows: list[dict[str, Any]] = []
    for group in raw.get("groups", []):
        name = group.get("client_name", "")
        date = group.get("date", "")
        group_confidence = group.get("client_confidence")
        group_confidence = 100 if group_confidence is None else int(group_confidence)
        for lesson in group.get("lessons", []):
            for index, item in enumerate(lesson.get("items") or []):
                location = str(item.get("location") or "")
                confidence = int(item.get("confidence") or 0)
                reasons = []
                if not location:
                    reasons.append("кабинет не прочитан")
                if confidence < REVIEW_THRESHOLD:
                    reasons.append(f"уверенность {confidence} ниже {REVIEW_THRESHOLD}")
                if group_confidence < REVIEW_THRESHOLD:
                    reasons.append(f"группа распознана неуверенно ({group_confidence})")
                rows.append(
                    {
                        "client_name": name,
                        "client_confidence": group_confidence,
                        "date": date,
                        "lesson": lesson.get("number"),
                        "item_index": index,
                        "subgroup": item.get("subgroup", ""),
                        "subject": item.get("subject", ""),
                        "kind": item.get("kind", ""),
                        "teacher": item.get("teacher", ""),
                        "location": location,
                        "confidence": confidence,
                        "source": item.get("source", ""),
                        "note": item.get("note", ""),
                        "needs_review": bool(reasons),
                        "review_reason": "; ".join(reasons),
                    }
                )
    rows.sort(key=lambda row: (row["date"], row["client_name"], row["lesson"] or 0, row["item_index"]))
    return rows


def _run_job(job: Job) -> None:
    started = time.time()
    job.status = "running"
    job.save()
    try:
        if job.photo_urls and not job.files:
            input_dir = job.dir / "input"
            for index, url in enumerate(job.photo_urls, start=1):
                suffix = Path(url.split("?")[0]).suffix.lower()
                if suffix not in ALLOWED_EXT:
                    suffix = ".jpg"
                name = f"{index:02d}{suffix}"
                vk_mod.download(url, input_dir / name)
                job.files.append(name)
            job.pages_total = len(job.files)
            job.save()

        images = [str(job.dir / "input" / name) for name in job.files]
        payload = ps.parse_schedule_images(
            images,
            date=job.date,
            group=job.group,
            clients=_candidates(),
            model=MODEL,
            fallback_models=FALLBACKS,
            cache_dir=DATA_DIR / "cache",
            concurrency=min(4, max(1, len(images))),
            use_api=True,
            api_url=SCHEDULE_API,
        )
        result = payload["result"]
        raw = payload["raw"]
        (job.dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        (job.dir / "raw.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        (job.dir / "flat.json").write_text(
            json.dumps(_flatten(result, raw), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if not result:
            raise RuntimeError("ни одной группы не распознано (см. raw.json и лог сервиса)")
        items = [item for group in raw["groups"] for lesson in group["lessons"] for item in lesson["items"]]
        job.groups = len(result)
        job.items = len(items)
        job.rooms = sum(1 for item in items if item.get("location"))
        job.cost_rub = float(raw.get("cost_rub") or 0)
        job.warnings = list(raw.get("warnings") or [])
        pages_read = len(raw.get("pages") or [])
        if pages_read < len(images):
            # при нескольких листах парсер молча пропускает нечитаемый — не скрываем это
            job.warnings.append(f"разобрано листов {pages_read} из {len(images)}: остальные не удалось прочитать")
        job.pages_done = job.pages_total

        if SCHEDULE_BACKEND_URL:
            try:
                job.upload_result = _upload_to_backend(result)
                job.upload_status = "done"
                log.info("job %s: загружено в backend: %s", job.id, job.upload_result)
            except Exception as exc:  # noqa: BLE001
                job.upload_status = "failed"
                job.upload_error = f"{type(exc).__name__}: {exc}"
                job.warnings.append(f"не удалось загрузить в backend: {job.upload_error}")
                log.exception("job %s: ошибка загрузки в backend", job.id)
        else:
            job.upload_status = "skipped"

        job.status = "done"
    except Exception as exc:  # noqa: BLE001 - задание не должно ронять сервис
        job.status = "failed"
        job.error = f"{type(exc).__name__}: {exc}"
    finally:
        job.seconds = round(time.time() - started, 1)
        job.updated_at = datetime.now(timezone.utc).isoformat()
        job.save()


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL,
        "fallbacks": FALLBACKS,
        "schedule_api": SCHEDULE_API,
        "backend_upload": bool(SCHEDULE_BACKEND_URL),
        "workers": WORKERS,
        "jobs": len(_jobs),
        "auth": bool(API_KEY),
    }


@app.get("/groups", dependencies=[Depends(_require_key)])
def groups() -> dict[str, Any]:
    candidates = _candidates()
    return {"count": len(candidates), "groups": candidates}


def _job_from_post(post: dict, date: str, group: str) -> tuple[Job, bool] | None:
    """Задание по посту. None — пост не наш (нет хештега).

    Возвращает (задание, повтор): если этот пост уже разбирается или разобран,
    отдаётся прежнее задание и новый платный разбор не запускается.
    """
    text = str(post.get("text") or "")
    if not vk_mod.has_required_hashtag(text, REQUIRED_HASHTAG):
        return None
    urls = vk_mod.photos_from_post(post)
    if not urls:
        raise HTTPException(status_code=400, detail="в посте нет фотографий")
    if len(urls) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"слишком много фото (максимум {MAX_FILES})")
    resolved_date = ps.normalize_date(date) or vk_mod.date_from_text(text)
    post_key = f"{post.get('owner_id', '')}_{post['id']}" if post.get("id") else ""
    with _lock:
        if post_key:
            existing = _jobs.get(_post_jobs.get(post_key, ""))
            if existing is not None and existing.status != "failed":
                return existing, True
        job = Job(
            id=uuid.uuid4().hex[:12],
            date=resolved_date,
            group=group.strip(),
            photo_urls=urls,
            post=post_key,
        )
        job.pages_total = len(urls)
        _jobs[job.id] = job
        if post_key:
            _post_jobs[post_key] = job.id
    job.save()
    _pool.submit(_run_job, job)
    return job, False


def _vk_response(job: Job, duplicate: bool) -> dict[str, Any]:
    response = {
        "job_id": job.id,
        "status": job.status,
        "photos": len(job.photo_urls) or len(job.files),
        "date": job.date,
    }
    if duplicate:
        response["duplicate"] = True
    return response


@app.post("/vk/callback")
async def vk_callback(request: Request) -> PlainTextResponse:
    """Публичный Callback API ВК: confirmation + приём wall_post_new.

    VK требует ответ "ok" за ~5 секунд, иначе шлёт повторы. Разбор идёт в фоне.
    """
    try:
        payload = await request.json()
    except ValueError:
        return PlainTextResponse("bad request", status_code=400)

    if VK_SECRET and payload.get("secret") != VK_SECRET:
        log.warning("VK callback: неверный secret")
        return PlainTextResponse("forbidden", status_code=403)

    event_type = payload.get("type")
    if event_type == "confirmation":
        if not VK_CONFIRMATION_CODE:
            log.error("VK confirmation запрошен, но VK_CONFIRMATION_CODE не задан")
            return PlainTextResponse("not configured", status_code=500)
        return PlainTextResponse(VK_CONFIRMATION_CODE)

    if event_type == "wall_post_new":
        post = payload.get("object") if isinstance(payload.get("object"), dict) else {}
        try:
            created = _job_from_post(post, date=str(payload.get("date") or ""), group=str(payload.get("group") or ""))
            if created is None:
                log.info("VK post пропущен: нет хештега %s", REQUIRED_HASHTAG)
            else:
                job, duplicate = created
                log.info("VK post принят: job=%s duplicate=%s post=%s", job.id, duplicate, job.post)
        except Exception:  # noqa: BLE001 - VK должен получить ok, иначе будет ретраить
            log.exception("Ошибка при приёме VK wall_post_new")
        return PlainTextResponse("ok")

    log.info("VK event: type=%s group_id=%s event_id=%s", event_type, payload.get("group_id"), payload.get("event_id"))
    return PlainTextResponse("ok")


@app.post("/vk/event", status_code=202, dependencies=[Depends(_require_key)])
async def vk_event(request: Request) -> dict[str, Any]:
    """Принимает событие Callback API ВК (wall_post_new) или сам пост.

    Можно использовать для внутренней пересылки события:
    `requests.post(PARSE_URL + "/vk/event", json=event, headers={"X-API-Key": ...})`.
    """
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="тело должно быть JSON") from exc
    post = payload.get("object") if isinstance(payload.get("object"), dict) else payload
    created = _job_from_post(post, date=str(payload.get("date") or ""), group=str(payload.get("group") or ""))
    if created is None:
        return {"skipped": True, "reason": f"нет хештега {REQUIRED_HASHTAG}"}
    return _vk_response(*created)


@app.post("/vk/post", status_code=202, dependencies=[Depends(_require_key)])
async def vk_post(request: Request) -> dict[str, Any]:
    """Пост по owner_id/post_id (нужен VK_ACCESS_TOKEN в окружении)."""
    if not VK_TOKEN:
        raise HTTPException(status_code=503, detail="не задан VK_ACCESS_TOKEN")
    payload = await request.json()
    try:
        owner_id = int(payload["owner_id"])
        post_id = int(payload["post_id"])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="нужны owner_id и post_id (числа)") from exc
    try:
        post = vk_mod.fetch_post(owner_id, post_id, VK_TOKEN)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    created = _job_from_post(post, date=str(payload.get("date") or ""), group=str(payload.get("group") or ""))
    if created is None:
        return {"skipped": True, "reason": f"нет хештега {REQUIRED_HASHTAG}"}
    return _vk_response(*created)


@app.post("/jobs", status_code=202, dependencies=[Depends(_require_key)])
async def create_job(
    files: list[UploadFile] = File(...),
    date: str = Form(default=""),
    group: str = Form(default=""),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="нет файлов")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"слишком много файлов (максимум {MAX_FILES})")

    job_id = uuid.uuid4().hex[:12]
    job = Job(id=job_id, date=ps.normalize_date(date), group=group.strip())
    input_dir = job.dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    for index, upload in enumerate(files, start=1):
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in ALLOWED_EXT:
            shutil.rmtree(job.dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"неподдерживаемый формат: {upload.filename}")
        name = f"{index:02d}{suffix}"
        target = input_dir / name
        size = 0
        with target.open("wb") as handle:
            while chunk := await upload.read(1 << 20):
                size += len(chunk)
                if size > MAX_FILE_MB * 1024 * 1024:
                    shutil.rmtree(job.dir, ignore_errors=True)
                    raise HTTPException(status_code=413, detail=f"{upload.filename} больше {MAX_FILE_MB} МБ")
                handle.write(chunk)
        job.files.append(name)

    job.pages_total = len(job.files)
    with _lock:
        _jobs[job.id] = job
    job.save()
    _pool.submit(_run_job, job)
    return {"job_id": job.id, "status": job.status, "pages": job.pages_total}


@app.get("/jobs", dependencies=[Depends(_require_key)])
def list_jobs() -> dict[str, Any]:
    items = sorted(_jobs.values(), key=lambda job: job.created_at, reverse=True)
    return {"count": len(items), "jobs": [job.public() for job in items]}


@app.get("/jobs/{job_id}", dependencies=[Depends(_require_key)])
def get_job(job_id: str) -> dict[str, Any]:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="задание не найдено")
    return job.public()


@app.get("/jobs/{job_id}/result", dependencies=[Depends(_require_key)])
def get_result(job_id: str) -> JSONResponse:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="задание не найдено")
    path = job.dir / "result.json"
    if job.status != "done" or not path.is_file():
        raise HTTPException(status_code=409, detail=f"результат не готов (статус {job.status})")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/jobs/{job_id}/flat", dependencies=[Depends(_require_key)])
def get_flat(job_id: str) -> JSONResponse:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="задание не найдено")
    path = job.dir / "flat.json"
    if job.status != "done" or not path.is_file():
        raise HTTPException(status_code=409, detail=f"результат не готов (статус {job.status})")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.delete("/jobs/{job_id}", dependencies=[Depends(_require_key)])
def delete_job(job_id: str) -> dict[str, str]:
    job = _jobs.pop(job_id, None)
    if job is None:
        raise HTTPException(status_code=404, detail="задание не найдено")
    if job.status == "running":
        _jobs[job_id] = job
        raise HTTPException(status_code=409, detail="задание выполняется")
    for key, value in list(_post_jobs.items()):
        if value == job_id:
            del _post_jobs[key]
    shutil.rmtree(job.dir, ignore_errors=True)
    return {"deleted": job_id}
