"""Работа с ВКонтакте: фото из поста и дата из текста.

Пост приходит либо готовым объектом из Callback API (`wall_post_new`), либо
парой `owner_id`/`post_id` — во втором случае тянем пост через wall.getById.
Токен нужен только для второго варианта: в объекте события ссылки на фото уже
есть, и скачивать их можно без токена.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

VK_API = "https://api.vk.com/method/"
VK_VERSION = "5.199"
DATE_RE = re.compile(r"(\d{1,2})[.\-/](\d{1,2})(?:[.\-/](\d{2,4}))?")
REQUIRED_HASHTAG = "#Расписаниезанятий@couples_schedul"


def has_required_hashtag(text: str, hashtag: str = REQUIRED_HASHTAG) -> bool:
    """Берём пост, только если в тексте есть наш хештег (регистр не важен)."""
    if not hashtag:
        return True
    return hashtag.casefold() in (text or "").casefold()


def best_photo_url(photo: dict) -> str:
    sizes = photo.get("sizes") or []
    best = max(sizes, key=lambda size: (size.get("width", 0), size.get("height", 0)), default=None)
    if best is None:
        return ""
    return str(best.get("url") or "")


def photos_from_post(post: dict) -> list[str]:
    """Ссылки на фото поста, по одной на вложение, в исходном порядке."""
    urls: list[str] = []
    for attachment in post.get("attachments") or []:
        if attachment.get("type") != "photo":
            continue
        url = best_photo_url(attachment.get("photo") or {})
        if url:
            urls.append(url)
    return urls


def date_from_text(text: str) -> str:
    """Достаёт дату из текста поста: «14.12.2026», «14.12.26», «14/12/2026»."""
    match = DATE_RE.search(text or "")
    if not match:
        return ""
    day, month, year = match.group(1), match.group(2), match.group(3)
    if not year:
        return ""
    if len(year) == 2:
        year = "20" + year
    return f"{int(day):02d}.{int(month):02d}.{year}"


def _api(method: str, params: dict, token: str, timeout: float = 20) -> dict:
    query = dict(params)
    query["access_token"] = token
    query["v"] = VK_VERSION
    url = f"{VK_API}{method}?{urllib.parse.urlencode(query)}"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if "error" in payload:
        error = payload["error"]
        raise RuntimeError(f"VK API: {error.get('error_msg')} (code {error.get('error_code')})")
    return payload


def fetch_post(owner_id: int, post_id: int, token: str) -> dict:
    """Пост через wall.getById (нужен сервисный токен)."""
    payload = _api("wall.getById", {"posts": f"{owner_id}_{post_id}"}, token)
    items = payload.get("response") or []
    if not items:
        raise RuntimeError("пост не найден или недоступен")
    post = items[0] if isinstance(items, list) else items
    return post if isinstance(post, dict) else {}


def download(url: str, target: Path, timeout: float = 30) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "parse-cab/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response, target.open("wb") as handle:
        while chunk := response.read(1 << 20):
            handle.write(chunk)
    return target
