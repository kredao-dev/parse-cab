# parse-cab — HTTP-сервис разбора расписания

Обёртка над библиотекой разбора: принимает фотографии листов расписания,
возвращает JSON с кабинетами. Разбор идёт в фоне, результат переживает
перезапуск сервиса.

## Почему так, а не «просто скрипт»

Разбор десяти листов занимает 2–4 минуты и стоит несколько рублей. Поэтому:

- `POST /jobs` только кладёт фото в очередь и сразу отвечает `202` с `job_id`;
- клиент опрашивает `GET /jobs/{id}`, пока `status` не станет `done`/`failed`;
- результат — `GET /jobs/{id}/result` (формат электронного расписания)
  или `GET /jobs/{id}/flat` (плоский список для загрузки в базу);
- задания и кропы лежат в `DATA_DIR/jobs/<id>/`, поэтому при перезапуске ничего не теряется.

Пошаговое развёртывание на сервере (Docker и без него, nginx, обновление) — в [DEPLOY.md](DEPLOY.md).

## Запуск

### Docker (проще всего)

```bash
cp .env.example .env          # впишите POLZA_AI_API_KEY и SERVICE_API_KEY (обязательно)
docker compose -f service/docker-compose.yml up -d --build
curl -s localhost:8080/health
```

### Напрямую (сервер колледжа, systemd)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-service.txt
DATA_DIR=/opt/parse-cab/data uvicorn service.app:app --host 127.0.0.1 --port 8080
```

Готовый юнит — `service/parse-cab.service` (кладётся в `/etc/systemd/system/`,
прокидывается через nginx по HTTPS).

## Переменные окружения

| переменная | назначение |
|---|---|
| `POLZA_AI_API_KEY` | ключ Polza.ai (обязательно) |
| `POLZA_AI_MODEL` | модель, по умолчанию `qwen/qwen3-vl-8b-instruct` |
| `POLZA_AI_FALLBACK` | резервные модели через запятую |
| `SCHEDULE_API_URL` | электронное расписание; на сервере колледжа можно `http://127.0.0.1:.../api/schedule` |
| `SERVICE_API_KEY` | **обязателен**: все запросы (кроме `/health`) требуют заголовок `X-API-Key`; без него сервис не стартует |
| `ALLOW_NO_AUTH` | `1` — разрешить запуск без ключа (только для локальной отладки) |
| `VK_REQUIRED_HASHTAG` | хештег поста; пусто — брать все посты |
| `REVIEW_THRESHOLD` | порог уверенности для `needs_review` (по умолчанию 70) |
| `ENV_FILE` | путь к `.env`, если он лежит не в корне проекта |
| `VK_ACCESS_TOKEN` | сервисный ключ группы, нужен только для `/vk/post` |
| `DATA_DIR` | где хранить задания (по умолчанию `./data`) |
| `WORKERS` | сколько заданий разбирать одновременно (по умолчанию 1) |
| `MAX_FILES`, `MAX_FILE_MB` | лимиты на загрузку |

## Откуда берутся фото: ВКонтакте

Фото расписания приходят постами в группе ВК. Есть два входа:

- `POST /vk/event` — принять **тело события Callback API** целиком
  (`wall_post_new`). Ссылки на фото уже внутри, токен не нужен.
  Ваш `main.py` просто пересылает событие:

  ```python
  import logging

  import httpx

  PARSE_URL = "http://127.0.0.1:8080"
  PARSE_KEY = os.environ["SERVICE_API_KEY"]   # тот же ключ, что в .env сервиса
  log = logging.getLogger("vk-callback")

  @app.post("/vk/callback")
  async def vk_callback(request: Request):
      data = await request.json()
      if SECRET and data.get("secret") != SECRET:
          return PlainTextResponse("forbidden", status_code=403)
      if data.get("type") == "confirmation":
          return PlainTextResponse(CONFIRMATION_CODE)
      if data.get("type") == "wall_post_new":
          try:
              # ВК ждёт ответ ~5 секунд — таймаут короче, ошибки не пробрасываем
              async with httpx.AsyncClient(timeout=3) as client:
                  await client.post(f"{PARSE_URL}/vk/event", json=data,
                                    headers={"X-API-Key": PARSE_KEY})
          except Exception:
              log.exception("не удалось передать событие в parse-cab")
      return PlainTextResponse("ok")   # ВК всегда получает ok, иначе шлёт повторы
  ```
  (нужен `pip install httpx`). Повторная отправка того же поста безопасна: сервис
  вернёт прежнее задание с `"duplicate": true` и не запустит платный разбор второй раз.

- `POST /vk/post` — если есть только номер поста: `{"owner_id": -123, "post_id": 456}`.
  Тут нужен `VK_ACCESS_TOKEN` (сервисный ключ группы) — сервис сам сходит в
  `wall.getById` и заберёт ссылки.

Пост берётся в разбор, только если в тексте есть хештег
`#Расписаниезанятий@couples_schedul` (регистр не важен). Остальные посты с
фото сервис молча пропускает и отвечает `{"skipped": true, ...}`. Хештег
меняется переменной `VK_REQUIRED_HASHTAG`; пустое значение — брать все посты.

Дата берётся из текста поста («Расписание на 14.12.2026»); если её нет —
из шапки листа. Группы определяются по самим листам, текст поста не нужен.

## Эндпоинты

| метод | путь | что делает |
|---|---|---|
| GET | `/health` | статус, модель, адрес API расписания |
| POST | `/vk/event` | тело события ВК (`wall_post_new`) → задание |
| POST | `/vk/post` | `{owner_id, post_id}` → задание (`VK_ACCESS_TOKEN`) |
| GET | `/groups` | список групп из электронного расписания |
| POST | `/jobs` | загрузить фото (multipart `files`, `date`, `group`) |
| GET | `/jobs` | список заданий |
| GET | `/jobs/{id}` | статус, прогресс, стоимость |
| GET | `/jobs/{id}/result` | результат в формате электронного расписания |
| GET | `/jobs/{id}/flat` | плоский список «группа/дата/пара/кабинет» |
| DELETE | `/jobs/{id}` | удалить задание |
| GET | `/docs` | Swagger UI (автоматически) |

### Пример

```bash
# 1. загрузить листы
curl -s -X POST localhost:8080/jobs \
     -F "files=@21B.jpg" -F "files=@11VR.jpg" -F "date=2026-12-14"
# {"job_id":"8c8f38ba6c0d","status":"queued","pages":2}

# 2. дождаться
curl -s localhost:8080/jobs/8c8f38ba6c0d
# {"status":"done","groups":13,"items":63,"rooms":54,"cost_rub":1.2,...}

# 3. забрать результат
curl -s localhost:8080/jobs/8c8f38ba6c0d/flat
# [{"client_name":"Б-21","date":"2026-12-14","lesson":1,"subject":"экономика","location":"56",...}]
```

С ключом: `curl -H "X-API-Key: $SERVICE_API_KEY" ...`

## Формат результата

`result.json` — как у CLI (`client_name`, `schedule.date`, `schedule.lessons[].items[]`).
`flat.json` — **одна строка на кабинет одной подгруппы** (у пары с двумя подгруппами две строки):

```json
{
  "client_name": "Б-21",
  "client_confidence": 96,
  "date": "2026-12-14",
  "lesson": 1,
  "item_index": 0,
  "subgroup": "",
  "subject": "экономика организации",
  "kind": "лекция",
  "teacher": "Ковалева Е. А.",
  "location": "56",
  "confidence": 88,
  "source": "sheet",
  "note": "",
  "needs_review": false,
  "review_reason": ""
}
```

Ключ строки для базы: `(client_name, date, lesson, item_index)`.
`needs_review: true` — кабинет не прочитан, уверенность ниже `REVIEW_THRESHOLD`
(70) или код группы распознан неуверенно; причина в `review_reason`.

`source`: `sheet` — кабинет с фото, `api` — из электронного расписания,
`both` — источники совпали. `confidence` 85–95 — надёжно, 50–75 — проверить
глазами, 0 — пусто. `note` у элементов в `raw.json` объясняет расхождения.
