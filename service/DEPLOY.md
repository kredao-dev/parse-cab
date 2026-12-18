# Развёртывание

Два пути: Docker (если на сервере он есть) и systemd (если нет). Оба дают
одно и то же — сервис на `127.0.0.1:8080`, наружу через nginx по HTTPS.

## Что нужно в любом случае

1. Склонировать репозиторий на сервер:
   ```bash
   git clone <URL_РЕПОЗИТОРИЯ> /srv/parse-cab
   cd /srv/parse-cab
   git checkout main
   ```
2. Создать `.env` из примера и заполнить значения:
   ```bash
   cp .env.example .env
   nano .env
   ```
   Минимум:
   - `POLZA_AI_API_KEY` — ключ Polza.ai;
   - `SERVICE_API_KEY` — сгенерировать: `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`;
   - `VK_CONFIRMATION_CODE`, `VK_SECRET` — из настроек Callback API ВК;
   - `SCHEDULE_BACKEND_URL=http://omsktec-api:8000` — backend расписания во внутренней docker-сети;
   - `SCHEDULE_BACKEND_TOKEN` — токен для `X-API-TOKEN` (`POST /api/schedule/ai/locations`).
3. Убедиться, что внешняя docker-сеть `schedule` существует (её создаёт compose бэкенда):
   ```bash
   docker network ls | grep schedule
   ```

## Путь 1: Docker

Требуется Docker + плагин compose (`docker compose version`).

```bash
docker compose -f service/docker-compose.yml build     # 2-3 минуты
docker compose -f service/docker-compose.yml up -d
docker compose -f service/docker-compose.yml logs -f --tail=50
```

Проверка:

```bash
curl -s http://127.0.0.1:8080/health
# {"status":"ok","model":"qwen/qwen3-vl-8b-instruct","auth":true,...}
```

Порт наружу не открыт (`127.0.0.1:8080`) — это намеренно, доступ только через nginx.

Обновление:

```bash
git pull
docker compose -f service/docker-compose.yml up -d --build
```

## Путь 2: systemd (без Docker)

Нужен Python 3.10+ (лучше 3.12). Пример для `/opt/parse-cab`:

```bash
sudo useradd -r -s /usr/sbin/nologin parse-cab 2>/dev/null || true
sudo mkdir -p /opt/parse-cab && sudo chown $USER /opt/parse-cab
git clone https://github.com/kredao-dev/parse-cab.git /opt/parse-cab
cd /opt/parse-cab && git checkout microservice

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-service.txt

cp .env.example .env && nano .env       # ключи, см. выше
sudo chown -R parse-cab:parse-cab /opt/parse-cab

sudo cp service/parse-cab.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now parse-cab
sudo systemctl status parse-cab --no-pager
journalctl -u parse-cab -f --no-pager
```

Юнит слушает `127.0.0.1:8080` и читает `/opt/parse-cab/.env`
(`EnvironmentFile`). Если каталог другой — поправить пути в юните.

## nginx перед сервисом

```nginx
server {
    listen 443 ssl http2;
    server_name parse.example.ru;

    ssl_certificate     /etc/letsencrypt/live/parse.example.ru/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/parse.example.ru/privkey.pem;

    client_max_body_size 50m;          # листы по 3-5 МБ, но с запасом

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 120s;       # загрузка фото, не разбор — он в фоне
    }
}
```

`SERVICE_API_KEY` при этом не нужен в nginx — клиент передаёт его сам
в заголовке `X-API-Key`.

## Проверка «всё живое»

```bash
KEY=$(grep -oP 'SERVICE_API_KEY=\K.*' .env)

curl -s http://127.0.0.1:8080/health
curl -s -H "X-API-Key: $KEY" http://127.0.0.1:8080/groups | head -c 150

# боевой разбор одного листа
curl -s -X POST http://127.0.0.1:8080/jobs -H "X-API-Key: $KEY" \
     -F "files=@photo.jpg" -F "date=2026-12-14"
# {"job_id":"...","status":"queued","pages":1}

curl -s -H "X-API-Key: $KEY" http://127.0.0.1:8080/jobs/<job_id>
curl -s -H "X-API-Key: $KEY" http://127.0.0.1:8080/jobs/<job_id>/flat
```

Разбор одного листа занимает 1–2 минуты, десяти — 3–5 минут.

## Если что-то не так

| симптом | причина |
|---|---|
| контейнер перезапускается, в логах `не задан SERVICE_API_KEY` | ключ не попал в `.env` или `env_file` указывает не туда |
| `401` на все запросы | не передан `X-API-Key` (или ключ другой) |
| задание `failed`, `URLError` | сервер не может скачать фото из ВК — проверьте доступ в интернет |
| задание `failed`, `503` от модели | провайдер модели недоступен, сработает `POLZA_AI_FALLBACK`; при повторе задание создастся заново |
| `docker compose` не находит `.env` | `env_file: ../.env` — файл должен лежать в корне репозитория |
| разбор долгий | это норма: 10 листов ≈ 3–5 минут, `WORKERS` поднимать только с запасом RAM |
