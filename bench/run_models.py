import json, sys, time, threading, base64, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import schedule_reader as sr, rooms
from openai import OpenAI

PROJ = Path(__file__).resolve().parents[1]
KEY = open(PROJ/'.env').read().split('POLZA_AI_API_KEY=')[1].split('\n')[0]
BASE = "https://polza.ai/api/v1"
GT = json.load(open('gt.json'))
SURE = json.load(open('gt_sure.json'))
CELLS = sorted(GT)

PROMPT = """На картинке ячейка «Ауд» из расписания колледжа — одна или несколько строк.
Кабинет пишут от руки ручкой (наклонно, иногда бледно) или печатают.
Формат «43/4» значит кабинет 43 в 4 корпусе; пиши так же.
Печатный прочерк «-» кабинетом не является.

Выпиши ВСЕ кабинеты сверху вниз.
Ответ строго JSON без пояснений: {"rooms": ["21", "59"]}
Если кабинетов нет — {"rooms": []}."""

def encode(path):
    img = cv2.imread(str(path))
    img = sr.enhance(img, 380, "soft")
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf).decode()

def key_of(value):
    r = rooms.parse_room(value)
    return r.key if r else ("", "")

def run_model(model, cells, images):
    client = OpenAI(api_key=KEY, base_url=BASE)
    stats = {"model": model, "ok": 0, "json": 0, "exact": 0, "partial": 0, "empty_gt_ok": 0, "empty_gt": 0,
             "latency": [], "errors": 0, "tokens_in": 0, "tokens_out": 0, "cost_rub": 0.0, "answers": {}}
    lock = threading.Lock()

    def one(idx):
        t0 = time.time()
        try:
            last_error = None
            for attempt in range(3):
                try:
                    r = client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": [
                            {"type": "text", "text": PROMPT},
                            {"type": "image_url", "image_url": {"url": images[idx]}},
                        ]}],
                        temperature=0, max_tokens=1500,
                    )
                    break
                except Exception as exc:
                    last_error = exc
                    time.sleep(2 * (attempt + 1))
            else:
                raise last_error
            content = r.choices[0].message.content or ""
            usage = r.usage
            dt = time.time() - t0
            payload = sr.parse_json(content)
            answer = payload.get("rooms")
            if not isinstance(answer, list):
                answer = None
            with lock:
                stats["latency"].append(dt)
                if usage:
                    stats["tokens_in"] += usage.prompt_tokens or 0
                    stats["tokens_out"] += usage.completion_tokens or 0
                    cost = getattr(usage, "cost_rub", None)
                    if cost:
                        stats["cost_rub"] = stats.get("cost_rub", 0.0) + float(cost)
                if answer is not None:
                    stats["json"] += 1
                stats["answers"][idx] = answer
        except Exception as e:
            with lock:
                stats["errors"] += 1
                stats["answers"][idx] = f"ERR {type(e).__name__}: {e}"

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(one, cells))

    for idx in cells:
        truth = GT[idx]
        answer = stats["answers"].get(idx)
        if not isinstance(answer, list):
            continue
        got = [key_of(a)[0] + ("/" + key_of(a)[1] if key_of(a)[1] else "") for a in answer]
        want = [key_of(t)[0] + ("/" + key_of(t)[1] if key_of(t)[1] else "") for t in truth]
        if not want:
            stats["empty_gt"] += 1
            if not got:
                stats["empty_gt_ok"] += 1
            continue
        stats["ok"] += 1
        if idx in SURE:
            stats["sure_total"] = stats.get("sure_total", 0) + 1
        if got == want:
            stats["exact"] += 1
            if idx in SURE:
                stats["sure_exact"] = stats.get("sure_exact", 0) + 1
        elif got and set(got) & set(want):
            stats["partial"] += 1
    return stats

def main(models):
    images = {idx: encode(Path(f"cells/{idx}.png")) for idx in CELLS}
    report = []
    for model in models:
        print("==", model, flush=True)
        stats = run_model(model, CELLS, images)
        lat = stats["latency"]
        stats["avg_latency"] = round(sum(lat)/len(lat), 2) if lat else None
        report.append(stats)
        print(f"   json={stats['json']}/{len(CELLS)} exact={stats['exact']}/{stats['ok']} "
              f"sure={stats.get('sure_exact',0)}/{stats.get('sure_total',0)} "
              f"cost={stats.get('cost_rub',0):.3f}₽ "
              f"partial={stats['partial']} empty_ok={stats['empty_gt_ok']}/{stats['empty_gt']} "
              f"errors={stats['errors']} avg={stats['avg_latency']}s", flush=True)
    merged = {}
    try:
        for item in json.load(open('report.json')):
            merged[item['model']] = item
    except (OSError, json.JSONDecodeError):
        pass
    for item in report:
        merged[item['model']] = item
    json.dump(list(merged.values()), open('report.json','w'), ensure_ascii=False, indent=1)
    return report

if __name__ == "__main__":
    models = sys.argv[1:]
    main(models)
