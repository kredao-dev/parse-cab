import json, sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
import schedule_grid as sg, schedule_reader as sr, schedule_api as ap, parse_schedule as ps, rooms

PROJ = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'cells'; OUT.mkdir(parents=True, exist_ok=True)
raw = json.load(open(PROJ/'result_raw.json'))
cands = open(PROJ/'.cache/clients_'+ps.short_hash('https://app.omsktec.ru/api/schedule/clients')+'.json', encoding='utf-8') if False else None
candidates = ps.fetch_candidate_groups(ps.DEFAULT_CLIENTS_URL, PROJ/'.cache')

cells = []
for page in raw['pages']:
    path = PROJ/page['file']; name = Path(page['file']).name
    image = cv2.imread(str(path)); grid = sg.detect_grid(image)
    labels = page['labels']; date = page['date']
    for gi, group in enumerate(grid.groups):
        label = labels[gi] if gi < len(labels) else ''
        gname, _ = ps.resolve_group_name(label, candidates)
        api = ap.fetch_schedule(gname, date, cache_dir=PROJ/'.cache')
        api_items = {l.number: [ (i.title, i.location) for i in l.items] for l in (api.lessons if api.ok else [])}
        for row in grid.rows:
            if not group.aud: continue
            if not ps._has_content(grid, group, row): continue
            crop = grid.crop(group.aud.x0-10, row.y0+2, group.aud.x1+8, row.y1-2)
            if crop.size == 0: continue
            cells.append({
                'key': f"{name.replace('.jpg','')}-{gname}-{row.number}",
                'file': name, 'group': gname, 'lesson': row.number,
                'api': [loc for _, loc in api_items.get(row.number, [])],
                'crop': crop,
            })
print("всего ячеек:", len(cells))
# отбираем: сначала те, где у группы есть API-кабинет (контроль/конфликт), потом остальные
conflict, control, other = [], [], []
for c in cells:
    rooms_api = [r for r in c['api'] if r]
    if rooms_api:
        control.append(c)  # разберём по значению позже
    else:
        other.append(c)
# берём разнообразие: сильные штрихи (ink ratio) 
def ink(c):
    g = cv2.cvtColor(c['crop'], cv2.COLOR_BGR2GRAY)
    return float((g < 120).mean())
for c in cells: c['ink'] = ink(c)
cells.sort(key=lambda c: -c['ink'])
chosen = cells[:40]
json.dump([{k: c[k] for k in ('key','file','group','lesson','api','ink')} for c in chosen],
          open(Path(__file__).resolve().parent / 'manifest_raw.json', 'w'), ensure_ascii=False, indent=1)
for i, c in enumerate(chosen):
    cv2.imwrite(str(OUT/f"{i:02d}.png"), c['crop'])
print("отобрано:", len(chosen))
