"""Evaluate a locked default and keep post-hoc trial results separate."""
import argparse
import csv
import json
import itertools
from pathlib import Path
from datetime import datetime, timezone
import cv2
import numpy as np
from main import read, save
from src.scanner import Config, scan
from src.eda import analyze


def tile(a):
    out = np.full((154, 160, 3), 228, np.uint8)
    if a is not None:
        if a.ndim == 2:
            a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        s = min(160/a.shape[1], 154/a.shape[0])
        sm = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        out[:sm.shape[0], :sm.shape[1]] = sm
    return out


def run(rows, sweep):
    analyze(rows)
    names = 'image_id condition config_id corners status review reason before after'.split()
    default, trials, gallery = [], [], []
    for r in rows:
        name = r['image_id']
        if not name.isalnum():
            raise ValueError(name)
        image = read(r['path'])
        configs = [(5, (50, 150))]
        if sweep:
            configs += [x for x in itertools.product((3, 5, 9), ((30, 90), (50, 150), (90, 200)))
                        if x != configs[0]]
        for blur, (lo, hi) in configs:
            tag = f'{blur}-{lo}-{hi}'
            res = scan(image, Config(blur, lo, hi))
            p = res['corners']
            before = f'local/results/{name}-{tag}-overlay.jpg'
            after = f'local/results/{name}-{tag}-binary.png' if p is not None else ''
            save(before, cv2.resize(res['contour_overlay'], None, fx=.45, fy=.45))
            if after:
                save(after, res['binary'])
            record = [name, r['primary_condition'], tag,
                      json.dumps(np.round(p, 1).tolist()) if p is not None else '',
                      res['status'], 'pending', '', before, after]
            trials.append(record)
            if tag == '5-50-150':
                default.append(record)
                pair = np.hstack([tile(res['contour_overlay']), tile(res['binary'])])
                gallery.append(cv2.putText(pair, name, (5, 148), 0, .5, (0, 0, 255), 2))
    while len(gallery) % 4:
        gallery.append(np.zeros_like(gallery[0]))
    save('local/defaults.jpg', np.vstack([np.hstack(gallery[i:i+4]) for i in range(0,len(gallery),4)]))
    for path, data in [('reports/results.csv', default), ('reports/sweep.csv', trials),
                       ('local/reviews.csv', default), ('local/trials.csv', trials)]:
        if path.startswith('local/') and Path(path).exists():
            continue
        with open(path, 'w', newline='', encoding='utf8') as f:
            w = csv.writer(f)
            w.writerow(names)
            w.writerows(data)
    print(datetime.now(timezone.utc).isoformat(), cv2.__version__, np.__version__,
          'fixed', len(default), 'detected', sum(r[4]=='detected' for r in default), 'trials', len(trials))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='data/manifest.csv')
    parser.add_argument('--sweep', action='store_true')
    args = parser.parse_args()
    with open(args.manifest, encoding='utf-8-sig') as f:
        run(list(csv.DictReader(f)), args.sweep)
