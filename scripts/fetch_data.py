"""Prepare the LMS archive or an explicitly supplied local archive."""
from pathlib import Path, PureWindowsPath
import argparse
import csv
import hashlib
import urllib.request
import zipfile
import cv2
import numpy as np

URL = 'https://download.codyssey.kr/cv19_test_images.zip'
# Primary visual tags from the indexed LMS contact sheet, not measurements.
TAGS = {i: tag for tag, ids in {
    'simple': [6, 9, 12, 13, 18, 20], 'shadow': [2, 8, 10, 14, 19],
    'complex': [1, 3, 4, 5, 7, 11], 'perspective': [15, 16, 17]
}.items() for i in ids}
LMS_HASH = '5a89619ffa06914ed232b7a6f3285954b5dc1c1e1bf6a07906a322c82d1973a6'

# Secondary qualitative tags from the LMS images, independent of review labels.
# Angle describes apparent perspective only. No camera angles are available.
VISUAL = {
    1: ('mixed', 'mixed', 'complex', 'collage'),
    2: ('shadow', 'oblique', 'simple', 'glare and crop'),
    3: ('shadow', 'near_front', 'complex', 'creased paper'),
    4: ('uneven', 'oblique', 'complex', 'desk items and crop'),
    5: ('uneven', 'near_front', 'complex', 'patterned cloth'),
    6: ('even', 'near_front', 'simple', 'visible border'),
    7: ('even', 'near_front', 'complex', 'wood grain and objects'),
    8: ('shadow', 'oblique', 'simple', 'bright strip'),
    9: ('even', 'oblique', 'simple', 'pale receipt'),
    10: ('shadow', 'oblique', 'simple', 'shadow crosses page'),
    11: ('even', 'near_front', 'complex', 'hand and pen'),
    12: ('even', 'near_front', 'simple', 'visible border'),
    13: ('even', 'near_front', 'simple', 'visible border'),
    14: ('shadow', 'oblique', 'complex', 'crop'),
    15: ('uneven', 'oblique', 'simple', 'blue corner'),
    16: ('uneven', 'oblique', 'complex', 'reflections on patterned cloth'),
    17: ('shadow', 'oblique', 'simple', 'crop'),
    18: ('even', 'near_front', 'not_visible', 'no outer background'),
    19: ('shadow', 'near_front', 'simple', 'clip'),
    20: ('even', 'near_front', 'simple', 'visible border'),
}


def extract(archive, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    standard = hashlib.sha256(Path(archive).read_bytes()).hexdigest() == LMS_HASH
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            name = PureWindowsPath(info.filename)
            if name.anchor or '..' in name.parts or ':' in info.filename:
                raise ValueError('unsafe path')
            if info.is_dir() or name.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp'}:
                continue
            if info.file_size > 50_000_000 or len(rows) >= 500:
                raise ValueError('archive too large')
            buf = z.read(info)
            img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError('invalid image')
            n = len(rows) + 1
            path = root / f'doc{n:02}{name.suffix.lower()}'
            if path.exists() and path.read_bytes() != buf:
                raise FileExistsError(path)
            if not path.exists():
                path.write_bytes(buf)
            tag = TAGS.get(n, 'unknown') if standard else 'unknown'
            visual = VISUAL[n] if standard else ('unknown', 'unknown', 'unknown', 'unclassified')
            rows.append([f'doc{n:02}', path.as_posix(), 'LMS' if standard else 'local',
                         tag, *visual])
    if not rows:
        raise ValueError('no images')
    return rows

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--zip', type=Path)
    args = p.parse_args()
    directory = Path('data')
    directory.mkdir(exist_ok=True)
    archive = args.zip or directory / 'lms.zip'
    if not args.zip and not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    rows = extract(archive, directory / 'raw')
    with (directory / 'manifest.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow('image_id path source primary_condition lighting angle background notes'.split())
        w.writerows(rows)
    print(len(rows), hashlib.sha256(archive.read_bytes()).hexdigest())
    thumbs = []
    for row in rows:
        a = cv2.imread(row[1])
        h, w = a.shape[:2]
        scale = 222 / max(h, w)
        tile = np.full((250, 230, 3), 235, np.uint8)
        small = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        tile[:small.shape[0], :small.shape[1]] = small
        cv2.putText(tile, row[0], (5, 244), 0, .6, (0, 0, 0), 1)
        thumbs.append(tile)
    while len(thumbs) % 5:
        thumbs.append(np.zeros_like(tile))
    Path('local').mkdir(exist_ok=True)
    cv2.imwrite('local/contact.jpg', np.vstack([np.hstack(thumbs[i:i+5]) for i in range(0, len(thumbs), 5)]))
