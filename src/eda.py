from pathlib import Path
import csv
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def difficulty(row):
    tags = tuple(row.get(k, 'unknown') for k in ('lighting', 'angle', 'background'))
    if any(not tag or tag == 'unknown' for tag in tags):
        return 'unknown'
    return 'easy' if tags == ('even', 'near_front', 'simple') else 'hard'


def analyze(rows):
    Path('figures').mkdir(exist_ok=True)
    Path('reports').mkdir(exist_ok=True)
    groups, difficulty_groups = {}, {}
    with open('reports/brightness.csv', 'w', encoding='utf8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'mean', 'std', 'p05', 'p95', 'gradient_p90', *range(256)])
        for row in rows:
            raw = Path(row['path']).read_bytes()
            a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE) if raw else None
            if a is None:
                raise ValueError(row['path'])
            hist = np.bincount(a.ravel(), minlength=256) / a.size
            grad = cv2.magnitude(*(cv2.Sobel(a, cv2.CV_32F, x, 1-x) for x in (0, 1)))
            w.writerow([row['image_id'], a.mean(), a.std(), *np.percentile(a, [5, 95]),
                        np.percentile(grad, 90), *hist])
            groups.setdefault(row['primary_condition'], []).append(hist)
            difficulty_groups.setdefault(difficulty(row), []).append(hist)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, sharey=True)
    for ax, title, grouped in zip(axes, ('Scene difficulty', 'Primary condition'),
                                  (difficulty_groups, groups)):
        for label, hists in sorted(grouped.items()):
            ax.plot(np.mean(hists, axis=0), label=f'{label} (n={len(hists)})')
        ax.set(title=title, ylabel='Mean pixel fraction')
        ax.set_yscale('symlog', linthresh=.001)
        ax.legend()
    axes[-1].set_xlabel('Grayscale intensity (0–255)')
    axes[-1].set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig('figures/brightness.png')
    plt.close(fig)


if __name__ == '__main__':
    with open('data/manifest.csv', encoding='utf8') as f:
        analyze(list(csv.DictReader(f)))
