from pathlib import Path
import csv
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def analyze(rows):
    Path('figures').mkdir(exist_ok=True)
    Path('reports').mkdir(exist_ok=True)
    groups = {}
    with open('reports/brightness.csv', 'w', encoding='utf8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'mean', 'std', 'p05', 'p95', 'gradient_p90', *range(256)])
        for row in rows:
            a = cv2.imread(row['path'], 0)
            if a is None:
                raise ValueError(row['path'])
            hist = np.bincount(a.ravel(), minlength=256) / a.size
            grad = cv2.magnitude(*(cv2.Sobel(a, cv2.CV_32F, x, 1-x) for x in (0, 1)))
            w.writerow([row['image_id'], a.mean(), a.std(), *np.percentile(a, [5, 95]),
                        np.percentile(grad, 90), *hist])
            groups.setdefault(row['primary_condition'], []).append(hist)
    fig, ax = plt.subplots(figsize=(9, 4))
    for label, hists in sorted(groups.items()):
        ax.plot(np.mean(hists, axis=0), label=f'{label} (n={len(hists)})')
    ax.set(title='Mean normalized grayscale histogram', xlabel='Intensity (0–255)',
           ylabel='Fraction of pixels', yscale='symlog', ylim=(0, None))
    ax.set_yscale('symlog', linthresh=.001)
    ax.legend()
    fig.tight_layout()
    fig.savefig('figures/brightness.png')
    plt.close(fig)


if __name__ == '__main__':
    with open('data/manifest.csv', encoding='utf8') as f:
        analyze(list(csv.DictReader(f)))
