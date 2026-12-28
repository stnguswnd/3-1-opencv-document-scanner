"""Validate human reviews without turning detector outputs into labels."""
import argparse
import csv
from pathlib import Path


def load(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def merge(rows, reviews):
    lookup = {r['image_id']: r for r in reviews}
    if len(lookup) != len(reviews) or set(lookup) != {r['image_id'] for r in rows}:
        raise ValueError('review IDs mismatch')
    for r in rows:
        other = lookup[r['image_id']]
        if any(r[k] != other[k] for k in r if k not in ('reason', 'review')):
            raise ValueError('review source changed')
        label = other['review']
        if label not in ('success', 'partial', 'failure', 'pending'):
            raise ValueError(label)
        if label in ('success', 'partial') and not r['after']:
            raise ValueError('no warp')
        if label != 'pending' and not other['reason'].strip():
            raise ValueError('missing review reason')
        r.update(review=label, reason=other['reason'])
    return rows


def summarize(rows):
    n = len(rows)
    success, partial, fail, pending = [sum(r['review'] == x for r in rows)
                                      for x in ('success', 'partial', 'failure', 'pending')]
    ratio = f'{success/n:.1%}' if n and not pending else 'N/A'
    return [n, sum(r['status']=='detected' for r in rows), success, partial+fail, partial, pending, ratio]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--reviews', default='local/reviews.csv')
    args = p.parse_args()
    records = merge(load('reports/results.csv'), load(args.reviews))
    with open('reports/results.csv', 'w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = ['# 고정 조건 평가', '', '네 점 검출은 자동 지표다. 엄격 판정은 실제 모서리와 복원을 사람이 확인한 뒤 집계한다. 부분 성공은 실패에 포함한다.',
             '', '| 조건 | 전체 | 검출 | 성공 | 실패 | 부분 | 미검토 | 엄격 성공률 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key in sorted({r['condition'] for r in records}) + ['전체']:
        group = [r for r in records if key == '전체' or r['condition'] == key]
        lines.append('| ' + ' | '.join(map(str, [key, *summarize(group)])) + ' |')
    lines.extend(['', '## 오류의 시각적 점검과 사후 비교', '', Path('reports/cases.md').read_text(encoding='utf8').strip(), ''])
    Path('reports/analysis.md').write_text('\n'.join(lines), encoding='utf8')
    print(summarize(records))
