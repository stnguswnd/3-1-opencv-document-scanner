"""Validate human reviews without turning detector outputs into labels."""
import argparse
import csv
from pathlib import Path


def load(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def merge(rows, reviews):
    lookup = {r['image_id']: r for r in reviews}
    if (len(lookup) != len(reviews) or len(rows) != len(reviews)
            or set(lookup) != {r['image_id'] for r in rows}):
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


def condition_table(records, manifest):
    by_id = {r['image_id']: r for r in manifest}
    if len(by_id) != len(manifest) or set(by_id) != {r['image_id'] for r in records}:
        raise ValueError('manifest IDs mismatch')
    for record in records:
        if by_id[record['image_id']]['primary_condition'] != record['condition']:
            raise ValueError('primary condition changed')
    lines = ['', '## 조명·각도·배경별 결과', '',
             '각 축은 같은 사진을 다시 분류한다. 축 사이의 수를 합산하지 않는다. 각도는 원근에 따른 시각 분류이며 도 단위 측정값은 없다.',
             '', '| 축 | 조건 | 전체 | 검출 | 성공 | 실패 | 부분 | 미검토 | 엄격 성공률 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, axis in (('lighting', '조명'), ('angle', '각도'), ('background', '배경')):
        for label in sorted({m[key] for m in manifest}):
            group = [r for r in records if by_id[r['image_id']][key] == label]
            lines.append('| ' + ' | '.join(map(str, [axis, label, *summarize(group)])) + ' |')
    return lines


def difficulty_table(records, manifest):
    """Count photos by scene tags, never by whether the detector worked."""
    from src.eda import difficulty
    by_id = {r['image_id']: r for r in manifest}
    groups = {'easy': [], 'hard': [], 'unknown': []}
    for r in records:
        groups[difficulty(by_id[r['image_id']])].append(r)
    lines = ['# 촬영 난이도와 검토 결과', '',
             '고른 조명·정면에 가까운 구도·단순 배경 세 조건을 모두 만족하면 쉬움으로 분류한다. '
             '입력 정보가 부족하면 미분류로 남기며 부분 성공은 엄격 실패에 포함한다.', '',
             '| 난이도 | 목표 | 실제 | 검출 | 성공 | 엄격 실패 | 부분 | 미검토 | 엄격 성공률 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key, label, target in [('easy', '쉬움', 5), ('hard', '어려움', 15), ('unknown', '미분류', 0)]:
        lines.append('| ' + ' | '.join(map(str, [label, target, *summarize(groups[key])])) + ' |')
    lines += ['', '## 대상 사진', '']
    for key, label in [('easy', '쉬움'), ('hard', '어려움'), ('unknown', '미분류')]:
        ids = ', '.join(r['image_id'] for r in groups[key])
        lines.append(f'- {label} {len(groups[key])}장' + (f' — {ids}' if ids else ''))
    if (len(groups['easy']), len(groups['hard']), len(groups['unknown'])) != (5, 15, 0):
        lines.extend(['', '목표 구성(5장·15장)과 다르다. 기존 분류와 판정을 유지한다.'])
    return lines


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--reviews', default='local/reviews.csv')
    p.add_argument('--manifest', default='data/manifest.csv')
    p.add_argument('--conditions-only', action='store_true',
                   help='Show difficulty and condition counts without writing evaluation files.')
    args = p.parse_args()
    records = merge(load('reports/results.csv'), load(args.reviews))
    manifest = load(args.manifest)
    conditions = condition_table(records, manifest)
    if args.conditions_only:
        print('\n'.join(difficulty_table(records, manifest) + conditions))
        raise SystemExit(0)
    with open('reports/results.csv', 'w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = ['# 고정 조건 평가', '', '네 점 검출은 자동 지표다. 엄격 판정은 실제 모서리와 복원을 사람이 확인한 뒤 집계한다. 부분 성공은 실패에 포함한다.',
             '', '| 조건 | 전체 | 검출 | 성공 | 실패 | 부분 | 미검토 | 엄격 성공률 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key in sorted({r['condition'] for r in records}) + ['전체']:
        group = [r for r in records if key == '전체' or r['condition'] == key]
        lines.append('| ' + ' | '.join(map(str, [key, *summarize(group)])) + ' |')
    lines.extend(conditions)
    if all(m['source'] == 'LMS' for m in manifest):
        lines.extend(['', '## LMS 표준셋의 시각적 점검과 사후 비교', '',
                      Path('reports/cases.md').read_text(encoding='utf8').strip(), ''])
    Path('reports/analysis.md').write_text('\n'.join(lines), encoding='utf8')
    print(summarize(records))
