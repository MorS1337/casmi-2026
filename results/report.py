"""Recompute paired R1 results and compare the selected Kaggle submissions."""

import csv
import json
from decimal import Decimal
from math import fsum, isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def reciprocal(rank):
    if not 0 <= rank <= 25:
        raise ValueError(f'Expected a rank in [0, 25], got {rank}')
    return 1 / rank if rank else 0.0


def compare(rows, before, after):
    n = sum(row['count'] for row in rows)
    old, new = [], []
    fixed = broken = hits = 0
    for row in rows:
        a, b, count = row[before], row[after], row['count']
        if bool(a) != bool(b):
            raise ValueError(f'{before} → {after}: reranking changed candidate coverage')
        old.append(count * reciprocal(a))
        new.append(count * reciprocal(b))
        hits += count * (b != 0)
        fixed += count * (a != 1 and b == 1)
        broken += count * (a == 1 and b != 1)
    base, mrr = fsum(old) / n, fsum(new) / n
    return {
        'n': n, 'base': base, 'mrr': mrr, 'delta': mrr - base,
        'fixed': fixed, 'broken': broken, 'hits': hits,
    }


def replay():
    with (HERE / 'r1_ranks.csv').open(encoding='utf-8', newline='') as f:
        data = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    recorded = json.loads((HERE / 'paired.json').read_text(encoding='utf-8'))
    panels = {
        'all228': data,
        'clean127': [r for r in data if r['clean']],
        'clean_no_promotion': [r for r in data if r['no_promotion']],
        'np_no_promotion': [r for r in data if r['no_promotion'] and r['np_a']],
    }
    print('R1: paired reranking, MRR@25 (development)')
    print('Panel                 Branch   N    Before     After     Delta   Fixed  Broken  Hits@25')
    for key, rows in panels.items():
        for before, after in [('l1n', 'g2_6p'), ('k1', 'k1_g2')]:
            metrics = compare(rows, before, after)
            logged = recorded[f'{after}-{before}'][key]
            for field in ('n', 'mrr', 'delta', 'fixed', 'broken'):
                if not isclose(metrics[field], logged[field], rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f'{key}/{after}/{field}: inconsistent with paired.json')
            print('{:22}{:>4} {n:4}  {base:.6f}  {mrr:.6f}  {delta:+.6f}  '
                  '{fixed:6}  {broken:6}  {hits:7}'.format(key, before.upper(), **metrics))


def leaderboard():
    with (HERE / 'submissions.csv').open(encoding='utf-8', newline='') as f:
        scores = {r['variant']: r for r in csv.DictReader(f)}
    print('\nKaggle: differences from each branch’s control (rounded scores)')
    for name, row in scores.items():
        if row['selected'] != '1':
            continue
        baseline = scores[{'L1N G2+6P': 'L1N', 'K1 NPW G2': 'K1 NPW'}[name]]
        print(f"{name} (#{row['id']}) vs #{baseline['id']}")
        for split in ('public', 'private'):
            change = Decimal(row[split]) - Decimal(baseline[split])
            print(f"  {split:7} {baseline[split]} → {row[split]} ({change:+.3f})")
    with (HERE / 'leaderboard.csv').open(encoding='utf-8', newline='') as f:
        bands = list(csv.DictReader(f))
    for cutoff in (500, 2000):
        count = sum(int(r['private_top20']) for r in bands if int(r['public_from']) > cutoff)
        print(f'Private top 20 from outside public top {cutoff}: {count}')


if __name__ == '__main__':
    replay()
    leaderboard()
