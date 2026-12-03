"""Prepare a hard-map pool and train the original PPO without changing its settings."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
from game import ROOT, MAP1, N, load_map, replay
from generate_map import generate, profile
from solver import rollout, solve


def measure(board, seed, runs):
    rng = np.random.default_rng(seed)
    scores = [rollout(board, rng, 'random') for _ in range(runs)]
    return sum(scores), scores.count(N)


def prepare(args):
    if not 1 <= args.count <= args.candidates or args.runs < 1 or args.dfs_limit < 1:
        raise ValueError('Invalid count, candidates, runs or DFS limit')
    if args.start_seed < 1000:
        raise ValueError('Use start_seed >= 1000 to keep old train/test seeds separate')
    out = Path(args.directory)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'selection.csv').exists():
        raise FileExistsError(f'{out}/selection.csv already exists. Use a new directory to regenerate.')
    candidates = []
    seen = set()
    for seed in range(args.start_seed, args.start_seed + args.candidates):
        board, steps = generate(seed)
        key = board.tobytes()
        if key in seen:
            continue
        seen.add(key)
        total, clears = measure(board, seed + 1000000, args.runs)
        candidates.append(dict(seed=seed, board=board, steps=steps, total=total, clears=clears))
        if len(candidates) % 25 == 0:
            print(f'Random screening: {len(candidates)}/{args.candidates}', flush=True)
    if len(candidates) < args.count:
        raise RuntimeError('Not enough unique candidates')
    candidates.sort(key=lambda x: (x['clears'], x['total'], x['seed']))
    shortlist = candidates[:min(len(candidates), (3*args.count+1)//2)]
    for i, item in enumerate(shortlist, 1):
        board, seed = item['board'], item['seed']
        total, clears = measure(board, seed + 2000000, args.runs)
        item['total'] += total
        item['clears'] += clears
        result = solve(board, limit=args.dfs_limit)
        item['dfs_status'] = result['status']
        item['dfs_visited'] = result['visited']
        item['profile'] = profile(board, item['steps'])
        if i % 10 == 0:
            print(f'DFS and repeat screening: {i}/{len(shortlist)}', flush=True)
    shortlist.sort(key=lambda x: (x['clears'], x['dfs_status'] != 'LIMIT', x['total'], -x['dfs_visited'], -x['profile']['dependency_depth'], x['seed']))
    chosen = shortlist[:args.count]
    rows = []
    for rank, item in enumerate(chosen, 1):
        name = f"hard_{item['seed']}.json"
        board, steps = item['board'], item['steps']
        assert replay(board, steps) == N
        (out / name).write_text(json.dumps(dict(seed=item['seed'], board=board.tolist(), solution=steps, profile=item['profile']), indent=2), encoding='utf-8')
        rows.append(dict(rank=rank, file=name, seed=item['seed'], random_runs=2*args.runs, random_clears=item['clears'], random_mean=item['total']/(2*args.runs), dfs_status=item['dfs_status'], dfs_visited=item['dfs_visited'], dependency_depth=item['profile']['dependency_depth']))
    with (out / 'selection.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f'Selected {len(rows)} maps; verified all can clear 170.')
    print(f"Zero random clears: {sum(r['random_clears']==0 for r in rows)}/{len(rows)}")
    print(f"DFS reached limit: {sum(r['dfs_status']=='LIMIT' for r in rows)}/{len(rows)}")
    print(f"Selected random mean: {np.mean([r['random_mean'] for r in rows]):.2f}")
    ref,_=load_map(MAP1)
    total,clears=measure(ref, 3000000, 2*args.runs)
    print(f'Map1 reference: random mean={total/(2*args.runs):.2f}, clears={clears}/{2*args.runs}')
    print(f"Selection report: {out / 'selection.csv'}")


def train_hard(directory, argv):
    import train
    from env import AppleEnv
    directory = Path(directory)
    with (directory / 'selection.csv').open(encoding='utf-8', newline='') as f:
        paths = [directory / row['file'] for row in csv.DictReader(f)]
    if len(paths) != 100 or len(set(paths)) != 100:
        raise ValueError('Expected 100 distinct selected training maps')
    class HardMapEnv(AppleEnv):
        def __init__(self, map_path=None):
            self.maps = [load_map(p)[0] for p in paths]
            super().__init__(paths[0])
            print(f'Loaded {len(self.maps)} selected training maps.', flush=True)
        def reset(self, *, seed=None, options=None):
            # Initialize RNG before sampling; parent preserves it on seed=None.
            import gymnasium as gym
            gym.Env.reset(self, seed=seed)
            self.initial = self.maps[int(self.np_random.integers(len(self.maps)))].copy()
            return super().reset(options=options)
    train.AppleEnv = HardMapEnv
    sys.argv = [sys.argv[0]] + argv
    train.main()


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='mode', required=True)
    a = sub.add_parser('prepare')
    a.add_argument('--candidates', type=int, default=300)
    a.add_argument('--count', type=int, default=100)
    a.add_argument('--runs', type=int, default=30)
    a.add_argument('--dfs-limit', type=int, default=1000)
    a.add_argument('--start-seed', type=int, default=1000)
    a.add_argument('--directory', type=Path, default=ROOT/'maps'/'hard')
    b = sub.add_parser('train', add_help=False)
    b.add_argument('--directory', type=Path, default=ROOT/'maps'/'hard')
    args, extra = p.parse_known_args()
    if args.mode == 'prepare':
        if extra: p.error('Unknown arguments: ' + ' '.join(extra))
        prepare(args)
    else:
        train_hard(args.directory, extra)

if __name__ == '__main__':
    main()
