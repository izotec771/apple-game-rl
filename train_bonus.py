"""Exp 2-B / 3-B: continue PPO with a terminal full-clear bonus only."""
import argparse
import csv
import sys

import gymnasium as gym
import train
from env import AppleEnv
from game import ROOT, N, load_map


def map_paths(pool):
    if pool == 'normal':
        paths = sorted((ROOT / 'maps' / 'train').glob('*.json'))
    else:
        directory = ROOT / 'maps' / 'hard'
        with (directory / 'selection.csv').open(encoding='utf-8', newline='') as f:
            paths = [directory / row['file'] for row in csv.DictReader(f)]
    if len(paths) != 100 or len(set(paths)) != 100:
        raise ValueError(f'Expected 100 distinct maps for {pool}; found {len(paths)}.')
    return paths


class BonusMapEnv(AppleEnv):
    def __init__(self, paths, bonus=30.0):
        self.maps = [load_map(p)[0] for p in paths]
        self.bonus = float(bonus)
        super().__init__(paths[0])
        print(f'Loaded {len(self.maps)} training maps; clear bonus={self.bonus:g}', flush=True)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        idx = self.np_random.integers(len(self.maps))
        self.initial = self.maps[idx].copy()
        return super().reset(options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if terminated and not truncated and info['cleared'] and info['score'] == N:
            reward += self.bonus
        # Keep score/cleared/action masking and episode termination unchanged.
        return obs, reward, terminated, truncated, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', choices=['normal', 'hard'], required=True)
    parser.add_argument('--bonus', type=float, default=30.0)
    args, remaining = parser.parse_known_args()
    if not 0 <= args.bonus < float('inf'):
        parser.error('--bonus must be finite and nonnegative')
    paths = map_paths(args.pool)
    train.AppleEnv = lambda map_path: BonusMapEnv(paths, args.bonus)
    sys.argv = [sys.argv[0]] + remaining
    train.main()


if __name__ == '__main__':
    main()
