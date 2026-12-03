"""Exp 4: fresh solvable map per episode + full-clear bonus.
Place next to train.py, env.py, game.py and generate_map.py.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import train
from env import AppleEnv
from game import MAP1, N, ROOT, load_map
from generate_map import generate


def fingerprint(board):
    return hashlib.sha256(board.tobytes()).digest()


class ProceduralBonusEnv(AppleEnv):
    def __init__(self, map_path=MAP1, bonus=30.0, map_seed_start=1_000_000):
        super().__init__(map_path)
        self.bonus = float(bonus)
        self.next_map_seed = int(map_seed_start)
        self.map_seed = None
        self.generated = 0
        # Exclude all existing map files (including train/test/hard maps).
        self.seen = {fingerprint(self.initial)}
        for path in sorted((ROOT / 'maps').rglob('*.json')):
            board, _ = load_map(path)
            self.seen.add(fingerprint(board))
        print(f'Procedural maps: start seed={self.next_map_seed}, '
              f'clear bonus={self.bonus:g}, excluded existing boards={len(self.seen)}', flush=True)

    def reset(self, *, seed=None, options=None):
        while True:
            map_seed = self.next_map_seed
            self.next_map_seed += 1
            # Existing generator internally validates its full-clear witness.
            board, _ = generate(map_seed)
            key = fingerprint(board)
            if key not in self.seen:
                self.seen.add(key)
                break
        self.initial = board.copy()
        self.map_seed = map_seed
        self.generated += 1
        obs, info = super().reset(seed=seed, options=options)
        if self.generated == 1 or self.generated % 100 == 0:
            print(f'Generated unique maps={self.generated}, map_seed={self.map_seed}', flush=True)
        return obs, info

    def _info(self):
        info = super()._info()
        info['map_seed'] = self.map_seed
        return info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if terminated and not truncated and info['cleared'] and info['score'] == N:
            reward += self.bonus
        return obs, reward, terminated, truncated, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bonus', type=float, default=30.0)
    parser.add_argument('--map-seed-start', type=int, default=1_000_000)
    args, remaining = parser.parse_known_args()
    if not 0 <= args.bonus < float('inf'):
        parser.error('--bonus must be finite and nonnegative')
    if args.map_seed_start < 1_000_000:
        parser.error('--map-seed-start must be >= 1000000 (separate from previous map sets)')
    # Keep PPO hyperparameters, callbacks, and model format identical to train.py.
    train.AppleEnv = lambda map_path: ProceduralBonusEnv(map_path, args.bonus, args.map_seed_start)
    sys.argv = [sys.argv[0]] + remaining
    train.main()


if __name__ == '__main__':
    main()
