import gymnasium as gym
import train
from env import AppleEnv
from game import ROOT, load_map


class MultiMapEnv(AppleEnv):
    def __init__(self, map_path=None):
        paths = sorted((ROOT / "maps" / "train").glob("*.json"))

        if not paths:
            raise RuntimeError("No training maps found.")

        self.maps = [load_map(p)[0] for p in paths]

        super().__init__(paths[0])

        print(f"Loaded {len(self.maps)} training maps.")

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)

        idx = self.np_random.integers(len(self.maps))
        self.initial = self.maps[idx].copy()

        return super().reset(options=options)


if __name__ == "__main__":
    train.AppleEnv = MultiMapEnv
    train.main()