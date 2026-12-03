"""Fixed-map Gymnasium environment. Mask invalid/duplicate rectangle actions."""
import gymnasium as gym
from gymnasium import spaces
from game import *

class AppleEnv(gym.Env):
    metadata={'render_modes':['ansi']}
    def __init__(self,map_path=MAP1,render_mode=None):
        super().__init__()
        self.initial,_=load_map(map_path)
        self.render_mode=render_mode
        self.action_space=spaces.Discrete(ACTION_COUNT)
        # One-hot cell values (0 = empty), not the solution or seed.
        self.observation_space=spaces.Box(0.,1.,shape=(10,ROWS,COLS),dtype=np.float32)
        self.eye=np.eye(10,dtype=np.float32)
        self.board=self.initial.copy(); self.score=0; self.steps=0; self._mask=canonical_mask(self.board)
    def _obs(self): return self.eye[self.board].transpose(2,0,1).copy()
    def _info(self): return {'score':self.score,'cleared':self.score==N,'valid_actions':int(self._mask.sum())}
    def action_masks(self): return self._mask.copy()
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.board=self.initial.copy(); self.score=0; self.steps=0; self._mask=canonical_mask(self.board)
        return self._obs(),self._info()
    def step(self,action):
        action=int(action); self.steps+=1
        if not self.action_space.contains(action) or not self._mask[action]:
            # MaskablePPO never chooses this. A cap prevents infinite invalid moves in other agents.
            return self._obs(),-1.,False,self.steps>=N,self._info()
        self.board,reward=apply(self.board,action); self.score+=reward
        self._mask=canonical_mask(self.board)
        return self._obs(),float(reward),not self._mask.any(),False,self._info()
    def render(self):
        return '\n'.join(' '.join(str(x) if x else '.' for x in row) for row in self.board)
