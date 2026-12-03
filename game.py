"""Rules and canonical rectangle actions. No RL/GUI dependency."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROWS, COLS = 10, 17
N = ROWS * COLS
ROOT = Path(__file__).resolve().parent
MAP1 = ROOT / 'maps' / 'map1.json'
# Inclusive top,left,bottom,right. Single-cell rectangles are included but never legal.
RECTS = np.array([(r,c,b,d) for r in range(ROWS) for c in range(COLS)
                  for b in range(r,ROWS) for d in range(c,COLS)], dtype=np.int16)
R,C,B,D = RECTS.T
ACTION_COUNT = len(RECTS)
RECT_INDEX = {tuple(map(int,x)): i for i,x in enumerate(RECTS)}


def prefix(x):
    return np.pad(np.asarray(x, dtype=np.int32).cumsum(0).cumsum(1), ((1,0),(1,0)))


def sums(p, r=R,c=C,b=B,d=D):
    return p[b+1,d+1]-p[r,d+1]-p[b+1,c]+p[r,c]


def canonical_mask(board, target=10):
    # All occupied edges: one action per distinct set of removed apples.
    p=prefix(board)
    return ((sums(p)==target) & (sums(p,R,C,R,D)>0)
            & (sums(p,B,C,B,D)>0) & (sums(p,R,C,B,C)>0)
            & (sums(p,R,D,B,D)>0))


def valid_actions(board):
    return np.flatnonzero(canonical_mask(board))


def apply(board, action):
    r,c,b,d=map(int, RECTS[action]); out=board.copy()
    patch=out[r:b+1,c:d+1]
    if patch.sum()!=10: raise ValueError('Rectangle sum must be 10')
    reward=int(np.count_nonzero(patch)); patch[:]=0
    return out,reward


def human_action(board, r,c,b,d):
    r,b=sorted((r,b)); c,d=sorted((c,d))
    patch=board[r:b+1,c:d+1]
    if patch.sum()!=10: return None
    yy,xx=np.nonzero(patch)
    return RECT_INDEX[(r+int(yy.min()),c+int(xx.min()),r+int(yy.max()),c+int(xx.max()))]


def load_map(path=MAP1):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    raw=np.asarray(data['board'])
    if raw.shape!=(ROWS,COLS) or not np.issubdtype(raw.dtype,np.integer) or np.any((raw<1)|(raw>9)):
        raise ValueError('Expected a full 10x17 integer board, values 1..9')
    return raw.astype(np.int8),data


def replay(board, solution):
    score=0
    for rect in solution:
        a=RECT_INDEX[tuple(rect)]
        if not canonical_mask(board)[a]: raise ValueError(f'Invalid witness action: {rect}')
        board,reward=apply(board,a); score+=reward
    if score!=N or board.any(): raise ValueError('Witness does not clear all 170 apples')
    return score
