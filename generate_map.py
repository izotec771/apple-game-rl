"""Construct solvable maps by planning removals on an occupancy grid first.
Only afterwards assign positive integer values summing to ten per removal group.
This is equivalent to reverse insertion but avoids stranded single empty cells.
"""
import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from game import *


def generate(seed):
    rng=np.random.default_rng(seed)
    occ=np.ones((ROWS,COLS),dtype=np.int8)
    board=np.zeros_like(occ); steps=[]; remain=N
    # Mostly pairs, but force meaningful 2D groups and sparse rectangles.
    while remain:
        p=prefix(occ); counts=sums(p)
        tight=((sums(p,R,C,R,D)>0)&(sums(p,B,C,B,D)>0)&
               (sums(p,R,C,B,C)>0)&(sums(p,R,D,B,D)>0))
        idx=np.flatnonzero(tight&(counts>=2)&(counts<=5)&(remain-counts!=1))
        if not len(idx): raise RuntimeError('No group available')
        h=B[idx]-R[idx]+1; w=D[idx]-C[idx]+1; k=counts[idx]; area=h*w
        # Alternate preferences so both simple and dependent structures occur.
        mode=rng.choice(5,p=[.24,.20,.22,.22,.12])
        if mode==0: preferred=(h==1)&(w==2)&(k==2)
        elif mode==1: preferred=(w==1)&(h==2)&(k==2)
        elif mode==2: preferred=(h>1)&(w>1)&(k>=3)&(h==w)
        elif mode==3: preferred=(area>k)&(area>=4)
        else: preferred=(h>1)&(w>1)&(h!=w)&(k>=3)
        # Avoid every early move using the largest groups.
        weights=np.where(k==2,3.,np.where(k==3,1.3,.65))
        weights*=np.where(preferred,22.,1.)
        if mode==3: weights*=np.where(area>k,3.,1.)
        a=int(rng.choice(idx,p=weights/weights.sum()))
        r,c,b,d=map(int,RECTS[a]); patch=occ[r:b+1,c:d+1]
        yy,xx=np.nonzero(patch); k=len(yy)
        cuts=np.sort(rng.choice(np.arange(1,10),size=k-1,replace=False))
        vals=np.diff(np.r_[0,cuts,10]); rng.shuffle(vals)
        board[r+yy,c+xx]=vals
        patch[:]=0; remain-=k; steps.append([r,c,b,d])
    replay(board,steps)
    return board,steps


def profile(board,steps):
    s=board.copy(); previous=[]; stats=Counter(); depths=[]
    for rect in steps:
        r,c,b,d=rect; h=b-r+1; w=d-c+1
        patch=s[r:b+1,c:d+1]; k=int(np.count_nonzero(patch))
        stats['actions']+=1; stats[f'group_{k}']+=1
        if h==1: stats['horizontal']+=1
        elif w==1: stats['vertical']+=1
        elif h==w: stats['square']+=1
        else: stats['rectangle_2d']+=1
        if h*w>k: stats['spans_empty']+=1
        if board[r:b+1,c:d+1].sum()>10: stats['hidden_initially']+=1
        # Dependencies are earlier witness actions that removed cells inside this rectangle.
        dep=[depth for cells,depth in previous if any(r<=y<=b and c<=x<=d for y,x in cells)]
        depth=1+max(dep,default=0); depths.append(depth)
        yy,xx=np.nonzero(patch); previous.append((list(zip(yy+r,xx+c)),depth))
        s,_=apply(s,RECT_INDEX[tuple(rect)])
    stats['dependency_depth']=max(depths); stats['initial_valid_actions']=len(valid_actions(board))
    return dict(stats)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',type=Path,default=MAP1); args=p.parse_args()
    board,steps=generate(args.seed); info=profile(board,steps)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'seed':args.seed,'board':board.tolist(),'solution':steps,'profile':info},indent=2),encoding='utf-8')
    print(info); print('Verified:',replay(board,steps))
if __name__=='__main__': main()
