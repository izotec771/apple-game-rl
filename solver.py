"""Baselines and bounded exact search; never uses the witness for decisions."""
import argparse,time
import numpy as np
from game import *


def rollout(board, rng, mode='random'):
    score=0
    while True:
        actions=valid_actions(board)
        if not len(actions): return score
        if mode=='greedy':
            k=sums(prefix(board!=0))[actions]; actions=actions[k==k.max()]
        board,r=apply(board,int(rng.choice(actions))); score+=r


def solve(board, limit=20000, seconds=0):
    dead=set(); visited=0; best=0; start=time.perf_counter(); cutoff=False
    def dfs(s,score):
        nonlocal visited,best,cutoff
        best=max(best,score)
        if not s.any(): return []
        key=s.tobytes()
        if key in dead:return None
        if (limit and visited>=limit) or (seconds and time.perf_counter()-start>=seconds):
            cutoff=True; return None
        visited+=1
        a=valid_actions(s)
        counts=sums(prefix(s!=0))[a]
        # Deterministic greedy-first ordering, ties in coordinate order.
        for action in a[np.argsort(-counts,kind='stable')]:
            nxt,r=apply(s,int(action)); result=dfs(nxt,score+r)
            if result is not None:return [int(action)]+result
            if cutoff:return None
        dead.add(key); return None
    result=dfs(board,0)
    return {'status':'SOLVED' if result is not None else 'LIMIT' if cutoff else 'UNSOLVABLE',
            'path':result,'visited':visited,'best_removed':best,'seconds':time.perf_counter()-start}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--map',default=MAP1); p.add_argument('--mode',choices=['random','greedy','dfs'],default='dfs'); p.add_argument('--runs',type=int,default=30); p.add_argument('--limit',type=int,default=20000); p.add_argument('--seconds',type=float,default=0); p.add_argument('--seed',type=int,default=123); args=p.parse_args()
    board,_=load_map(args.map)
    if args.mode=='dfs':
        result=solve(board,args.limit,args.seconds); print({k:v for k,v in result.items() if k!='path'})
    else:
        rng=np.random.default_rng(args.seed); start=time.perf_counter(); scores=[rollout(board,rng,args.mode) for _ in range(args.runs)]
        print(f'{args.mode}: mean={np.mean(scores):.2f}, max={max(scores)}, clears={scores.count(N)}/{len(scores)}, seconds={time.perf_counter()-start:.2f}')
if __name__=='__main__':main()
