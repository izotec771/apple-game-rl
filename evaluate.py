import argparse,time
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from env import AppleEnv
from game import MAP1,ROOT,N

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default=str(ROOT/'models/latest.zip')); p.add_argument('--map',default=str(MAP1)); p.add_argument('--episodes',type=int,default=30); p.add_argument('--stochastic',action='store_true'); p.add_argument('--seed',type=int,default=123); args=p.parse_args()
    if args.episodes<1:p.error('episodes must be positive')
    torch.set_num_threads(2); torch.manual_seed(args.seed); model=MaskablePPO.load(args.model,device='cpu'); env=AppleEnv(args.map); scores=[]; start=time.perf_counter()
    for i in range(args.episodes):
        obs,_=env.reset(seed=args.seed+i); done=False
        while not done:
            action,_=model.predict(obs,action_masks=env.action_masks(),deterministic=not args.stochastic)
            obs,_,term,trunc,info=env.step(int(action)); done=term or trunc
        scores.append(info['score']); print(f'Episode {i+1}: {scores[-1]}/{N}')
    print(f'Mean={np.mean(scores):.2f}, max={max(scores)}, clears={scores.count(N)}/{len(scores)}, seconds={time.perf_counter()-start:.2f}')
    env.close()
if __name__=='__main__': main()
