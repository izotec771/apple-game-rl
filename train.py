"""Train MaskablePPO on map1. Score = total removed apples."""
import argparse
from pathlib import Path
import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from sb3_contrib import MaskablePPO
from env import AppleEnv
from game import MAP1,ROOT,N

class ScoreCallback(BaseCallback):
    def __init__(self, output):
        super().__init__(); self.output=output; self.best=-1; self.episodes=0; self.clears=0
    def _on_step(self):
        for done,info in zip(self.locals['dones'],self.locals['infos']):
            if not done:continue
            score=info['score']; self.episodes+=1; self.clears+=int(info['cleared'])
            self.logger.record_mean('game/score',score)
            self.logger.record_mean('game/clear_rate',float(info['cleared']))
            if score>self.best:
                self.best=score; print(f'NEW BEST: {score}/{N} at timestep {self.num_timesteps}',flush=True)
                # Checkpoint of the policy at the successful rollout, not a replay of the action sequence.
                self.model.save(str(self.output/'best_rollout'))
            if self.episodes%25==0: print(f'episodes={self.episodes} clears={self.clears} best={self.best}',flush=True)
        return True

def main():
    p=argparse.ArgumentParser(); p.add_argument('--map',default=str(MAP1)); p.add_argument('--timesteps',type=int,default=200000); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='cpu'); p.add_argument('--threads',type=int,default=2); p.add_argument('--resume'); p.add_argument('--out',type=Path,default=ROOT/'models'); p.add_argument('--checkpoint-every',type=int,default=25000); args=p.parse_args()
    if args.timesteps<=0 or args.checkpoint_every<=0: p.error('timesteps and checkpoint-every must be positive')
    torch.set_num_threads(args.threads); args.out.mkdir(parents=True,exist_ok=True)
    env=Monitor(AppleEnv(args.map),filename=str(args.out/'monitor'),info_keywords=('score','cleared'))
    if args.resume: model=MaskablePPO.load(args.resume,env=env,device=args.device)
    else:
        model=MaskablePPO('MlpPolicy',env,learning_rate=3e-4,n_steps=1024,batch_size=128,n_epochs=5,
            gamma=1.0,gae_lambda=.95,ent_coef=.02,policy_kwargs={'net_arch':dict(pi=[256,128],vf=[256,128])},
            seed=args.seed,device=args.device,verbose=1)
    callbacks=CallbackList([ScoreCallback(args.out),CheckpointCallback(save_freq=args.checkpoint_every,save_path=str(args.out),name_prefix='ppo')])
    try: model.learn(total_timesteps=args.timesteps,callback=callbacks,reset_num_timesteps=not bool(args.resume))
    except KeyboardInterrupt: print('Interrupted; saving current policy.')
    finally:
        model.save(str(args.out/'latest')); env.close()
        print('Saved:',args.out/'latest.zip')
if __name__=='__main__':main()
