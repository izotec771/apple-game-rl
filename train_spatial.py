"""Exp5 (CNN+FC) / Exp6 (CNN+shared rectangle scorer)."""
import argparse
from pathlib import Path
import torch
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from sb3_contrib import MaskablePPO
from apple_policies import AppleCNN, SharedScorerPolicy
from train_procedural import ProceduralBonusEnv
from train import ScoreCallback
from game import MAP1, ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arch', choices=['cnn','shared'], required=True)
    p.add_argument('--bonus', type=float, default=30.)
    p.add_argument('--timesteps', type=int, default=200000)
    p.add_argument('--map-seed-start', type=int, default=1000000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--checkpoint-every', type=int, default=25000)
    p.add_argument('--out', type=Path)
    p.add_argument('--resume')
    args = p.parse_args()
    if min(args.timesteps, args.threads, args.checkpoint_every) < 1 or not 0 <= args.bonus < float('inf') or args.map_seed_start < 1000000:
        p.error('Invalid training arguments')
    out = args.out or ROOT / 'models' / ('exp5' if args.arch == 'cnn' else 'exp6')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    env = Monitor(ProceduralBonusEnv(MAP1, args.bonus, args.map_seed_start),
                  filename=str(out/'monitor'), info_keywords=('score','cleared'))
    try:
        if args.resume:
            model = MaskablePPO.load(args.resume, env=env, device=args.device)
            if not isinstance(model.policy.features_extractor, AppleCNN) or isinstance(model.policy, SharedScorerPolicy) != (args.arch == 'shared'):
                raise ValueError('Resume checkpoint architecture does not match --arch')
        else:
            policy = 'MlpPolicy' if args.arch == 'cnn' else SharedScorerPolicy
            kwargs = dict(features_extractor_class=AppleCNN, normalize_images=False,
                          net_arch=dict(pi=[256,128] if args.arch == 'cnn' else [], vf=[256,128]))
            model = MaskablePPO(policy, env, learning_rate=3e-4, n_steps=1024,
                                batch_size=128, n_epochs=5, gamma=1., gae_lambda=.95,
                                ent_coef=.02, policy_kwargs=kwargs, seed=args.seed,
                                device=args.device, verbose=1)
        print(model.policy, flush=True)
        print('Trainable parameters:', sum(x.numel() for x in model.policy.parameters() if x.requires_grad), flush=True)
        callbacks = CallbackList([ScoreCallback(out), CheckpointCallback(save_freq=args.checkpoint_every, save_path=str(out), name_prefix='ppo')])
        try:
            model.learn(total_timesteps=args.timesteps, callback=callbacks, reset_num_timesteps=not bool(args.resume))
        except KeyboardInterrupt:
            model.save(str(out/'interrupted'))
            print('Interrupted: saved interrupted.zip (not a completed run).')
        else:
            model.save(str(out/'latest'))
            print('Saved:', out/'latest.zip')
    finally:
        env.close()

if __name__ == '__main__':
    main()
