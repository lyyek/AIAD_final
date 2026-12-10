#!/usr/bin/env python
# AX.50021 / MO.50102 Final Project (student skeleton): reinforcement learning
#
# The PPO skeleton below is only a starting point: any algorithm is allowed, and external RL libraries
# (stable-baselines3, ...) may be used. Imitation learning is allowed, but the final model must be
# trained with reinforcement learning as well (e.g. IL pre-training + RL fine-tuning).
# What you submit is the agent/ folder; it is evaluated with `python evaluate.py` (see agent/agent.py).
# CARLA 0.9.16 / Python 3.12 / PyTorch / gym 0.25.2 / numpy 1.26.4
#
# usage:
#   python train_rl.py [--segment mix] [--render 0]
#   python train_rl.py --pretrained agent/model.pth   # start from a trained model (e.g. imitation learning, train_il.py)
#   python evaluate.py                                # official evaluation of agent/

import os
import time
import shutil
import random
import argparse
import collections

import gym
import gym_carla  # noqa: F401  (registers carla-v0)
import numpy as np
import torch
import torch.optim as optim

from evaluate import load_agent_module

A = load_agent_module('agent')   # agent/agent.py: make_obs, ActorCritic, RunningMeanStd, save_checkpoint

# Hyperparameters
learning_rate   = 3e-4
gamma           = 0.99
lmbda           = 0.95
eps_clip        = 0.2
K_epoch         = 10
T_horizon       = 2048      # environment steps collected per PPO update
minibatch_size  = 256
vf_coef         = 0.5
ent_coef        = 0.0
max_grad_norm   = 0.5
reward_scale    = 0.1
total_updates   = 500

save_frequency  = 10        # save model every 10 updates
wandb_log       = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PPO:
    def __init__(self):
        self.data = []
        self.net = A.ActorCritic(A.OBS_DIM).to(device)   # the network lives in agent/agent.py
        if not list(self.net.parameters()):
            raise NotImplementedError('the network has no layers yet: implement ActorCritic in agent/agent.py (TODO)')
        self.optimizer = optim.Adam(self.net.parameters(), lr=learning_rate)

    def pi(self, x):
        return self.net.pi(x)

    def v(self, x):
        return self.net.v(x)

    def put_data(self, transition):
        self.data.append(transition)

    def make_batch(self):
        s, a, r, s_prime, logp, done, terminal = zip(*self.data)
        self.data = []
        s       = torch.tensor(np.array(s), dtype=torch.float, device=device)
        a       = torch.tensor(np.array(a), dtype=torch.float, device=device)
        r       = torch.tensor(np.array(r), dtype=torch.float, device=device).unsqueeze(1)
        s_prime = torch.tensor(np.array(s_prime), dtype=torch.float, device=device)
        logp    = torch.tensor(np.array(logp), dtype=torch.float, device=device).unsqueeze(1)
        # done_mask = 0 where an episode ended (do not carry advantages into the next episode)
        # term_mask = 0 where it really terminated (goal, collision, ...): no value after it. An episode cut by
        #             the time limit ('time_over') is not terminal: V(s_prime) still counts there.
        done_mask = 1.0 - torch.tensor(np.array(done), dtype=torch.float, device=device).unsqueeze(1)
        term_mask = 1.0 - torch.tensor(np.array(terminal), dtype=torch.float, device=device).unsqueeze(1)
        return s, a, r, s_prime, done_mask, term_mask, logp

    def train_net(self):
        s, a, r, s_prime, done_mask, term_mask, logp_old = self.make_batch()
        # TODO: Implement the PPO update
        #  1. compute advantages with GAE (gamma, lmbda) and the value targets
        #  2. for K_epoch epochs, iterate over minibatches and minimize
        #       clipped surrogate loss (eps_clip) + value loss (+ optional entropy bonus)
        #  3. return a dict of statistics you want to print / log
        return {}


def make_env(render, segment='full', port=2000):
    params = {
        'host': 'localhost',
        'port': port,
        'real_time': False,
        'render': render,
        'segment': segment,          # 'full' | 'S1' | 'S2' | 'S3' | 'mix'
        'mode': 'train',
        'obs_fn': A.make_obs,        # observation = make_obs(sensors) from agent/agent.py
        'sensors': getattr(A, 'SENSORS', None),   # sensors on the car (SENSORS in agent/agent.py)
    }
    return gym.make('carla-v0', params=params, disable_env_checker=True)


def main_train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if wandb_log:
        import wandb
        wandb.init(project='CARLA Final PPO')

    os.makedirs('models', exist_ok=True)
    model = PPO()
    obs_rms = A.RunningMeanStd(A.OBS_DIM)
    if args.pretrained:                               # continue from a saved model (network + normalization)
        ckpt = torch.load(args.pretrained, map_location=device, weights_only=False)
        model.net.load_state_dict(ckpt['model'])
        obs_rms.load_state_dict(ckpt['obs_rms'])
        # agent/model.pth is overwritten by the best RL model below: keep a copy of the starting model
        shutil.copy(args.pretrained, os.path.join('models', 'pretrained_start.pth'))
        print(f"Loaded pretrained model {args.pretrained} (copy: models/pretrained_start.pth)")
    print(f"Using {device} device")

    env = make_env(args.render, args.segment, args.port)
    try:
        raw_s = env.reset()
        obs_rms.update(raw_s)
        s = obs_rms.normalize(raw_s)
        score, n_epi, best_avg = 0.0, 0, -float('inf')
        recent_scores = collections.deque(maxlen=10)

        for n_update in range(1, total_updates + 1):
            t0 = time.time()
            for t in range(T_horizon):
                with torch.no_grad():
                    dist = model.pi(torch.from_numpy(s).float().unsqueeze(0).to(device))
                    a = dist.sample()
                    logp = dist.log_prob(a).sum().item()
                a = a[0].cpu().numpy()

                raw_s_prime, r, done, info = env.step(a)   # env clips the action to [-1, 1]
                obs_rms.update(raw_s_prime)
                s_prime = obs_rms.normalize(raw_s_prime)

                terminal = done and info['end_reason'] != 'time_over'   # time limit = cut, not a real end
                model.put_data((s, a, r * reward_scale, s_prime, logp, done, terminal))
                s = s_prime
                score += r

                if done:
                    n_epi += 1
                    recent_scores.append(score)
                    print("# episode {:4d} | {:4s} | score {:8.1f} | steps {:4d} | route {:6.0f} m | {}".format(
                        n_epi, info['segment'], score, info['time_step'], info['s'], info['end_reason']))
                    if wandb_log:
                        wandb.log({'episode': n_epi, 'score': score, 'route_s': info['s']})
                    score = 0.0
                    raw_s = env.reset()
                    obs_rms.update(raw_s)
                    s = obs_rms.normalize(raw_s)

            stats = model.train_net()
            avg = np.mean(recent_scores) if recent_scores else 0.0
            if recent_scores and avg > best_avg:
                best_avg = avg
                A.save_checkpoint(model.net, obs_rms, os.path.join('agent', A.MODEL_FILE))   # the submitted model
            print("== update {:4d} | avg score(10 ep) {:8.1f} | {} | {:.0f}s".format(
                n_update, avg, ', '.join(f'{k} {v:.4f}' for k, v in stats.items()), time.time() - t0))
            if wandb_log:
                wandb.log({'update': n_update, **stats})

            if n_update % save_frequency == 0:
                A.save_checkpoint(model.net, obs_rms, f'models/ppo_{n_update}.pth')
    finally:
        A.save_checkpoint(model.net, obs_rms, 'models/ppo_last.pth')
        if not os.path.exists(os.path.join('agent', A.MODEL_FILE)):   # no finished episode yet
            A.save_checkpoint(model.net, obs_rms, os.path.join('agent', A.MODEL_FILE))
        env.unwrapped.quit()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--render', type=int, default=1, help='1: show pygame chase camera, 0: headless (faster)')
    parser.add_argument('--segment', default='mix', help="training start: full | S1 | S2 | S3 | mix")
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--pretrained', default=None, help='start from this checkpoint (e.g. agent/model.pth of train_il.py)')
    args = parser.parse_args()

    main_train(args)
