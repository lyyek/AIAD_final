#!/usr/bin/env python
# AX.50021 / MO.50102 Final Project (student skeleton): reinforcement learning
#
# The PPO skeleton below is only a starting point: any algorithm is allowed, and external RL libraries
# (stable-baselines3, ...) may be used. Imitation learning is allowed, but the final model must be
# trained with reinforcement learning as well (e.g. IL pre-training + RL fine-tuning).
# What you submit is the agent/ folder; it is evaluated with `python evaluate.py` (see agent/agent.py).
# CARLA 0.9.16 / Python 3.12 / PyTorch / gym 0.25.2 / numpy 1.26.4
#
# Changes to the skeleton (multi-PC workflow, see Final Project/docs/multi_pc_workflow.md):
#   - every run writes to its own folder experiments/<YYYYMMDD-HHMM>_<machine>_<name>/:
#       config.json, metrics.csv (per update), episodes.csv (per episode),
#       checkpoints/last.pth (full training state, for --resume), best.pth, update_<n>.pth (model + obs_rms)
#   - agent/model.pth is NOT overwritten by training any more: copy a chosen checkpoint there with
#       python promote_model.py experiments/<ID> [best|last|update_<n>]
#   - --resume continues a run (optimizer, counters, best score, RNG states); on another PC it starts a new
#     experiment folder with "parent" = the old one, so the two PCs never write into the same folder
#
# usage:
#   python train_rl.py --name ppo-base [--segment mix] [--render 0]
#   python train_rl.py --resume experiments/<ID>                 # continue an interrupted run
#   python train_rl.py --pretrained agent/model.pth --name rl-ft  # start from a trained model (e.g. train_il.py)
#   python train_rl.py --name smoke --horizon 256 --total-updates 2   # quick check of the pipeline
#   python train_rl.py --agent agent_camlidar --name camlidar     # train another agent folder (variant C)
#   fine-tuning an imitation model (train_il.py) without destroying it (all off by default):
#   python train_rl.py --agent agent_csteer_s --pretrained experiments/<IL ID>/model.pth --name ft --reward safe \
#       --lr 3e-5 --critic-lr 3e-4 --target-kl 0.01 --critic-warmup 10 --critic-detach 1 --freeze-obs-norm 1 \
#       --bc-data data/expert --bc-coef 1.0
#   python evaluate.py                                           # official evaluation of agent/

import os
import sys
import csv
import json
import time
import random
import shutil
import argparse
import platform
import subprocess
import collections

import gym
import gym_carla  # noqa: F401  (registers carla-v0)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from evaluate import load_agent_module
import gym_carla.envs.training as training_rules   # REWARD_VARIANT is set from --reward


def _agent_dir():
    """--agent is read before everything else: the agent module defines the network and the observation."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--agent', default='agent')
    return p.parse_known_args()[0].agent


AGENT_DIR = _agent_dir()            # agent (variant A, default) or agent_camlidar (variant C)
A = load_agent_module(AGENT_DIR)    # <agent>/agent.py: make_obs, ActorCritic, RunningMeanStd, save_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))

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
target_kl       = None      # e.g. 0.03: stop the epochs of an update early when the policy moved too far
# Fine-tuning a pretrained (imitation) policy. An imitation model has a trained actor but an untrained critic,
# so the first advantages are noise and plain PPO would push the actor away from what it learned.
critic_warmup   = 0         # first N updates: only the critic is trained (the policy is not changed)
critic_detach   = False     # the value loss does not change the encoder shared with the actor (critic head only)
critic_lr       = None      # learning rate of the critic head (None = learning_rate). With a small --lr for the
                            # pretrained actor the untrained critic would learn too slowly; use with critic_detach
freeze_obs_norm = False     # keep the observation normalization of the pretrained model (no running update)
bc_coef         = 0.0       # weight of an imitation loss on expert data added to the PPO loss (0 = off)
bc_steer_weight = 10.0      # weight of the steering error inside that imitation loss (as train_il.py --steer-weight)

save_frequency  = 10        # also keep checkpoints/update_<n>.pth every 10 updates
wandb_log       = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PPO:
    def __init__(self):
        self.data = []
        self.net = A.ActorCritic(A.OBS_DIM).to(device)   # the network lives in agent/agent.py
        if not list(self.net.parameters()):
            raise NotImplementedError('the network has no layers yet: implement ActorCritic in agent/agent.py (TODO)')
        if critic_lr is not None and hasattr(self.net, 'critic'):      # own learning rate for the critic head
            head = list(self.net.critic.parameters())
            rest = [p for p in self.net.parameters() if all(p is not q for q in head)]
            self.optimizer = optim.Adam([{'params': rest}, {'params': head, 'lr': critic_lr}], lr=learning_rate)
        else:
            self.optimizer = optim.Adam(self.net.parameters(), lr=learning_rate)

    def pi(self, x):
        return self.net.pi(x)

    def v(self, x, detach=False):
        if detach:                                    # critic head on the shared features, no gradient into them
            return self.net.critic(self.net.features(x).detach())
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

    def train_net(self, warmup=False, bc=None):
        """warmup: train only the critic. bc: ExpertBatches, adds bc_coef x imitation loss to every minibatch."""
        s, a, r, s_prime, done_mask, term_mask, logp_old = self.make_batch()

        # 1. advantages with GAE and value targets (fixed during the epochs below)
        with torch.no_grad():
            v, v_prime = self.v(s), self.v(s_prime)
            delta = r + gamma * v_prime * term_mask - v                 # TD error of each step
            adv = torch.zeros_like(r)
            gae = torch.zeros(1, device=device)
            for t in reversed(range(len(r))):                         # A_t = delta_t + gamma*lambda*A_{t+1}
                gae = delta[t] + gamma * lmbda * done_mask[t] * gae      # reset at episode ends
                adv[t] = gae
            v_target = adv + v                                        # = lambda-return
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)              # normalized for the policy loss

        # 2. K_epoch passes over shuffled minibatches
        n = len(r)
        keys = ('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_frac') + (('bc_loss',) if bc is not None else ())
        sums = collections.defaultdict(float, {k: 0.0 for k in keys})   # fixed column order in metrics.csv
        n_mb, stop = 0, False
        for _ in range(K_epoch):
            perm = torch.randperm(n, device=device)
            for i in range(0, n, minibatch_size):
                idx = perm[i:i + minibatch_size]
                dist = self.pi(s[idx])
                logp = dist.log_prob(a[idx]).sum(1, keepdim=True)      # joint log-prob of the 2 action dims
                log_ratio = logp - logp_old[idx]
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv[idx]
                surr2 = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * adv[idx]
                policy_loss = -torch.min(surr1, surr2).mean()            # clipped surrogate (maximize -> minus)
                value_loss = F.mse_loss(self.v(s[idx], critic_detach or warmup), v_target[idx])
                entropy = dist.entropy().sum(1).mean()
                if warmup:                            # only the critic head gets a gradient
                    loss = vf_coef * value_loss
                else:
                    loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
                    if bc is not None:
                        s_bc, a_bc = bc.sample(len(idx))
                        err = (self.pi(s_bc).mean - a_bc) ** 2
                        bc_loss = (err[:, 0] + bc_steer_weight * err[:, 1]).mean()
                        loss = loss + bc_coef * bc_loss
                        sums['bc_loss'] += bc_loss.item()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()   # KL(old || new) estimate
                    clip_frac = ((ratio - 1).abs() > eps_clip).float().mean().item()
                for k, val in (('policy_loss', policy_loss.item()), ('value_loss', value_loss.item()),
                               ('entropy', entropy.item()), ('approx_kl', approx_kl), ('clip_frac', clip_frac)):
                    sums[k] += val
                n_mb += 1
                if target_kl is not None and approx_kl > 1.5 * target_kl and not warmup:
                    stop = True
                    break
            if stop:
                break

        # 3. statistics
        stats = {k: val / max(n_mb, 1) for k, val in sums.items()}
        with torch.no_grad():
            var_t = v_target.var()
            stats['explained_var'] = (1 - (v_target - self.v(s)).var() / (var_t + 1e-8)).item()
            stats['std'] = self.net.log_std.exp().mean().item() if hasattr(self.net, 'log_std') else float('nan')
        return stats


class ExpertBatches:
    """Expert data of collect_expert.py / collect_data.py for the imitation term of the fine-tuning loss.
    Kept in RAM as raw observations; a batch is normalized with the current obs_rms (as the rollout data)."""

    def __init__(self, data_dirs, obs_rms):
        import train_il                               # its loader (rebuilds the observations with make_obs)
        episodes = train_il.load_episodes(data_dirs, True)
        n, k = sum(len(e[1]) for e in episodes), 0
        self.obs, self.act = np.empty((n, A.OBS_DIM), np.float32), np.empty((n, 2), np.float32)
        for i, (o, a) in enumerate(episodes):         # one array; the episodes are released while it is filled
            self.obs[k:k + len(a)], self.act[k:k + len(a)] = o, a
            episodes[i] = None
            k += len(a)
        self.obs_rms = obs_rms
        self.rng = np.random.default_rng(0)

    def sample(self, n):
        ids = np.sort(self.rng.integers(0, len(self.obs), n))
        return (torch.from_numpy(self.obs_rms.normalize(self.obs[ids])).to(device),
                torch.from_numpy(self.act[ids]).to(device))


def make_env(render, segment='full', port=2000, seed=None, mix=None):
    params = {
        'host': 'localhost',
        'port': port,
        'real_time': False,
        'render': render,
        'segment': segment,          # 'full' | 'S1' | 'S2' | 'S3' | 'mix'
        'mode': 'train',
        'obs_fn': A.make_obs,        # observation = make_obs(sensors) from agent/agent.py
        'sensors': getattr(A, 'SENSORS', None),   # sensors on the car (SENSORS in agent/agent.py)
        'seed': seed,                # random choice of the start segment with 'mix'
    }
    if mix:
        params['mix'] = mix          # shares of the start segments with 'mix' (default: carla_env.py)
    return gym.make('carla-v0', params=params, disable_env_checker=True)


# ---- experiment folder / checkpoints ------------------------------------------------------------
def machine_id():
    """machine_id of Final Project/.machine.json (git-ignored, one per PC), 'unknown' without it."""
    try:
        with open(os.path.join(HERE, '..', '.machine.json'), encoding='utf-8') as f:
            return json.load(f).get('machine_id') or 'unknown'
    except (OSError, ValueError):
        return 'unknown'


def git_state():
    def run(*cmd):
        try:
            return subprocess.run(['git', *cmd], cwd=HERE, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ''
    return {'commit': run('rev-parse', '--short', 'HEAD') or None,
            'dirty': bool(run('status', '--porcelain', '--', '.'))}


def new_exp_dir(machine, name):
    exp_id = '{}_{}_{}'.format(time.strftime('%Y%m%d-%H%M'), machine, name)
    path = os.path.join('experiments', exp_id)
    if os.path.exists(path):                                   # two runs started in the same minute
        raise FileExistsError(path + ' already exists: wait a minute or use another --name')
    os.makedirs(os.path.join(path, 'checkpoints'))
    return exp_id, path


class _Tee:
    """Console output also goes to <exp>/train.log (git-ignored raw log)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def snapshot_code(exp_dir, tag):
    """Copy the files that define this run (agent, trainer, reward) into <exp>/<tag>/: the exact code is kept
    even if it was not committed (git 'dirty') or changes later."""
    dst = os.path.join(exp_dir, tag)
    os.makedirs(dst, exist_ok=True)
    for src in (os.path.join(AGENT_DIR, 'agent.py'), os.path.join(HERE, 'train_rl.py'),
                os.path.join(HERE, 'gym_carla', 'envs', 'training.py')):
        shutil.copy2(src, dst)


def atomic_save(obj, path):
    """Write to a temporary file, then replace: an interrupted save never destroys the previous file."""
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def rng_state(env):
    st = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
          'env': env.unwrapped.rng.bit_generator.state}
    if torch.cuda.is_available():
        st['cuda'] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st, env):
    random.setstate(st['python'])
    np.random.set_state(st['numpy'])
    torch.set_rng_state(st['torch'].cpu())            # torch.load(map_location=cuda) moved it: must be a CPU tensor
    env.unwrapped.rng.bit_generator.state = st['env']
    if 'cuda' in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([x.cpu() for x in st['cuda']])
        except RuntimeError:                          # different number of GPUs on this PC
            pass


def model_only(net, obs_rms, meta):
    """Same keys as agent.save_checkpoint() (Agent loads it directly) + where it came from."""
    return {'model': net.state_dict(), 'obs_rms': obs_rms.state_dict(), 'meta': meta}


def main_train(args):
    machine = args.machine or machine_id()
    ckpt = None
    if args.resume:
        ckpt_path = args.resume if os.path.isfile(args.resume) else os.path.join(args.resume, 'checkpoints', 'last.pth')
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ckpt['config'].get('agent', 'agent') != AGENT_DIR:
            raise RuntimeError('checkpoint was trained with --agent %s, not %s' % (ckpt['config'].get('agent'), AGENT_DIR))
        if ckpt['config']['obs_dim'] != A.OBS_DIM:
            raise RuntimeError('checkpoint OBS_DIM %d != agent OBS_DIM %d' % (ckpt['config']['obs_dim'], A.OBS_DIM))
    segment = args.segment or (ckpt['config']['segment'] if ckpt else 'mix')
    if args.mix:                                   # e.g. "full:0.7,S1:0.3"
        mix = {k: float(v) for k, v in (item.split(':') for item in args.mix.split(','))}
    else:
        mix = ckpt['config'].get('mix') if ckpt else None
    n_updates_total = args.total_updates or (ckpt['config']['total_updates'] if ckpt else total_updates)
    horizon = args.horizon or (ckpt['config']['horizon'] if ckpt else T_horizon)
    reward = args.reward or (ckpt['config'].get('reward', 'base') if ckpt else 'base')
    if reward not in training_rules.REWARD_VARIANTS:
        raise RuntimeError('unknown --reward %s (choose from %s)' % (reward, ', '.join(training_rules.REWARD_VARIANTS)))
    training_rules.REWARD_VARIANT = reward
    # --speed-cap: cap of the progress reward of safe2 .. safe4 (default: the 7 m/s of the standard expert)
    speed_cap = args.speed_cap if args.speed_cap is not None else (ckpt['config'].get('speed_cap') if ckpt else None)
    if speed_cap is not None:
        training_rules.SAFE2_SPEED = float(speed_cap)
        training_rules.W_WAIT = training_rules.W_PROGRESS * float(speed_cap) * training_rules.STEP_SECONDS
    global target_kl                                  # --target-kl, else the resumed run's value, else the default
    if args.target_kl is not None:
        target_kl = args.target_kl if args.target_kl > 0 else None
    elif ckpt is not None:
        target_kl = ckpt['config']['hyperparameters'].get('target_kl')
    # fine-tuning options: command line, else the resumed run's values, else off
    global learning_rate, critic_warmup, critic_detach, critic_lr, freeze_obs_norm, bc_coef, bc_steer_weight
    old_ft = ckpt['config'].get('finetune', {}) if ckpt is not None else {}
    pick = lambda value, key, default: value if value is not None else old_ft.get(key, default)
    if args.lr is not None:
        learning_rate = args.lr
    elif ckpt is not None:
        learning_rate = ckpt['config']['hyperparameters'].get('learning_rate', learning_rate)
    critic_warmup = pick(args.critic_warmup, 'critic_warmup', critic_warmup)
    critic_detach = bool(pick(args.critic_detach, 'critic_detach', critic_detach))
    critic_lr = pick(args.critic_lr, 'critic_lr', critic_lr)
    freeze_obs_norm = bool(pick(args.freeze_obs_norm, 'freeze_obs_norm', freeze_obs_norm))
    bc_coef = pick(args.bc_coef, 'bc_coef', bc_coef)
    bc_steer_weight = pick(args.bc_steer_weight, 'bc_steer_weight', bc_steer_weight)
    bc_data = pick(args.bc_data, 'bc_data', None)
    if bc_coef > 0 and not bc_data:
        raise RuntimeError('--bc-coef needs --bc-data <folder(s) with expert episodes>')
    finetune = {'critic_warmup': critic_warmup, 'critic_detach': critic_detach, 'critic_lr': critic_lr,
                'freeze_obs_norm': freeze_obs_norm,
                'bc_coef': bc_coef, 'bc_steer_weight': bc_steer_weight, 'bc_data': bc_data if bc_coef > 0 else None}

    run_info = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'machine': machine, 'git': git_state(),
                'command': ' '.join(sys.argv), 'python': platform.python_version(), 'torch': torch.__version__,
                'device': str(device)}
    # one folder per run and per machine: never write into another PC's folder
    if ckpt is not None and ckpt['machine'] == machine and not args.new_exp:
        exp_id, exp_dir = ckpt['exp_id'], os.path.relpath(os.path.dirname(os.path.dirname(os.path.abspath(ckpt_path))))
        config = dict(ckpt['config'])                  # same run: keep its config, record this resume
        config.update(segment=segment, total_updates=n_updates_total, horizon=horizon, reward=reward)
        config['hyperparameters'] = dict(config['hyperparameters'], target_kl=target_kl, learning_rate=learning_rate)
        config['resumes'] = config.get('resumes', []) + [dict(run_info, from_update=ckpt['n_update'])]
    else:
        name = args.name or ((ckpt['config']['name'] + '-r') if ckpt else 'ppo')
        exp_id, exp_dir = new_exp_dir(machine, name)
        config = {
            'exp_id': exp_id, 'name': exp_id.split('_', 2)[2], 'machine': machine, 'agent': AGENT_DIR,
            'parent': ckpt['exp_id'] if ckpt else None, 'resumed_from': args.resume, 'pretrained': args.pretrained,
            'segment': segment, 'reward': reward, 'action': getattr(A, 'ACTION_MODE', 'pedal_steer_rate'),
            'seed': args.seed, 'total_updates': n_updates_total, 'horizon': horizon,
            'hyperparameters': {k: globals()[k] for k in ('learning_rate', 'gamma', 'lmbda', 'eps_clip', 'K_epoch',
                                'minibatch_size', 'vf_coef', 'ent_coef', 'max_grad_norm', 'reward_scale', 'target_kl')},
            'obs_dim': A.OBS_DIM, 'sensors': getattr(A, 'SENSORS', None), 'run': run_info,
        }
    config['max_hours'] = args.max_hours
    config['mix'] = mix
    config['speed_cap'] = training_rules.SAFE2_SPEED
    config['finetune'] = finetune
    ckpt_dir = os.path.join(exp_dir, 'checkpoints')
    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=1)
    snapshot_code(exp_dir, 'code' if not config.get('resumes') else 'code_resume%d' % len(config['resumes']))
    log_f = open(os.path.join(exp_dir, 'train.log'), 'a', encoding='utf-8')
    sys.stdout, sys.stderr = _Tee(sys.__stdout__, log_f), _Tee(sys.__stderr__, log_f)
    print('experiment:', exp_dir, '(parent: %s)' % config['parent'] if config.get('parent') else '')
    print('agent: %s | action: %s | reward: %s (speed cap %.1f m/s) | target_kl: %s' % (AGENT_DIR, getattr(A, 'ACTION_MODE', 'pedal_steer_rate'), reward, training_rules.SAFE2_SPEED, target_kl))
    if any(finetune.values()) or args.lr is not None:
        print('fine-tuning: lr %g | %s' % (learning_rate, ', '.join('%s %s' % kv for kv in finetune.items())))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if wandb_log:
        import wandb
        wandb.init(project='CARLA Final PPO', name=exp_id, config=config, resume='allow', id=exp_id)

    model = PPO()
    obs_rms = A.RunningMeanStd(A.OBS_DIM)
    start_update, total_steps, n_epi, best_avg = 1, 0, 0, -float('inf')
    recent_scores = collections.deque(maxlen=10)
    if ckpt is not None:                              # continue a run: everything that shapes the next updates
        model.net.load_state_dict(ckpt['model'])
        model.optimizer.load_state_dict(ckpt['optimizer'])
        obs_rms.load_state_dict(ckpt['obs_rms'])
        start_update, total_steps, n_epi = ckpt['n_update'] + 1, ckpt['total_steps'], ckpt['n_epi']
        best_avg = ckpt['best_avg']
        recent_scores.extend(ckpt['recent_scores'])
        print(f"Resumed {ckpt['exp_id']} at update {ckpt['n_update']} ({total_steps} steps, best avg {best_avg:.1f})")
    elif args.pretrained:                             # start from a saved model (network + normalization)
        pre = torch.load(args.pretrained, map_location=device, weights_only=False)
        model.net.load_state_dict(pre['model'])
        obs_rms.load_state_dict(pre['obs_rms'])
        atomic_save(pre, os.path.join(ckpt_dir, 'pretrained_start.pth'))
        print(f"Loaded pretrained model {args.pretrained}")
    print(f"Using {device} device")
    if (critic_detach or critic_warmup) and not (hasattr(model.net, 'features') and hasattr(model.net, 'critic')):
        raise RuntimeError('--critic-detach / --critic-warmup need an ActorCritic with features() and critic')
    bc = ExpertBatches(bc_data, obs_rms) if bc_coef > 0 else None

    def meta(n_update):
        return {'exp_id': exp_id, 'machine': machine, 'n_update': n_update, 'total_steps': total_steps,
                'best_avg': best_avg, 'git': run_info['git'], 'saved': time.strftime('%Y-%m-%d %H:%M:%S')}

    def save_last(n_update):
        state = model_only(model.net, obs_rms, meta(n_update))
        state.update({'optimizer': model.optimizer.state_dict(), 'n_update': n_update, 'total_steps': total_steps,
                      'n_epi': n_epi, 'best_avg': best_avg, 'recent_scores': list(recent_scores),
                      'rng': rng_state(env), 'config': config, 'exp_id': exp_id, 'machine': machine})
        atomic_save(state, os.path.join(ckpt_dir, 'last.pth'))

    to_env_action = getattr(A, 'to_control', None) or (lambda a: a)   # agent folders with another action format
    env = make_env(args.render, segment, args.port, args.seed, mix)
    t_start = time.time()
    done_update = start_update - 1                    # last update whose result is in model.net
    try:
        raw_s = env.reset()
        if ckpt is not None:
            set_rng_state(ckpt['rng'], env)
        if freeze_obs_norm:                           # keep the pretrained normalization
            obs_rms.update = lambda x: None
        obs_rms.update(raw_s)
        s = obs_rms.normalize(raw_s)
        score = 0.0

        for n_update in range(start_update, n_updates_total + 1):
            t0 = time.time()
            for t in range(horizon):
                with torch.no_grad():
                    dist = model.pi(torch.from_numpy(s).float().unsqueeze(0).to(device))
                    a = dist.sample()
                    logp = dist.log_prob(a).sum().item()
                a = a[0].cpu().numpy()

                # the env gets what Agent.act() would return for this network output (same action format)
                raw_s_prime, r, done, info = env.step(to_env_action(a))   # env clips the action to [-1, 1]
                obs_rms.update(raw_s_prime)
                s_prime = obs_rms.normalize(raw_s_prime)
                total_steps += 1

                terminal = done and info['end_reason'] != 'time_over'   # time limit = cut, not a real end
                model.put_data((s, a, r * reward_scale, s_prime, logp, done, terminal))
                s = s_prime
                score += r

                if done:
                    n_epi += 1
                    recent_scores.append(score)
                    print("# episode {:4d} | {:4s} | score {:8.1f} | steps {:4d} | route {:6.0f} m | {}".format(
                        n_epi, info['segment'], score, info['time_step'], info['s'], info['end_reason']))
                    append_csv(os.path.join(exp_dir, 'episodes.csv'), {
                        'episode': n_epi, 'update': n_update, 'total_steps': total_steps, 'segment': info['segment'],
                        'score': round(score, 3), 'steps': info['time_step'], 'route_s': round(info['s'], 1),
                        'end_reason': info['end_reason']})
                    if wandb_log:
                        wandb.log({'episode': n_epi, 'score': score, 'route_s': info['s']})
                    score = 0.0
                    raw_s = env.reset()
                    obs_rms.update(raw_s)
                    s = obs_rms.normalize(raw_s)

            t_rollout = time.time() - t0
            stats = model.train_net(warmup=n_update <= critic_warmup, bc=bc)
            done_update = n_update
            avg = np.mean(recent_scores) if recent_scores else 0.0
            improved = bool(recent_scores) and avg > best_avg
            if improved:
                best_avg = avg
                atomic_save(model_only(model.net, obs_rms, meta(n_update)), os.path.join(ckpt_dir, 'best.pth'))
            if n_update % save_frequency == 0:
                atomic_save(model_only(model.net, obs_rms, meta(n_update)),
                            os.path.join(ckpt_dir, 'update_%d.pth' % n_update))
            save_last(n_update)                       # every update: an interruption loses at most one rollout

            elapsed_h = (time.time() - t_start) / 3600
            append_csv(os.path.join(exp_dir, 'metrics.csv'), {
                'update': n_update, 'total_steps': total_steps, 'episodes': n_epi, 'avg_score10': round(avg, 3),
                'best_avg': round(best_avg, 3), **{k: round(v, 5) for k, v in stats.items()},
                'rollout_s': round(t_rollout, 1), 'update_s': round(time.time() - t0 - t_rollout, 1),
                'elapsed_h': round(elapsed_h, 3)})
            print("== update {:4d} | steps {:7d} | avg score(10 ep) {:8.1f}{} | {} | {:.0f}s".format(
                n_update, total_steps, avg, ' *best' if improved else '',
                ', '.join(f'{k} {v:.4f}' for k, v in stats.items()), time.time() - t0))
            if wandb_log:
                wandb.log({'update': n_update, **stats})

            if args.max_hours and elapsed_h >= args.max_hours:
                print(f'stopping: --max-hours {args.max_hours} reached (resume with --resume {exp_dir})')
                break
    except KeyboardInterrupt:
        print(f'interrupted: the last finished update ({done_update}) is saved (resume with --resume {exp_dir})')
    finally:
        if done_update >= start_update or ckpt is None:
            save_last(done_update)
        env.unwrapped.quit()
    print('checkpoints:', ckpt_dir)
    print('to use a model for evaluation: python promote_model.py', exp_dir, '[best|last]',
          '' if AGENT_DIR == 'agent' else '--agent ' + AGENT_DIR)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--render', type=int, default=1, help='1: show pygame chase camera, 0: headless (faster)')
    parser.add_argument('--segment', default=None, help="training start: full | S1 | S2 | S3 | mix (default mix)")
    parser.add_argument('--mix', default=None, help='with --segment mix: shares of the start segments, e.g. "full:0.7,S1:0.3" '
                        '(default: S1 0.3, S2 0.3, S3 0.2, full 0.2)')
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--name', default=None, help='short experiment name, e.g. ppo-base (folder: <time>_<machine>_<name>)')
    parser.add_argument('--resume', default=None, help='experiments/<ID> (uses checkpoints/last.pth) or a .pth file')
    parser.add_argument('--new-exp', action='store_true', help='with --resume: write to a new folder even on the same PC')
    parser.add_argument('--pretrained', default=None, help='start from this checkpoint (e.g. agent/model.pth of train_il.py)')
    parser.add_argument('--total-updates', type=int, default=None, help=f'default {total_updates}')
    parser.add_argument('--horizon', type=int, default=None, help=f'steps per update, default {T_horizon}')
    parser.add_argument('--max-hours', type=float, default=None, help='stop cleanly after this many hours (lab PC time)')
    parser.add_argument('--machine', default=None, help='override machine_id of Final Project/.machine.json')
    parser.add_argument('--agent', default='agent', help='agent folder: agent (A) | agent_camlidar (C) | agent_steer')
    parser.add_argument('--reward', default=None, help='reward variant of gym_carla/envs/training.py (default base)')
    parser.add_argument('--speed-cap', type=float, default=None, help='cap of the progress reward of safe2 .. safe4 [m/s] '
                        '(default 7.0; set it to the --cruise of collect_expert.py)')
    parser.add_argument('--target-kl', type=float, default=None,
                        help='stop the PPO epochs of an update early when approx_kl > 1.5 x this (default off, 0 = off)')
    parser.add_argument('--lr', type=float, default=None, help=f'learning rate (default {learning_rate})')
    parser.add_argument('--critic-warmup', type=int, default=None, help='first N updates train only the critic')
    parser.add_argument('--critic-detach', type=int, default=None, help='1: the value loss does not change the shared encoder')
    parser.add_argument('--critic-lr', type=float, default=None, help='learning rate of the critic head (default: --lr)')
    parser.add_argument('--freeze-obs-norm', type=int, default=None, help='1: keep the pretrained observation normalization')
    parser.add_argument('--bc-data', default=None, help='expert episodes (folder or a,b,c) for the imitation term')
    parser.add_argument('--bc-coef', type=float, default=None, help='weight of the imitation term in the PPO loss (default 0 = off)')
    parser.add_argument('--bc-steer-weight', type=float, default=None, help=f'steering weight inside the imitation term (default {bc_steer_weight})')
    args = parser.parse_args()

    main_train(args)
