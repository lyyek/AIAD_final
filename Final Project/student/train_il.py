#!/usr/bin/env python
# AX.50021 / MO.50102 Final Project (student skeleton): imitation learning (optional)
#
# Trains the network of agent/agent.py (ActorCritic) on the driving data recorded with collect_data.py and
# saves it to agent/model.pth in the same format as train_rl.py. The result can be evaluated directly
# (python evaluate.py) and used as the starting point of reinforcement learning (python train_rl.py --pretrained ...).
# Imitation learning is optional, but the final model must be trained with reinforcement learning as well.
#
# usage:
#   python train_il.py --data data                    # all episodes under data/ (searched recursively)
#   python train_il.py --data data --rebuild-obs 1    # recompute obs with the current make_obs() from the
#                                                     # saved sensors (after you changed make_obs)
#   python train_il.py --agent agent_camlidar_steer --data data --name il-csteer
#   python train_il.py --agent agent_csteer_s --data data/expert,data/dagger1 --steer-weight 10 --name il-expert
#                                                     # data of collect_expert.py (several folders: a,b,c)
#   python train_rl.py --agent agent_camlidar_steer --pretrained experiments/<IL ID>/model.pth --name ...
#
# --agent picks the agent folder (network, make_obs, action format). The output goes to a new experiment folder
# experiments/<YYYYMMDD-HHMM>_<machine>_<name>/ (model.pth + config.json), so no agent's model.pth is overwritten;
# put it into the agent folder with promote_model.py. Action labels follow the agent's ACTION_MODE:
# [pedal, steering rate] (recorded 'action') or [pedal, steering angle] (recorded 'action'[:, 0] and 'steer').

import os
import glob
import json
import time
import argparse

import numpy as np
import torch
import torch.optim as optim

from evaluate import load_agent_module


def _agent_dir():
    """--agent is read before everything else: the agent module defines the network and the observation."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--agent', default='agent')
    return p.parse_known_args()[0].agent


AGENT_DIR = _agent_dir()
A = load_agent_module(AGENT_DIR)   # <agent>/agent.py: make_obs, ActorCritic, RunningMeanStd, save_checkpoint
ACTION_MODE = getattr(A, 'ACTION_MODE', 'pedal_steer_rate')
HERE = os.path.dirname(os.path.abspath(__file__))

# Hyperparameters
learning_rate = 1e-3
batch_size    = 256
epochs        = 50
val_ratio     = 0.1         # part of the episodes kept for validation
steer_weight  = 1.0         # weight of the steering error in the loss (--steer-weight)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---- data ---------------------------------------------------------------------------------------
def load_step(npz_path, t):
    """Sensors of step t saved in episode_<n>/<t>.npz by collect_data.py (cameras, 3D LiDARs, ...; {} if none)."""
    p = os.path.join(npz_path[:-len('.npz')], '%06d.npz' % t)
    if not os.path.exists(p):
        return {}
    with np.load(p, allow_pickle=True) as d:
        out = {}
        for k in d.files:
            v = d[k]
            if v.dtype == object:                                  # event sensors (list of dicts) / None
                v = v.item() if v.ndim == 0 else v.tolist()
            out[k] = v
        return out


def rebuild_obs(npz_path, d):
    """make_obs() applied to the saved sensors of every step (as the env gave them to make_obs)."""
    keys = [k for k in d.files if k.startswith('sensor_')]
    if not keys:
        raise RuntimeError('%s has no sensor_* data (recorded with an old collect_data.py?)' % npz_path)
    arrays = {k[len('sensor_'):]: d[k] for k in keys}        # load every array once (npz decompresses on access)
    obs = []
    for t in range(len(d['action'])):
        sensors = {k: (v[t].item() if v[t].ndim == 0 else v[t]) for k, v in arrays.items()}
        sensors.update(load_step(npz_path, t))
        obs.append(np.asarray(A.make_obs(sensors), dtype=np.float32))
    return np.stack(obs)


def load_episodes(data_dir, rebuild):
    """-> list of (obs (T, obs_dim), action (T, 2)), one per recorded episode."""
    paths = sorted(p for d in data_dir.split(',') for p in glob.glob(os.path.join(d, '**', 'episode_*.npz'), recursive=True))
    if not paths:
        raise RuntimeError('no episode_*.npz under %s (record data with collect_data.py first)' % data_dir)
    episodes = []
    for p in paths:
        with np.load(p) as d:
            # collect_expert.py saves no obs (only the sensors): always rebuilt
            obs = rebuild_obs(p, d) if rebuild or 'obs' not in d.files else d['obs'].astype(np.float32)
            act = d['action'].astype(np.float32)
            if ACTION_MODE == 'pedal_steer_angle':          # label = [pedal, steering angle the driver set]
                act = np.stack([act[:, 0], d['steer'].astype(np.float32)], axis=1)
        if obs.shape[1] != A.OBS_DIM:
            raise RuntimeError('%s: obs has %d dims but OBS_DIM is %d (use --rebuild-obs 1)'
                               % (p, obs.shape[1], A.OBS_DIM))
        episodes.append((obs, act))
    print('loaded %d episodes, %d steps' % (len(episodes), sum(len(e[1]) for e in episodes)))
    return episodes


def split(episodes, seed):
    """Split by episode (steps of one episode are very similar, so a random step split would leak)."""
    idx = np.random.RandomState(seed).permutation(len(episodes))
    n_val = max(1, int(round(len(episodes) * val_ratio))) if len(episodes) > 1 else 0
    def pick(ids):                                  # one array, the episodes are released while it is filled
        n = sum(len(episodes[i][1]) for i in ids)
        obs, act, k = np.empty((n, episodes[ids[0]][0].shape[1]), np.float32), np.empty((n, 2), np.float32), 0
        for i in ids:
            m = len(episodes[i][1])
            obs[k:k + m], act[k:k + m] = episodes[i]
            episodes[i] = None
            k += m
        return obs, act
    val = pick(idx[:n_val]) if n_val else None
    train = pick(idx[n_val:])
    return train, val


# ---- training -----------------------------------------------------------------------------------
def compute_loss(net, s, a):
    """s: normalized observations (B, obs_dim), a: recorded actions (B, 2) of the human driver."""
    # Behaviour cloning: mean squared error between the policy mean (the deterministic action Agent.act() uses)
    # and the recorded action. The std is left to RL (it is the exploration noise of train_rl.py).
    # steer_weight > 1: a steering error of 0.05 matters far more for staying in the lane than a pedal error of
    # 0.05, but both have the same squared error.
    err = (net.pi(s).mean - a) ** 2
    return (err[:, 0] + steer_weight * err[:, 1]).mean()


def machine_id():
    """machine_id of Final Project/.machine.json (as train_rl.py), 'unknown' without it."""
    try:
        with open(os.path.join(HERE, '..', '.machine.json'), encoding='utf-8') as f:
            return json.load(f).get('machine_id') or 'unknown'
    except (OSError, ValueError):
        return 'unknown'


def main(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.out is None:                           # new experiment folder, as train_rl.py
        exp_id = '{}_{}_{}'.format(time.strftime('%Y%m%d-%H%M'), machine_id(), args.name)
        exp_dir = os.path.join('experiments', exp_id)
        if os.path.exists(exp_dir):
            raise FileExistsError(exp_dir + ' already exists: wait a minute or use another --name')
        os.makedirs(exp_dir)
        args.out = os.path.join(exp_dir, A.MODEL_FILE)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    print('agent: %s | action: %s | out: %s' % (AGENT_DIR, ACTION_MODE, args.out))

    episodes = load_episodes(args.data, bool(args.rebuild_obs))
    n_episodes, n_steps = len(episodes), int(sum(len(e[1]) for e in episodes))
    (s_train, a_train), val = split(episodes, args.seed)
    del episodes

    obs_rms = A.RunningMeanStd(A.OBS_DIM)          # normalization of the observation, saved with the model
    for i in range(0, len(s_train), 4096):         # in chunks: update() works in float64
        obs_rms.update(s_train[i:i + 4096])
    # The data stays in RAM (camera observations: ~58 KB per step); each batch is normalized on the GPU with
    # the same formula as RunningMeanStd.normalize().
    mean = torch.tensor(obs_rms.mean, dtype=torch.float, device=device)
    sd = torch.tensor(np.sqrt(np.maximum(obs_rms.var, 1e-2)), dtype=torch.float, device=device)

    def batch(s, a, ids):
        x = torch.from_numpy(s[ids]).to(device)
        return torch.clamp((x - mean) / sd, -10, 10), torch.from_numpy(a[ids]).to(device)

    net = A.ActorCritic(A.OBS_DIM).to(device)
    if not list(net.parameters()):
        raise NotImplementedError('the network has no layers yet: implement ActorCritic in agent/agent.py (TODO)')
    optimizer = optim.Adam(net.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=learning_rate * 0.05)
    best, t_start = float('inf'), time.time()
    for epoch in range(1, epochs + 1):
        net.train()
        perm = np.random.permutation(len(s_train))
        losses = []
        for i in range(0, len(perm), batch_size):
            loss = compute_loss(net, *batch(s_train, a_train, np.sort(perm[i:i + batch_size])))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()

        net.eval()
        msg = 'epoch {:4d} | train loss {:.4f}'.format(epoch, np.mean(losses))
        score = np.mean(losses)
        if val is not None:
            with torch.no_grad():
                parts = [(compute_loss(net, *batch(val[0], val[1], np.arange(i, min(i + 2048, len(val[0]))))).item(),
                          min(i + 2048, len(val[0])) - i) for i in range(0, len(val[0]), 2048)]
            score = sum(l * n for l, n in parts) / sum(n for _, n in parts)
            msg += ' | val loss {:.4f}'.format(score)
        if score < best:
            best = score
            net.cpu()
            A.save_checkpoint(net, obs_rms, args.out)   # same format as train_rl.py: evaluate.py / train_rl.py --pretrained
            net.to(device)
            msg += '  -> saved'
        print(msg + ' | {:.0f} s'.format(time.time() - t_start), flush=True)
    print('best model: %s' % args.out)
    with open(os.path.join(os.path.dirname(args.out) or '.', 'il_config.json'), 'w') as f:
        json.dump({'agent': AGENT_DIR, 'action': ACTION_MODE, 'data': args.data, 'rebuild_obs': args.rebuild_obs,
                   'episodes': n_episodes, 'steps': n_steps, 'steer_weight': steer_weight,
                   'epochs': epochs, 'learning_rate': learning_rate, 'batch_size': batch_size, 'seed': args.seed,
                   'best_loss': best, 'model': args.out, 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, f, indent=1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data', help='folder(s) with the episodes of collect_data.py / collect_expert.py (a,b,c)')
    parser.add_argument('--rebuild-obs', type=int, default=0, help='1: obs = make_obs(saved sensors)')
    parser.add_argument('--agent', default='agent', help='agent folder (network, make_obs, action format)')
    parser.add_argument('--name', default='il', help='experiment name (folder experiments/<time>_<machine>_<name>)')
    parser.add_argument('--out', default=None, help='model file (default: <new experiment folder>/model.pth)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=epochs)
    parser.add_argument('--lr', type=float, default=learning_rate)
    parser.add_argument('--steer-weight', type=float, default=steer_weight, help='weight of the steering error in the loss')
    cli = parser.parse_args()
    epochs, learning_rate, steer_weight = cli.epochs, cli.lr, cli.steer_weight
    main(cli)
