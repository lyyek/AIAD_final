#!/usr/bin/env python
# Measurement only: safety margins of policy checkpoints (nothing is recorded or changed in the project).
#
# Why: the official evaluation (3 runs) only says "no collision". It does not show how close a policy came to one,
# and its runs are not perfectly repeatable. Checkpoints of 20261212-0246_local_csteer-s-il-ppo all scored 100.00
# in 3 runs, but the later ones had stopped waiting at the S1 crosswalk (see EXPERIMENTS.md). This script drives a
# checkpoint with its mean action and reads, from the simulator, how much room it left.
#
# The expert of student/collect_expert.py is called every step ONLY to read its simulator-side values (route s,
# gap to the nearest pedestrian on the road / vehicle in the planned lane, offset to the expert's line).
# The checkpoint drives. Nothing here is used by an agent folder.
#
# Run from Final Project/student/ (CARLA server running, no training at the same time):
#   python ../tools/margin_probe.py --ckpts u20=experiments/<ID>/checkpoints/update_20.pth,u40=...     S1 segment, 8 episodes each
#   python ../tools/margin_probe.py --env eval --episodes 1 --ckpts ...                               official course
#   python ../tools/margin_probe.py --std 0.25,0.06 --mix full:0.5,S1:0.5 --episodes 16 --ckpts ...   with action noise
#
# Columns per episode:
#   stop s        route position of the first full stop (< 0.1 m/s) before the crosswalk (expert: ~198.4 m)
#   ped gap       smallest distance front bumper -> pedestrian on the road ahead (expert: 6.6 m; 0 = drove through)
#   creep         metres driven after that first stop while a pedestrian was still on the road (expert: ~0)
#   v clear       speed at the moment the road became empty (expert: 0, it starts only then)
#   veh gap       smallest gap to a vehicle in the expert's planned lane        max off   largest offset to the expert's line
import os
import sys
import time
import argparse

import numpy as np

sys.path.insert(0, '.')
import gym
import gym_carla  # noqa: F401  (registers carla-v0)
import collect_expert as CE
from evaluate import load_agent_module, make_eval_env
from gym_carla.envs.sensors import validate_specs

KIND = {'': 0, 'walker': 1, 'vehicle': 2}


def run_episode(env, core, learner, std, rng, eval_env, dump=None):
  sensors = env.reset()
  expert = CE.Expert(core)
  done, trace = False, []
  while not done:
    expert.act()
    inf = expert.info
    a = learner.act(sensors)
    if std is not None:
      a = tuple(float(np.clip(x + rng.normal(0.0, sd), -1, 1)) for x, sd in zip(a, std))
    trace.append((inf['s'], inf['v'], min(inf['gap'], 999.0), KIND[inf['gap_kind']], inf['line_offset'], a[0], a[1]))
    sensors, _, done, info = env.step(CE.control(*a))
  t = np.array(trace, dtype=np.float32)        # columns: s, v, gap, kind, offset, pedal, steer
  if dump:
    np.save(dump, t)
  s, v, gap, kind, off = t[:, 0], t[:, 1], t[:, 2], t[:, 3], t[:, 4]
  idx, ped, veh = np.arange(len(t)), kind == 1, kind == 2
  m = {'steps': len(t), 's_end': float(s[-1]), 'max_off': float(off.max()),
       'ped_gap': float(gap[ped].min()) if ped.any() else float('nan'),
       'veh_gap': float(gap[veh].min()) if veh.any() else float('nan'),
       'stop_s': float('nan'), 'creep': float('nan'), 'v_clear': float('nan')}
  stopped = (v < 0.1) & (s > 150.0) & (s < 215.0)
  if stopped.any():
    first = int(np.argmax(stopped))
    m['stop_s'] = float(s[first])
    on = ped & (idx >= first)
    if on.any():
      last = int(idx[on].max())
      m['creep'] = float(s[on].max() - s[first])
      m['v_clear'] = float(v[min(last + 1, len(t) - 1)])
  if eval_env:
    sc = info['score']
    m['end'], m['segment'] = 'DS %.2f' % sc['driving_score'], 'eval'
    m['ok'] = sc['driving_score'] >= 99.99
  else:
    m['end'], m['segment'] = info['end_reason'], info['segment']
    m['ok'] = info['end_reason'] == 'goal'
  return m


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--agent', default='agent_csteer_s')
  p.add_argument('--ckpts', required=True, help='name=path,name=path (checkpoints of train_rl.py / train_il.py)')
  p.add_argument('--env', default='train', choices=['train', 'eval'], help='train: segments of --mix, eval: official course')
  p.add_argument('--episodes', type=int, default=8)
  p.add_argument('--mix', default='S1:1')
  p.add_argument('--std', default=None, help='"pedal,steer": Gaussian noise added to the executed action')
  p.add_argument('--seed', type=int, default=7)
  p.add_argument('--port', type=int, default=2000)
  p.add_argument('--dump', default=None, help='folder for the per-step traces (.npy)')
  args = p.parse_args()

  A = load_agent_module(args.agent)
  specs = validate_specs(getattr(A, 'SENSORS', None))
  std = [float(x) for x in args.std.split(',')] if args.std else None
  summary = []
  for item in args.ckpts.split(','):
    name, path = item.split('=')
    learner = CE.Learner(A, path)
    rng = np.random.default_rng(args.seed)
    if args.env == 'eval':
      env = make_eval_env(specs, False, False, args.port)
    else:
      mix = {k: float(x) for k, x in (it.split(':') for it in args.mix.split(','))}
      env = gym.make('carla-v0', params={'port': args.port, 'render': False, 'sensors': specs, 'segment': 'mix',
                                         'mix': mix, 'mode': 'train', 'obs_fn': None, 'seed': args.seed},
                     disable_env_checker=True)
    core = env.unwrapped
    res, t0 = [], time.time()
    try:
      for ep in range(args.episodes):
        dump = None
        if args.dump:
          os.makedirs(args.dump, exist_ok=True)
          dump = os.path.join(args.dump, '%s_%s_ep%02d.npy' % (name, args.env, ep + 1))
        m = run_episode(env, core, learner, std, rng, args.env == 'eval', dump)
        res.append(m)
        print('%-10s ep %2d | %-4s | %-15s | steps %4d | s end %6.0f | stop s %5.1f | ped gap %4.1f | creep %4.1f | '
              'v clear %3.1f | veh gap %5.1f | max off %.2f | %.0f s' % (
                name, ep + 1, m['segment'], m['end'], m['steps'], m['s_end'], m['stop_s'], m['ped_gap'], m['creep'],
                m['v_clear'], m['veh_gap'], m['max_off'], time.time() - t0), flush=True)
    finally:
      core.quit()
    for seg in sorted(set(m['segment'] for m in res)):
      r = [m for m in res if m['segment'] == seg]
      col = lambda k: np.array([m[k] for m in r], dtype=float)
      summary.append('%-10s %-4s | ok %2d / %2d | ped gap mean %4.1f min %4.1f | creep mean %4.1f max %4.1f | v clear max %3.1f | '
                     'max off mean %.2f max %.2f' % (
                       name, seg, sum(m['ok'] for m in r), len(r), np.nanmean(col('ped_gap')), np.nanmin(col('ped_gap')),
                       np.nanmean(col('creep')), np.nanmax(col('creep')), np.nanmax(col('v_clear')),
                       col('max_off').mean(), col('max_off').max()))
  print('\n' + '\n'.join(summary), flush=True)


if __name__ == '__main__':
  main()
