#!/usr/bin/env python
# Official evaluation (Do not change this file: the TAs grade every submission with the same code).
#
# Loads your agent from agent/ (agent.py: SENSORS, Agent(folder), reset(), act(sensors)) and drives
# the full course 3 times. Each run gets the course Driving Score (0~100, gym_carla/course/scoring.py);
# the final score is the mean of the 3 runs. Collisions are counted and the run continues; a run ends
# at the goal, after 600 s, after 60 s without route progress, or 30 m away from the route.
#
# usage:
#   python evaluate.py                          # official evaluation, no window (faster)
#   python evaluate.py --render 1               # watch it with the live score panel (real speed)
#   python evaluate.py --render 1 --runs 1 --real-time 0
#   python evaluate.py --agent path/to/agent    # another agent folder

import os
import sys
import time
import argparse
import importlib.util

import numpy as np

import gym
import gym_carla  # noqa: F401  (registers carla-v0)
from gym_carla.course import config as C
from gym_carla.course import scoring
from gym_carla.envs import actions

RUNS = 3


def load_agent_module(folder):
    """Import <folder>/agent.py (the folder is put on sys.path, so it can import its own helper modules)."""
    folder = os.path.abspath(folder)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    spec = importlib.util.spec_from_file_location('agent', os.path.join(folder, 'agent.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules['agent'] = module
    spec.loader.exec_module(module)
    return module


# ---- live score panel (only with --render 1) ----------------------------------------------------
GREEN, YELLOW, RED, GREY, WHITE = (120, 255, 120), (255, 220, 90), (255, 110, 110), (180, 180, 180), (255, 255, 255)
EVENT_TEXT = {
  's1_stop_detected': ('S1: stopped in front of the crosswalk', GREEN),
  's1_clear': ('S1: pedestrians cleared the road', GREEN),
  's1_ego_entered_after_clear': ('S1: crossed after the road was clear', GREEN),
  's1_entered_before_clear': ('S1: went before the road was clear', YELLOW),
  's1_no_stop': ('S1: did NOT stop for the pedestrians', RED),
  's2_engaged': ('S2: reached the slow traffic', WHITE),
  's2_done': ('S2: passed', GREEN),
  's3_closure_passed': ('S3: obstacle passed', GREEN),
  'lane_departure': ('LANE DEPARTURE', RED),
  'stalled': ('no progress for 60 s', RED),
}
CHECKPOINTS = [(C.EVAL['checkpoints'][0], 'end of section 1 (after S1)'),
               (C.EVAL['checkpoints'][1], 'end of section 2 (after S2)'),
               (None, 'goal (after S3)')]


def panel_lines(core, sc, log, final=None):
  now = core.time_step * core.dt
  c = sc['counts']
  lines = []
  if final:
    lines += [('FINAL  Driving Score  %6.2f' % sc['driving_score'], GREEN if sc['driving_score'] >= 99.99 else YELLOW),
              ('end: %s' % final, WHITE), '']
  else:
    lines += [('Driving Score (if it ended now)  %6.2f' % sc['driving_score'], WHITE)]
  lines += [
    'RC  %6.2f   sections %d / 3' % (sc['route_completion'], sc['sections']),
    'IP  %6.4f' % sc['infraction_penalty'],
    ('collisions  pedestrian %d  vehicle %d  static %d' % (c['pedestrian'], c['vehicle'], c['static']),
     RED if c['pedestrian'] + c['vehicle'] + c['static'] else WHITE),
    ('lane departures  %d' % c['lane'], RED if c['lane'] else WHITE),
    '',
    'route  %4.0f / %.0f m' % (core.s, core.route_length),
  ]
  if not final:
    cp, name = CHECKPOINTS[min(sc['sections'], 2)]
    lines.append('next: %s%s' % (name, '' if cp is None else ' at %.0f m' % cp))
    idle = now - core.stall_anchor[1]
    lines.append(('time  %5.1f / %.0f s' % (now, C.EVAL['time_limit']), WHITE))
    if idle >= 10:
      lines.append(('no progress for %.0f s (ends at %.0f s)' % (idle, C.EVAL['stall_seconds']), YELLOW))
  lines += ['', ('events', GREY)]
  lines += [('%5.1f s  %s' % (t, text), color) for t, text, color in log[-10:]]
  return lines


# ---- evaluation ---------------------------------------------------------------------------------
def run_once(env, agent, render, fix=None):
  """One full-course run -> score dict. fix (dict) gets the action fixes of this run: 'nan_steps' (steps with a
  NaN / inf value replaced by 0) and 'ignored_keys' (unknown keys of a control dict); also in the score dict."""
  core = env.unwrapped
  fix = {} if fix is None else fix
  fix.update(nan_steps=0, ignored_keys=[])
  sensors = env.reset()
  agent.reset()
  log, last_hits, done = [], 0, False
  while not done:
    raw = agent.act(sensors)             # [pedal, steering rate] or a control dict (gym_carla/envs/actions.py)
    notes = dict(getattr(agent, '_grading_notes', None) or {})     # set by the grading's agent process
    action = actions.normalize(raw, notes)
    fix['nan_steps'] += bool(notes.get('nonfinite'))
    fix['ignored_keys'] += [k for k in notes.get('unknown', []) if k not in fix['ignored_keys']]
    sensors, _, done, info = env.step(action)
    if render:
      now = core.time_step * core.dt
      sc = scoring.current_score(core.scenario)
      for kind in info['events']:
        if kind in EVENT_TEXT:
          log.append((now,) + EVENT_TEXT[kind])
      for hit in sc['collisions'][last_hits:]:
        log.append((now, 'COLLISION  %s' % hit, RED))
      last_hits = len(sc['collisions'])
      core.hud_panel = panel_lines(core, sc, log)

  result = dict(info['score'], **fix)
  if render:
    core.hud_panel = panel_lines(core, result, log, final=info['end_reason'])
    t_end = time.time() + 3.0                      # keep the final result on screen for 3 s
    while time.time() < t_end:
      core._render_frame()
      time.sleep(0.05)
  return result


def make_eval_env(sensors=None, render=False, real_time=False, port=2000, host='localhost'):
  """sensors: SENSORS of the agent (None = the default front camera)."""
  params = {'host': host, 'port': port, 'mode': 'eval', 'render': render, 'real_time': render and real_time,
            'sensors': sensors, 'obs_fn': None}
  return gym.make('carla-v0', params=params, disable_env_checker=True)


def print_run(n, sc):
  c = sc['counts']
  print('Run {} | Driving Score {:6.2f} | RC {:6.2f} | IP {:.4f} | pedestrian {} vehicle {} static {} lane {} '
        '| {} ({:.0f} s)'.format(n, sc['driving_score'], sc['route_completion'], sc['infraction_penalty'],
                                 c['pedestrian'], c['vehicle'], c['static'], c['lane'],
                                 sc['end_reason'], sc['duration_s']), flush=True)
  for hit in sc['collisions']:
    print('      collision  {}'.format(hit), flush=True)
  if sc.get('agent_error'):
    print('      agent error (run ended here, score so far counted): {}'.format(sc['agent_error']), flush=True)
  if sc.get('nan_steps'):
    print('      warning: act() returned NaN / inf in {} steps (used as 0)'.format(sc['nan_steps']), flush=True)
  if sc.get('ignored_keys'):
    print('      warning: unknown action keys ignored: {}'.format(', '.join(sc['ignored_keys'])), flush=True)


def evaluate(agent_dir='agent', runs=RUNS, render=False, real_time=True, port=2000, host='localhost'):
  """Run the official evaluation and return the list of per-run score dicts."""
  from grading import paths, torch_cpu
  paths.install(agent_dir)       # like the grading: files opened with a wrong path are looked up in agent/
  torch_cpu.install()            # and a model saved on a GPU loads without CUDA
  module = load_agent_module(agent_dir)
  env = make_eval_env(getattr(module, 'SENSORS', None), render, real_time, port, host)
  results = []
  try:
    agent = module.Agent(os.path.abspath(agent_dir))
    for n in range(runs):
      sc = run_once(env, agent, render)
      results.append(sc)
      print_run(n + 1, sc)
  finally:
    env.unwrapped.quit()
  return results


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--agent', default='agent', help='agent folder (with agent.py)')
  parser.add_argument('--runs', type=int, default=RUNS)
  parser.add_argument('--render', type=int, default=0, help='1: pygame window with the live score')
  parser.add_argument('--real-time', type=int, default=1, help='with --render 1: 1 real speed, 0 as fast as possible')
  parser.add_argument('--port', type=int, default=2000)
  args = parser.parse_args()

  results = evaluate(args.agent, args.runs, bool(args.render), bool(args.real_time), args.port)
  if results:
    print('----------------------------------------')
    print('Mean Driving Score ({} runs): {:.2f}'.format(len(results), np.mean([r['driving_score'] for r in results])))
    print('----------------------------------------')
  from grading import paths, torch_cpu
  for used, found in paths.fixes():
    print('note: your agent opened "%s", found as agent/%s (os.path.join(folder, ...) is safer)' % (used, found))
  for f in torch_cpu.fixes():
    print("note: %s holds CUDA tensors and was loaded with map_location='cpu' (no CUDA here)" % f)


if __name__ == '__main__':
  main()
