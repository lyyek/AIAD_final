#!/usr/bin/env python
# Data collection for imitation learning with a RULE-BASED EXPERT driver (no keyboard needed).
#
# Course rule (README section 10): "Rule-based controllers only for collecting training data" are allowed.
# This file is such a controller. It reads the simulator (positions of pedestrians / vehicles, the map) and is
# used ONLY here, to drive the car while the sensors and the expert's action are recorded. Nothing of it is
# imported by any agent folder; the submitted policy is a network that sees the sensors dict only.
#
# The expert (class Expert below):
#   steering   pure pursuit towards a target line = the centre of a planned lane (LANE_PLAN: which lane at which
#              route position, e.g. around the three S3 closures), lane changes blended over LANE_CHANGE_LENGTH
#   speed      v = min(cruise, slower in curves, GAP_GAIN x (gap - STOP_GAP)): the gap is the distance to the
#              nearest pedestrian on the road (S1) or vehicle in the planned lane (S2) -> stops in front of the
#              crosswalk until the road is empty, follows slow traffic at a distance
#   Every output is a function of the CURRENT state only (no timers, no memory), so the same expert can label
#   any state, also states the learner drove into (DAgger), and a memoryless network can imitate it.
#
# Modes:
#   python collect_expert.py --check-eval 1                    # expert alone in the OFFICIAL evaluation (its score)
#   python collect_expert.py --agent agent_csteer_s --episodes 30 --noise 0.7 --out data/expert
#       expert drives; in a share (--noise) of the episodes its executed action is disturbed in short bursts
#       while the recorded label stays the undisturbed expert action (DART): the data then contains recoveries
#   python collect_expert.py --agent agent_csteer_s --policy experiments/<IL ID>/model.pth --beta 0.3 --episodes 20
#       DAgger: the learner drives (the expert takes over for a share --beta of the time), every state is
#       labelled with the expert action; add the new folder to the training data and train again
#       (--learner-std 0.2,0.05 adds the exploration noise of PPO to the learner's action)
#   --cruise 9.0 (any mode): faster expert. Default 7.0 m/s. Above ~7 m/s the ego reaches the S2 car of its lane
#       before that car is removed and follows it with the gap rule. Use the same value for every data folder of
#       one model and for train_rl.py --speed-cap.
#
# Output (same layout as collect_data.py, read by train_il.py --rebuild-obs 1):
#   <out>/<date>/episode_<n>.npz
#       sensor_<key>   every entry of the sensors dict, stacked over the steps (camera as uint8 (T, H, W, 3))
#       action (T, 2)  expert label [pedal, 0]          steer (T,)   expert label: steering angle [-1, 1]
#       executed (T, 2) what was really applied [pedal, steering angle] (label + noise, or the learner's action)
#       driver (T,)    0 expert, 1 expert + noise burst, 2 learner
#       speed, reward, done, end_reason, segment

import os
import math
import time
import argparse
import datetime

import gym
import gym_carla  # noqa: F401  (registers carla-v0)
import numpy as np

from evaluate import load_agent_module
from gym_carla.course import config as C
from gym_carla.course import events
from gym_carla.course.geometry import same_direction_lanes
from gym_carla.envs.sensors import validate_specs

# ---- expert parameters --------------------------------------------------------------------------
# (from route s [m], lane index counted from the left or 0 = the route's own lane, length of the change [m])
#   0      the car is spawned in lane 2 of the 2-lane avenue
#   20     -> lane 1 (the route's lane; the left turn at 310-345 m leaves from it and ends in lane 1 of the highway)
#          Lane 1 is kept on the highway: at ~7 m/s the S2 car of this lane (20 km/h, spawned 125 m ahead) is
#          removed at 950 m before the ego reaches it ("pass through a free lane"), and the first two S3 closures
#          (lane 2 at 1050-1062 m, lane 3 at 1095-1107 m) are in other lanes. The route's own line changes lanes
#          twice on the way (341 m, 765 m); the expert does not follow those jumps.
#   1100   -> lane 2: lane 1 is closed at 1140-1152 m (the change is over by 1115 m); lane 2 until the goal
LANE_PLAN = [(0.0, 2, 0.0), (20.0, 1, 30.0), (1100.0, 2, 30.0)]

V_CRUISE = 7.0          # [m/s] (--cruise overrides it)
V_CURVE = 4.5           # [m/s] in the sharpest turn
CURVE_PREVIEW = 15      # [m] heading change of the target line over this distance decides the curve speed
WHEELBASE = 2.85        # [m] Lincoln MKZ
MAX_STEER_RAD = math.radians(70.0)   # steer = 1.0
GAP_GAIN = 0.5          # [1/s] speed per metre of gap beyond STOP_GAP
STOP_GAP = 6.0          # [m] gap at standstill (front bumper to the obstacle)
STOP_BAND = 0.6         # [m] below STOP_GAP + STOP_BAND the target speed is 0 (full stop, S1 needs < 0.1 m/s for 1 s)
EGO_FRONT = 2.4         # [m] centre to front bumper
VEHICLE_HALF = 2.4      # [m] centre to rear bumper of the car ahead
LANE_HALF = 1.8         # [m] a vehicle this close to the target line is in the planned lane


def smoothstep(x):
  x = min(max(x, 0.0), 1.0)
  return x * x * (3.0 - 2.0 * x)


def build_target_line(geom):
  """Target line of the expert: (line (N, 2) world x / y, route s of every point (N,)). Points ~1 m apart."""
  wps = [geom.map.get_waypoint(t.location) for t in geom.transforms]

  def centre(i, lane):
    if lane == 0:
      loc = wps[i].transform.location
    else:
      lanes = same_direction_lanes(wps[i])
      loc = lanes[min(lane, len(lanes)) - 1].transform.location
    return np.array([loc.x, loc.y])

  pts, ss = [], []
  for i, s in enumerate(geom.s):
    k = max(n for n, (s0, _, length) in enumerate(LANE_PLAN) if s0 - length / 2 <= s or n == 0)
    s0, lane, length = LANE_PLAN[k]
    p = centre(i, lane)
    if length > 0 and k > 0 and s < s0 + length / 2:          # inside the lane change into this plan entry
      w = smoothstep((s - (s0 - length / 2)) / length)
      p = (1.0 - w) * centre(i, LANE_PLAN[k - 1][1]) + w * p
    if pts and np.hypot(*(p - pts[-1])) < 0.3:                # repeated route point (the two route legs meet)
      continue
    pts.append(p)
    ss.append(s)
  pts, ss = np.array(pts), np.array(ss)
  # resample at 1 m of the line's own length (the route has a few longer hops), so an index step is a metre
  arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
  u = np.arange(0.0, arc[-1], 1.0)
  return np.stack([np.interp(u, arc, pts[:, 0]), np.interp(u, arc, pts[:, 1])], axis=1), np.interp(u, arc, ss)


class Expert(object):
  """Rule-based driver for data collection only (see the top of this file)."""

  def __init__(self, core):
    self.core = core
    self.geom = core.geom
    self.line, self.line_s = build_target_line(self.geom)
    d = np.diff(self.line, axis=0)
    self.heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    self.heading = np.append(self.heading, self.heading[-1])
    self.road_x = C.S1['road_x']
    self.cw_y = C.S1['crosswalk_y']
    self.info = {}

  def _index(self, loc, s):
    """Index of the target-line point closest to the car (searched around the route position)."""
    i0 = int(np.clip(np.searchsorted(self.line_s, s), 0, len(self.line) - 1))
    lo, hi = max(i0 - 10, 0), min(i0 + 11, len(self.line))
    d2 = (self.line[lo:hi, 0] - loc.x) ** 2 + (self.line[lo:hi, 1] - loc.y) ** 2
    return lo + int(np.argmin(d2))

  def _gap(self, loc, s, hint):
    """Distance [m] from the front bumper to the nearest pedestrian on the road / vehicle in the planned lane."""
    core, gap, kind = self.core, float('inf'), ''
    for a in core.world.get_actors():
      t = a.type_id
      if t.startswith('walker.'):
        p = a.get_location()
        if not (self.road_x[0] - 0.3 < p.x < self.road_x[1] + 0.3 and self.cw_y[0] - 3.0 < p.y < self.cw_y[1] + 3.0):
          continue                                        # on a sidewalk: not in the way
        if abs(p.x - loc.x) > 80 or abs(p.y - loc.y) > 80:
          continue
        g = self.geom.project(p, hint)[0] - (s + EGO_FRONT) - 0.4
      elif t.startswith('vehicle.') and a.id != core.ego.id:
        p = a.get_location()
        if abs(p.x - loc.x) > 80 or abs(p.y - loc.y) > 80:
          continue
        s_a = self.geom.project(p, hint)[0]
        if s_a <= s:
          continue
        q = self.line[int(np.clip(np.searchsorted(self.line_s, s_a), 0, len(self.line) - 1))]
        if math.hypot(p.x - q[0], p.y - q[1]) > LANE_HALF:
          continue                                        # in another lane than the planned one
        g = s_a - s - EGO_FRONT - VEHICLE_HALF
      else:
        continue
      if g > -8.0 and g < gap:                            # (behind the car after passing: ignored)
        gap, kind = max(g, 0.0), t.split('.')[0]
    return gap, kind

  def act(self):
    """-> (pedal, steering angle), both in [-1, 1], for the current simulator state."""
    core = self.core
    tf = core.ego.get_transform()
    loc = tf.location
    vel = core.ego.get_velocity()
    yaw = math.radians(tf.rotation.yaw)
    fx, fy = math.cos(yaw), math.sin(yaw)
    v = vel.x * fx + vel.y * fy
    s, hint, _ = self.geom.project(loc, core.hint)
    i = self._index(loc, s)

    # steering: pure pursuit to a point on the target line (lookahead grows with the speed)
    look = float(np.clip(3.0 + 0.7 * max(v, 0.0), 4.0, 9.0))
    j = min(i + int(round(look)), len(self.line) - 1)
    dx, dy = self.line[j, 0] - loc.x, self.line[j, 1] - loc.y
    x_fwd, y_right = dx * fx + dy * fy, -dx * fy + dy * fx
    dist = max(math.hypot(x_fwd, y_right), 1e-3)
    alpha = math.atan2(y_right, x_fwd)
    steer = float(np.clip(math.atan2(2.0 * WHEELBASE * math.sin(alpha), dist) / MAX_STEER_RAD, -1.0, 1.0))

    # speed: cruise, slower in curves, and the gap rule
    k = min(i + CURVE_PREVIEW, len(self.heading) - 1)
    bend = abs(math.degrees(self.heading[k] - self.heading[i]))
    v_des = float(np.clip(V_CRUISE - 0.12 * max(bend - 5.0, 0.0), V_CURVE, V_CRUISE))
    gap, kind = self._gap(loc, s, hint)
    if gap < STOP_GAP + STOP_BAND:
      v_des = 0.0
    else:
      v_des = min(v_des, GAP_GAIN * (gap - STOP_GAP))

    err = v_des - v
    if v_des <= 0.0:
      pedal = -1.0 if v > 2.0 else -0.6                  # brake and hold
    elif err >= 0.0:
      pedal = min(0.38 + 0.25 * err, 0.75)
    else:
      pedal = max(0.38 + 0.5 * err, -1.0)
    h = self.heading[min(i, len(self.heading) - 1)]              # lateral distance to the target line
    offset = abs(-(loc.x - self.line[i, 0]) * math.sin(h) + (loc.y - self.line[i, 1]) * math.cos(h))
    self.info = {'gap': gap, 'gap_kind': kind, 'v_des': v_des, 'v': v, 'line_offset': offset, 's': s}
    return float(pedal), steer


class NoiseBursts(object):
  """DART-style disturbance: short bursts added to the EXECUTED action (the label stays clean):
  steering offsets (65 %), pedal offsets (25 %) and stops on a free road (10 %)."""

  def __init__(self, rng, p_start=0.03):
    self.rng, self.p_start = rng, p_start
    self.left, self.d = 0, (0.0, 0.0)

  def __call__(self, safe):
    if self.left > 0:
      self.left -= 1
      return self.d if safe else (0.0, self.d[1])
    if self.rng.random() < self.p_start:
      self.left = int(self.rng.integers(3, 9))
      kind = self.rng.random()
      if kind < 0.65:
        self.d = (0.0, float(self.rng.choice([-1, 1]) * self.rng.uniform(0.04, 0.15)))     # steering
      elif kind < 0.9:
        self.d = (float(self.rng.uniform(-0.6, 0.35)), 0.0)                              # pedal
      else:
        # full brake down to (almost) a standstill on a free road; the label stays "drive". Without these the
        # only standing samples are at the crosswalk (label: brake), and a network can learn "standing ->
        # keep braking" from its own speed input instead of looking at the pedestrians.
        self.left = int(self.rng.integers(12, 35))
        self.d = (-2.0, 0.0)
    return 0.0, 0.0


class Learner(object):
  """The network of an agent folder, driving with its mean action (for DAgger)."""

  def __init__(self, module, path):
    import torch
    self.torch, self.A = torch, module
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    self.net = module.ActorCritic(module.OBS_DIM)
    self.net.load_state_dict(ckpt['model'])
    self.net.eval()
    self.rms = module.RunningMeanStd(module.OBS_DIM)
    self.rms.load_state_dict(ckpt['obs_rms'])
    if getattr(module, 'ACTION_MODE', '') != 'pedal_steer_angle':
      raise RuntimeError('--policy needs an agent with ACTION_MODE pedal_steer_angle')

  def act(self, sensors):
    s = self.rms.normalize(self.A.make_obs(sensors))
    with self.torch.no_grad():
      a = self.net.pi(self.torch.from_numpy(s).float().unsqueeze(0)).mean[0].numpy()
    return float(np.clip(a[0], -1, 1)), float(np.clip(a[1], -1, 1))


def control(pedal, steer):
  return {'throttle': max(pedal, 0.0), 'brake': max(-pedal, 0.0), 'steer': steer}


class Recorder(object):
  def __init__(self, out_dir):
    self.out_dir, self.n = out_dir, 0
    self.clear()

  def clear(self):
    self.sensors, self.rows = {}, {k: [] for k in ('action', 'steer', 'executed', 'driver', 'speed', 'reward', 'done')}

  def add(self, sensors, label, executed, driver):
    for k, v in sensors.items():
      if v is None or isinstance(v, list):               # event sensors: not recorded
        continue
      v = np.asarray(v)
      self.sensors.setdefault('sensor_' + k, []).append(v if v.dtype == np.uint8 else v.astype(np.float32))
    self.rows['action'].append(np.array([label[0], 0.0], dtype=np.float32))
    self.rows['steer'].append(np.float32(label[1]))
    self.rows['executed'].append(np.array(executed, dtype=np.float32))
    self.rows['driver'].append(np.int8(driver))
    self.rows['speed'].append(np.float32(sensors['speed']))

  def result(self, reward, done):
    self.rows['reward'].append(np.float32(reward))
    self.rows['done'].append(bool(done))

  def save(self, end_reason, segment):
    n = len(self.rows['done'])
    if n == 0:
      self.clear()
      return None
    os.makedirs(self.out_dir, exist_ok=True)
    path = os.path.join(self.out_dir, 'episode_%03d.npz' % self.n)
    np.savez_compressed(path, end_reason=end_reason, segment=segment,
                        **{k: np.array(v[:n]) for k, v in self.rows.items()},
                        **{k: np.array(v[:n]) for k, v in self.sensors.items()})
    self.n += 1
    self.clear()
    return path


def check_eval(args, specs):
  """The expert alone in the official evaluation: its Driving Score (should be 100)."""
  from evaluate import make_eval_env, print_run
  env = make_eval_env(specs, False, False, args.port)
  core = env.unwrapped
  try:
    for n in range(args.check_eval):
      env.reset()
      expert, done, t0 = Expert(core), False, time.time()
      log = []
      while not done:
        pedal, steer = expert.act()
        if core.time_step % 50 == 0:
          log.append('t %5.1f s %6.1f v %4.1f v_des %4.1f gap %5.1f %s off %.2f' % (
            core.time_step * core.dt, expert.info['s'], expert.info['v'], expert.info['v_des'],
            min(expert.info['gap'], 999.0), expert.info['gap_kind'], expert.info['line_offset']))
        _, _, done, info = env.step(control(pedal, steer))
      print_run(n + 1, info['score'])
      print('      wall time %.0f s, events: %s' % (time.time() - t0, ', '.join(
        e['kind'] for e in events.EVENTS if not e['kind'].startswith('s1_walker'))))
      if args.verbose:
        print('\n'.join('      ' + line for line in log))
  finally:
    core.quit()


def main():
  global V_CRUISE
  parser = argparse.ArgumentParser()
  parser.add_argument('--agent', default='agent_camlidar_steer', help='agent folder whose SENSORS are recorded')
  parser.add_argument('--episodes', type=int, default=10)
  parser.add_argument('--mix', default='full:0.4,S1:0.2,S2:0.2,S3:0.2', help='start segments and their shares')
  parser.add_argument('--noise', type=float, default=0.7, help='share of the expert episodes with noise bursts')
  parser.add_argument('--policy', default=None, help='DAgger: checkpoint of the learner that drives')
  parser.add_argument('--beta', type=float, default=0.3, help='DAgger: share of the time the expert drives')
  parser.add_argument('--learner-std', default=None, help='DAgger: Gaussian noise "pedal,steer" added to the learner\'s '
                      'action (e.g. 0.2,0.05 = the initial PPO exploration): states PPO fine-tuning will visit')
  parser.add_argument('--out', default=os.path.join('data', 'expert'))
  parser.add_argument('--port', type=int, default=2000)
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--check-eval', type=int, default=0, help='N: only run the expert N times in the official evaluation')
  parser.add_argument('--verbose', type=int, default=0)
  parser.add_argument('--cruise', type=float, default=V_CRUISE, help='cruise speed of the expert [m/s]')
  args = parser.parse_args()
  V_CRUISE = args.cruise

  A = load_agent_module(args.agent)
  specs = validate_specs(getattr(A, 'SENSORS', None))
  if args.check_eval:
    check_eval(args, specs)
    return

  mix = {k: float(v) for k, v in (item.split(':') for item in args.mix.split(','))}
  rng = np.random.default_rng(args.seed)
  env = gym.make('carla-v0', params={'port': args.port, 'render': False, 'sensors': specs, 'segment': 'mix',
                                     'mix': mix, 'mode': 'train', 'obs_fn': None, 'seed': args.seed},
                 disable_env_checker=True)
  core = env.unwrapped
  learner = Learner(A, args.policy) if args.policy else None
  learner_std = [float(x) for x in args.learner_std.split(',')] if args.learner_std else None
  out_dir = os.path.join(args.out, datetime.datetime.today().strftime('%Y_%m_%d_%H_%M_%S'))
  recorder = Recorder(out_dir)
  print('agent %s | sensors %s | out %s | cruise %.1f m/s | %s' % (
        args.agent, ', '.join(s['name'] for s in specs), out_dir, V_CRUISE,
        ('DAgger: learner %s, beta %.2f, learner std %s' % (args.policy, args.beta, learner_std)) if learner
        else 'expert, noise share %.2f' % args.noise))
  total, t_start = 0, time.time()
  try:
    for ep in range(args.episodes):
      sensors = env.reset()
      expert = Expert(core)
      noisy = learner is None and rng.random() < args.noise
      bursts = NoiseBursts(rng)
      done, expert_drives, max_off, n_learner = False, True, 0.0, 0
      while not done:
        label = expert.act()
        inf = expert.info
        driver, executed = 0, label
        if learner is not None:
          if core.time_step % 20 == 0:                    # who drives the next 2 s
            expert_drives = rng.random() < args.beta
          if not expert_drives:
            driver, executed = 2, learner.act(sensors)
            if learner_std is not None:                   # the exploration noise PPO will add to this policy
              executed = tuple(float(np.clip(m + rng.normal(0.0, sd), -1, 1)) for m, sd in zip(executed, learner_std))
            n_learner += 1
        elif noisy:
          dp, ds = bursts(safe=inf['gap'] > 15.0 and inf['v_des'] > 0.0)
          if dp or ds:
            driver = 1
            executed = (float(np.clip(label[0] + dp, -1, 1)), float(np.clip(label[1] + ds, -1, 1)))
        recorder.add(sensors, label, executed, driver)
        sensors, reward, done, info = env.step(control(*executed))
        recorder.result(reward, done)
        max_off = max(max_off, inf['line_offset'])
      steps = len(recorder.rows['done'])
      total += steps
      recorder.save(info['end_reason'], info['segment'])
      print('episode %3d | %-4s | %-15s | steps %4d | route %6.0f m | max offset %.2f m | %s | total %d steps, %.0f s' % (
        ep + 1, info['segment'], info['end_reason'], steps, info['s'], max_off,
        ('learner %d%%' % round(100.0 * n_learner / max(steps, 1))) if learner else ('noise' if noisy else 'clean'),
        total, time.time() - t_start), flush=True)
  except KeyboardInterrupt:
    pass
  finally:
    core.quit()


if __name__ == '__main__':
  main()
