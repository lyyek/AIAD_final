#!/usr/bin/env python
# Data collection for imitation learning (keyboard driving).
#
# Drive the course yourself with the keyboard. The env is the same as in training / evaluation
# (gym_carla, scenarios S1~S3 active). Every step records the sensors dict (CarlaEnv.sensors()) and the
# observation make_obs(sensors) of agent/agent.py. If you change make_obs later, rebuild the observations
# from the saved sensors instead of driving again.
#
# usage:
#   python collect_data.py                        # full course
#   python collect_data.py --segment S1           # start in front of a scenario (S1 | S2 | S3 | full)
#   python collect_data.py --agent agent_camlidar_steer   # record the SENSORS / make_obs() of another agent folder
#                                                 # (camera + lidar_2d: the data also serves lidar-only agents
#                                                 #  through train_il.py --rebuild-obs 1)
#
# keys (pygame window):
#   UP: throttle   DOWN: brake   LEFT / RIGHT: steer
#   1: manual driving (practice, nothing is saved)
#   2: collecting data (every step is recorded)
#   R: restart the episode        ESC: quit
#
# output (one file per episode, written when the episode ends / you restart / switch to 1 / quit):
#   data/<date>/episode_<n>.npz
#       obs     (T, obs_dim)  make_obs(sensors) before the action
#       sensor_<key>          the ego state / route entries of the sensors dict and the lidar_2d sensors,
#                             e.g. sensor_speed (T,), sensor_route_ahead (T, 10, 2), sensor_lidar (T, 90)
#       action  (T, 2)        env action [pedal, steering rate]  (what env.step() takes)
#       steer   (T,)          resulting steering angle command [-1, 1]
#       speed   (T,)          speed [m/s]
#       reward  (T,)          reward from gym_carla/envs/training.py
#       done    (T,)          True on the last step of a finished episode
#       end_reason            'goal', 'collision', 'too_slow', ... or '' if you stopped recording
#   data/<date>/episode_<n>/<t>.npz   every other sensor of SENSORS at step t (cameras, 3D LiDARs, ...),
#                                     one array per sensor name (see train_il.py load_step())

import os
import argparse
import datetime

import gym
import gym_carla  # noqa: F401  (registers carla-v0)
import numpy as np
import pygame
from pygame.locals import K_ESCAPE, K_UP, K_DOWN, K_LEFT, K_RIGHT, K_r, K_1, K_2

from evaluate import load_agent_module
from gym_carla.envs.sensors import validate_specs


def _agent_dir():
  """--agent is read before everything else: its SENSORS and make_obs() decide what is recorded."""
  p = argparse.ArgumentParser(add_help=False)
  p.add_argument('--agent', default='agent')
  return p.parse_known_args()[0].agent


AGENT_DIR = _agent_dir()
A = load_agent_module(AGENT_DIR)   # SENSORS and make_obs() of <agent>/agent.py

STEER_GAIN = 1.555      # the env turns an action of 1 into a steering change of 1.555 (carla_env.py)


class KeyboardControl(object):
  """Arrow keys -> pedal and steering.

  The control is updated with a per-frame rule meant for 60 fps. The env steps at 10 Hz, so update()
  applies the per-frame rule 6 times per env step.
  """
  FRAMES_PER_STEP = 6
  FRAME_MS = 1000.0 / 60.0

  def __init__(self):
    self.throttle = 0.0
    self.brake = 0.0
    self._steer_cache = 0.0
    self.steer = 0.0

  def _parse_vehicle_keys(self, keys, milliseconds):
    if keys[K_UP]:
      self.throttle = min(self.throttle + 0.01, 1.00)
    else:
      self.throttle = 0.0

    if keys[K_DOWN]:
      self.brake = min(self.brake + 0.2, 1)
    else:
      self.brake = 0

    steer_increment = 5e-4 * milliseconds
    if keys[K_LEFT]:
      if self._steer_cache > 0:
        self._steer_cache = 0
      else:
        self._steer_cache -= steer_increment
    elif keys[K_RIGHT]:
      if self._steer_cache < 0:
        self._steer_cache = 0
      else:
        self._steer_cache += steer_increment
    else:
      self._steer_cache = 0.0
    self._steer_cache = min(0.7, max(-0.7, self._steer_cache))
    self.steer = round(self._steer_cache, 1)

  def update(self, keys):
    for _ in range(self.FRAMES_PER_STEP):
      self._parse_vehicle_keys(keys, self.FRAME_MS)
    return self.throttle - self.brake, self.steer


class Recorder(object):
  def __init__(self, out_dir, specs):
    self.out_dir = out_dir
    # sensors saved per step in episode_<n>/<t>.npz (large or variable size); the rest is stacked in episode_<n>.npz
    self.per_step = {s['name'] for s in specs if s['type'] != 'lidar_2d'}
    self.n_episode = 0
    self.clear()

  def step_dir(self):
    return os.path.join(self.out_dir, 'episode_%03d' % self.n_episode)

  def clear(self):
    self.rows = {k: [] for k in ('obs', 'action', 'steer', 'speed', 'reward', 'done')}
    self.sensor_rows = {}

  def __len__(self):
    return len(self.rows['obs'])

  def add(self, obs, sensors, action, steer, speed):
    big = {}
    for k, v in sensors.items():
      if k in self.per_step:
        big[k] = v if isinstance(v, np.ndarray) else np.array(v, dtype=object)   # events (list) / None
      else:
        self.sensor_rows.setdefault('sensor_' + k, []).append(np.asarray(v, dtype=np.float32))
    if big:
      os.makedirs(self.step_dir(), exist_ok=True)
      np.savez_compressed(os.path.join(self.step_dir(), '%06d.npz' % len(self)), **big)
    self.rows['obs'].append(np.asarray(obs, dtype=np.float32))
    self.rows['action'].append(np.asarray(action, dtype=np.float32))
    self.rows['steer'].append(steer)
    self.rows['speed'].append(speed)

  def result(self, reward, done):
    self.rows['reward'].append(reward)
    self.rows['done'].append(done)

  def save(self, end_reason=''):
    n = len(self.rows['done'])          # Ctrl+C inside env.step(): drop the step without reward / done
    for t in range(n, len(self)):
      p = os.path.join(self.step_dir(), '%06d.npz' % t)
      if os.path.exists(p):
        os.remove(p)
    for rows in list(self.rows.values()) + list(self.sensor_rows.values()):
      del rows[n:]
    if len(self) == 0:
      self.clear()
      return
    os.makedirs(self.out_dir, exist_ok=True)
    path = os.path.join(self.out_dir, 'episode_%03d.npz' % self.n_episode)
    np.savez_compressed(path, end_reason=end_reason, **{k: np.array(v) for k, v in self.rows.items()},
                        **{k: np.array(v) for k, v in self.sensor_rows.items()})
    print('saved %d steps -> %s  (%s)' % (len(self), path, end_reason or 'stopped'))
    self.n_episode += 1
    self.clear()


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--segment', default='full', help='full | S1 | S2 | S3')
  parser.add_argument('--port', type=int, default=2000)
  parser.add_argument('--out', default='data')
  parser.add_argument('--agent', default='agent', help='agent folder whose SENSORS / make_obs() are recorded')
  args = parser.parse_args()
  print('agent: %s | sensors: %s' % (AGENT_DIR, ', '.join(s['name'] for s in getattr(A, 'SENSORS', []) or [])))

  specs = validate_specs(getattr(A, 'SENSORS', None))
  env = gym.make('carla-v0', params={'port': args.port, 'render': True, 'real_time': True, 'sensors': specs,
                                     'segment': args.segment, 'mode': 'train', 'obs_fn': A.make_obs},
                 disable_env_checker=True)
  core = env.unwrapped
  out_dir = os.path.join(args.out, datetime.datetime.today().strftime('%Y_%m_%d_%H_%M_%S'))
  recorder = Recorder(out_dir, specs)    # all sensors of SENSORS (needed by train_il.py --rebuild-obs)
  controller = KeyboardControl()
  mode = 1
  print('1: manual driving   2: collecting data   R: restart   ESC: quit')

  try:
    obs = env.reset()
    while True:
      restart = False
      for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYUP and event.key == K_ESCAPE):
          raise KeyboardInterrupt
        if event.type == pygame.KEYUP:
          if event.key == K_1 and mode == 2:
            recorder.save()
            mode = 1
          elif event.key == K_2:
            mode = 2
          elif event.key == K_r:
            restart = True
      if restart:
        recorder.save()
        obs = env.reset()
        continue

      pedal, target_steer = controller.update(pygame.key.get_pressed())
      current_steer = core.ego.get_control().steer
      action = np.array([pedal, np.clip((target_steer - current_steer) / STEER_GAIN, -1.0, 1.0)], dtype=np.float32)
      if mode == 2:
        v = core.ego.get_velocity()
        recorder.add(obs, core.last_sensors, action, float(np.clip(current_steer + action[1] * STEER_GAIN, -1, 1)),
                     float(np.sqrt(v.x**2 + v.y**2 + v.z**2)))

      obs, reward, done, info = env.step(action)
      if mode == 2:
        recorder.result(reward, done)
      pygame.display.set_caption('[%s] segment %s | route %.0f m | recorded %d steps' % (
        'COLLECTING' if mode == 2 else 'manual driving', info['segment'], info['s'], len(recorder)))

      if done:
        print('episode end: %s at %.0f m' % (info['end_reason'], info['s']))
        if mode == 2:
          recorder.save(info['end_reason'])
        obs = env.reset()
  except KeyboardInterrupt:
    pass
  finally:
    recorder.save()
    env.unwrapped.quit()


if __name__ == '__main__':
  main()
