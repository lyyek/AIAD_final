# Your submission: this folder (agent/) with agent.py, your model file(s) and any helper modules
# (+ requirements.txt and check_result.json, written by make_submission.py right before you submit).
# The official evaluation (evaluate.py) imports this file and uses only:
#
#   SENSORS                    the sensors mounted on your car (optional, default: the front camera below)
#   Agent(folder)              load your model from `folder` (= this folder)
#   Agent.reset()              called at the start of every run
#   Agent.act(sensors)         -> action: [pedal, steering rate], each in [-1, 1]
#                                 or a control dict {'throttle', 'steer', 'brake', ...} (gym_carla/envs/actions.py)
#
# Keep these names. Everything else (sensors, algorithm, network, libraries, training code) is up to you:
# the PPO network below is only the starting point that matches train_rl.py.
#
# `sensors` is the dict built by CarlaEnv.sensors() (gym_carla/envs/carla_env.py): the ego's own state,
# the reference route and the data of every sensor in SENSORS (sensors[name]). make_obs() turns it into
# the observation of your policy; train_rl.py trains on make_obs(sensors) too, so training and evaluation
# see exactly the same observation.

#
# VARIANT A-steer (this folder): variant A (agent/) with ONE change, the action format.
# The network outputs [pedal, steering ANGLE] and act() returns a control dict {'throttle', 'steer', 'brake'}
# instead of [pedal, steering RATE]. Why: with the rate, exploration noise is integrated into the steering angle,
# which drifts to +-1 and the car circles or crashes after ~10 m (S1 test, 2026-12-11); angle noise does not add up.

import math
import os

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

# Sensors on your car: any CARLA sensor, any number, position and settings (gym_carla/envs/sensors.py lists the
# options and the data format of each type). Each entry appears as sensors[name] every step.
# train_rl.py / train_il.py / collect_data.py / evaluate.py read SENSORS from here. With your own training
# code, create the env with params['sensors'] = SENSORS so that training and evaluation use the same sensors.
SENSORS = [
    # the course's 2D LiDAR (mounted x 2.0 m, z 0.5 m) -> sensors['lidar']: (90,) ranges [m], -45..+45 deg, 200 = nothing
    {'name': 'lidar', 'type': 'lidar_2d'},
    # examples (uncomment / change as you like):
    # {'name': 'camera', 'type': 'sensor.camera.rgb', 'x': 1.3, 'z': 2.3, 'pitch': -5,
    #  'attributes': {'image_size_x': 160, 'image_size_y': 120, 'fov': 90}},       # (120, 160, 3) uint8 RGB
    # {'name': 'depth', 'type': 'sensor.camera.depth', 'x': 1.3, 'z': 2.3,
    #  'attributes': {'image_size_x': 160, 'image_size_y': 120}},                   # (120, 160) float32 distance [m]
    # {'name': 'semantic', 'type': 'sensor.camera.semantic_segmentation', 'x': 1.3, 'z': 2.3,
    #  'attributes': {'image_size_x': 160, 'image_size_y': 120}},                   # (120, 160) uint8 class id
    # {'name': 'lidar3d', 'type': 'sensor.lidar.ray_cast', 'z': 1.8,
    #  'attributes': {'channels': 32, 'range': 50, 'points_per_second': 200000}}, # (N, 4) x, y, z, intensity
    # {'name': 'rear_camera', 'type': 'sensor.camera.rgb', 'x': -2.0, 'z': 1.5, 'yaw': 180,
    #  'attributes': {'image_size_x': 160, 'image_size_y': 120}},                   # looking backward
]
MODEL_FILE = 'model.pth'


LIDAR_MAX = 50.0            # [m] LiDAR ranges are clipped here (farther obstacles do not matter for the next step)


def make_obs(sensors):
    """Observation of the policy (state space), variant A (99):
    ego information (9): speed, current steer, signed offset and heading error to the route,
                         heading change of the route 10..50 m ahead (5)   (same as the skeleton)
    2D LiDAR (90):       ranges -45..+45 deg, clipped to LIDAR_MAX and scaled to 0..1 (1 = nothing within 50 m)"""
    ego = np.array([
        sensors['speed'],
        sensors['steer'],
        sensors['route_offset'],
        sensors['route_heading_error'],
    ], dtype=np.float32)
    lidar = np.minimum(np.asarray(sensors['lidar'], dtype=np.float32), LIDAR_MAX) / LIDAR_MAX
    return np.concatenate([ego, sensors['route_preview'], lidar]).astype(np.float32)


OBS_DIM = 9 + 90            # must match make_obs()


class RunningMeanStd:
    """Running mean / std of observations (Welford), used to normalize the state."""
    def __init__(self, shape):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.mean.shape[0])
        batch_mean, batch_var, batch_count = x.mean(0), x.var(0), x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        self.mean = self.mean + delta * batch_count / tot
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / tot
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x):
        # variance floor: a feature that never changed in the data so far (e.g. a far LiDAR beam always at 200 m)
        # must not explode to +-10 the first time it changes
        return np.clip((x - self.mean) / np.sqrt(np.maximum(self.var, 1e-2)), -10, 10).astype(np.float32)

    def state_dict(self):
        return {'mean': self.mean, 'var': self.var, 'count': self.count}

    def load_state_dict(self, d):
        self.mean, self.var, self.count = d['mean'], d['var'], d['count']


HIDDEN = 256            # width of the two hidden layers of the actor and of the critic
LOG_STD_INIT = (-0.7, math.log(0.15))   # initial exploration std: pedal 0.5, steering angle 0.15
                        # (S1 test with throttle 0.6: angle noise 0.1 -> ~110 m, 0.3 -> 20-55 m before a crash)
PEDAL_INIT = 0.5        # initial mean pedal: with 0 the untrained policy brakes half of the time and barely moves.
                        # Measured in S1 (constant pedal, 2026-12-11): 0.3 -> 0.9 m/s (below CARLA's throttle
                        # threshold; the 0.3 run learned to stand still), 0.4 -> 4.4 m/s, 0.5 -> 15 m/s


def _mlp(in_dim, out_dim, hidden, out_gain):
    """2 hidden layers (tanh), orthogonal init (the usual PPO initialization)."""
    layers = [nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out_dim)]
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2) if layer is not layers[-1] else out_gain)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Baseline PPO network: separate MLPs for the actor and the critic on the normalized make_obs() vector.
    Actor: Gaussian policy, mean squashed by tanh into [-1, 1], state-independent std (learned log_std).
    Separate networks (no shared trunk) keep the value loss from disturbing the policy features."""

    def __init__(self, obs_dim=OBS_DIM, hidden=HIDDEN):
        super().__init__()
        self.actor = _mlp(obs_dim, 2, hidden, out_gain=0.01)    # small last layer: initial mean ~ its bias
        with torch.no_grad():
            self.actor[-1].bias[0] = math.atanh(PEDAL_INIT)        # tanh(bias) = PEDAL_INIT at the start
        self.critic = _mlp(obs_dim, 1, hidden, out_gain=1.0)
        self.log_std = nn.Parameter(torch.tensor(LOG_STD_INIT, dtype=torch.float32))

    def pi(self, x):
        mean = torch.tanh(self.actor(x))                          # (batch, 2) in [-1, 1]
        std = self.log_std.clamp(-5.0, 1.0).exp().expand_as(mean)
        return Normal(mean, std)

    def v(self, x):
        return self.critic(x)                                     # (batch, 1)


ACTION_MODE = 'pedal_steer_angle'


def to_control(a):
    """Network output [pedal, steering angle] -> control dict (gym_carla/envs/actions.py). Used by act() and by
    train_rl.py, so training and evaluation use the same action format. Only scaling / clipping, no rules."""
    pedal = float(np.clip(a[0], -1.0, 1.0))
    return {'throttle': max(pedal, 0.0), 'brake': max(-pedal, 0.0), 'steer': float(np.clip(a[1], -1.0, 1.0))}


def save_checkpoint(net, obs_rms, path):
    torch.save({'model': net.state_dict(), 'obs_rms': obs_rms.state_dict()}, path)


class Agent:
    """Used by the official evaluation. Change the inside freely, keep the method names.
    If you replace the skeleton (own network, Stable-Baselines3, ...):
      __init__  load every file from `folder` with os.path.join(folder, ...): only agent/ is submitted
      reset     clear what one run keeps (frame stack, RNN state ...)
      act       the policy decides; act() may only turn its output into an action (scaling, clipping,
                a table for discrete actions), no hand-written driving rules or controllers (PID ...)"""

    def __init__(self, folder):
        ckpt = torch.load(os.path.join(folder, MODEL_FILE), map_location='cpu', weights_only=False)
        self.net = ActorCritic()
        self.net.load_state_dict(ckpt['model'])
        self.net.eval()
        self.obs_rms = RunningMeanStd(OBS_DIM)
        self.obs_rms.load_state_dict(ckpt['obs_rms'])

    def reset(self):
        pass   # e.g. clear a frame stack / RNN state

    def act(self, sensors):
        s = self.obs_rms.normalize(make_obs(sensors))
        with torch.no_grad():
            a = self.net.pi(torch.from_numpy(s).float().unsqueeze(0)).mean   # deterministic action
        return to_control(a[0].numpy())
