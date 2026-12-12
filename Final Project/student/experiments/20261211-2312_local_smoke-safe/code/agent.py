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
# VARIANT C (this folder, agent_camlidar/): front camera + 2D LiDAR + ego / route state.
# The image goes through a small CNN, the vector part (ego + LiDAR) is concatenated to the image features, then
# separate actor / critic heads. Same action, reward and PPO as the baseline A (agent/), so the difference
# between the two runs is the camera input and its CNN.
# VARIANT C-steer (this folder, agent_camlidar_steer/): variant C with ONE change, the action format, the same
# change as agent_steer/ makes to A: the network outputs [pedal, steering ANGLE] and act() returns a control dict.
# Why: with the steering rate, exploration noise adds up and the steering saturates at +-1; on A this change took
# the 50-update return from about -90 to about +120 (experiments 20261211-0348 vs 20261211-0449).
# Train / evaluate / submit this folder with:
#   python train_rl.py --agent agent_camlidar_steer ...      python evaluate.py --agent agent_camlidar_steer
#   python make_submission.py agent_camlidar_steer --name ... (the zip always contains it as agent/)

import math
import os

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

SENSORS = [
    # front camera above the windshield, looking 5 deg down -> sensors['camera']: (120, 160, 3) uint8 RGB
    {'name': 'camera', 'type': 'sensor.camera.rgb', 'x': 1.3, 'z': 2.3, 'pitch': -5,
     'attributes': {'image_size_x': 160, 'image_size_y': 120, 'fov': 90}},
    # the course's 2D LiDAR (mounted x 2.0 m, z 0.5 m) -> sensors['lidar']: (90,) ranges [m], -45..+45 deg, 200 = nothing
    {'name': 'lidar', 'type': 'lidar_2d'},
]
MODEL_FILE = 'model.pth'

LIDAR_MAX = 50.0            # [m] LiDAR ranges are clipped here
IMG_H, IMG_W = 60, 80       # camera at half resolution
VEC_DIM = 9 + 90            # ego (9) + LiDAR (90): the first VEC_DIM entries of the observation
IMG_DIM = IMG_H * IMG_W * 3


def make_obs(sensors):
    """Observation of the policy, variant C (14499) = [vector (99) | image (14400)]:
    ego information (9): speed, current steer, signed offset and heading error to the route,
                         heading change of the route 10..50 m ahead (5)   (same as the skeleton)
    2D LiDAR (90):       ranges -45..+45 deg, clipped to LIDAR_MAX and scaled to 0..1
    front camera (14400): the RGB image at half resolution (60 x 80 x 3), scaled to 0..1, flattened (HWC);
                         ActorCritic reshapes it back into an image for its CNN"""
    ego = np.array([
        sensors['speed'],
        sensors['steer'],
        sensors['route_offset'],
        sensors['route_heading_error'],
    ], dtype=np.float32)
    lidar = np.minimum(np.asarray(sensors['lidar'], dtype=np.float32), LIDAR_MAX) / LIDAR_MAX
    image = np.asarray(sensors['camera'], dtype=np.float32)[::2, ::2] / 255.0     # (60, 80, 3)
    return np.concatenate([ego, sensors['route_preview'], lidar, image.ravel()]).astype(np.float32)


OBS_DIM = VEC_DIM + IMG_DIM  # must match make_obs()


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


HIDDEN = 256            # width of the hidden layer of each head and of the image feature
LOG_STD_INIT = (-0.7, math.log(0.15))   # initial exploration std: pedal 0.5, steering angle 0.15 (same as agent_steer/)
PEDAL_INIT = 0.5        # initial mean pedal, same as A (0.3 is below CARLA's throttle threshold, see agent/agent.py)


def _init_linear(layer, gain):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    """CNN (shared by actor and critic) on the image + the vector part, then separate actor / critic heads.
    Sharing the CNN halves the image compute; the heads stay separate as in variant A."""

    def __init__(self, obs_dim=OBS_DIM, hidden=HIDDEN):
        super().__init__()
        assert obs_dim == OBS_DIM, 'this network expects the observation of make_obs() above'
        self.cnn = nn.Sequential(                                  # (3, 60, 80) -> (32, 6, 8)
            nn.Conv2d(3, 16, 5, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2), nn.ReLU(),
            nn.Flatten())
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, 3, IMG_H, IMG_W)).shape[1]
        self.img_fc = nn.Sequential(_init_linear(nn.Linear(n_flat, hidden), np.sqrt(2)), nn.ReLU())
        for m in self.cnn:
            if isinstance(m, nn.Conv2d):
                _init_linear(m, np.sqrt(2))
        feat = hidden + VEC_DIM
        self.actor = nn.Sequential(_init_linear(nn.Linear(feat, hidden), np.sqrt(2)), nn.Tanh(),
                                   _init_linear(nn.Linear(hidden, 2), 0.01))
        with torch.no_grad():
            self.actor[-1].bias[0] = math.atanh(PEDAL_INIT)         # tanh(bias) = PEDAL_INIT at the start
        self.critic = nn.Sequential(_init_linear(nn.Linear(feat, hidden), np.sqrt(2)), nn.Tanh(),
                                    _init_linear(nn.Linear(hidden, 1), 1.0))
        self.log_std = nn.Parameter(torch.tensor(LOG_STD_INIT, dtype=torch.float32))

    def features(self, x):
        vec = x[:, :VEC_DIM]
        img = x[:, VEC_DIM:].reshape(-1, IMG_H, IMG_W, 3).permute(0, 3, 1, 2)   # HWC flat -> (B, 3, H, W)
        return torch.cat([self.img_fc(self.cnn(img)), vec], dim=1)

    def pi(self, x):
        mean = torch.tanh(self.actor(self.features(x)))           # (batch, 2) in [-1, 1]
        std = self.log_std.clamp(-5.0, 1.0).exp().expand_as(mean)
        return Normal(mean, std)

    def v(self, x):
        return self.critic(self.features(x))                      # (batch, 1)


def save_checkpoint(net, obs_rms, path):
    torch.save({'model': net.state_dict(), 'obs_rms': obs_rms.state_dict()}, path)


ACTION_MODE = 'pedal_steer_angle'


def to_control(a):
    """Network output [pedal, steering angle] -> control dict (gym_carla/envs/actions.py). Used by act() and by
    train_rl.py, so training and evaluation use the same action format. Only scaling / clipping, no rules."""
    pedal = float(np.clip(a[0], -1.0, 1.0))
    return {'throttle': max(pedal, 0.0), 'brake': max(-pedal, 0.0), 'steer': float(np.clip(a[1], -1.0, 1.0))}


class Agent:
    """Used by the official evaluation. Change the inside freely, keep the method names.
      __init__  load every file from `folder` with os.path.join(folder, ...): only this folder is submitted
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
        pass

    def act(self, sensors):
        s = self.obs_rms.normalize(make_obs(sensors))
        with torch.no_grad():
            a = self.net.pi(torch.from_numpy(s).float().unsqueeze(0)).mean   # deterministic action
        return to_control(a[0].numpy())
