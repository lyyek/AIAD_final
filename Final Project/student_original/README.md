# Final Project: End-to-End Driving in CARLA Town05

Train a neural network that drives a fixed 1,185 m urban + highway course in CARLA, through three scenarios,
directly from sensor input. This README is the reference for the project; the lecture slides give the summary.

**Contents**
1. [Quick Start](#1-quick-start)
2. [Course and Scenarios](#2-course-and-scenarios)
3. [Setup](#3-setup)
4. [Files in This Release](#4-files-in-this-release)
5. [Writing Your Agent](#5-writing-your-agent)
6. [Sensors](#6-sensors)
7. [Training](#7-training)
8. [Evaluation and Score](#8-evaluation-and-score)
9. [Submission](#9-submission)
10. [Rules](#10-rules)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Quick Start

```bash
pip install -r requirements.txt          # Python 3.12; run every command in this folder (the one with README.md)
# start the CARLA 0.9.16 server (CarlaUE4.exe on Windows, ./CarlaUE4.sh on Linux), then:
python train_rl.py --render 0            # train (fill in the TODOs first, see 7.1) -> agent/model.pth
python evaluate.py --render 1 --runs 1   # watch your agent with the live score
python evaluate.py                       # official score (mean of 3 runs)
python make_submission.py --name 20241234_GildongHong   # final check -> submission/20241234_GildongHong.zip
# upload submission/<student id>_<name>.zip
```

**Must follow**
- Submit only the `agent/` folder (`make_submission.py` zips it for you). All code and files your agent needs
  (model files, helper modules) must be inside it; do not import anything from outside `agent/`.
- Keep the names `Agent(folder)`, `Agent.reset()`, `Agent.act(sensors)` (and `SENSORS`, optional) in `agent/agent.py`.
- Use Python 3.12 and CARLA 0.9.16. Run the scripts from this release folder (they use `agent/`, `models/`, `data/`
  relative to it).
- Driving must be done by a trained neural network, and reinforcement learning must be part of it ([Rules](#10-rules)).
- Run `make_submission.py` right before you submit, get `READY TO SUBMIT` and upload the zip it writes.

---

## 2. Course and Scenarios

| | Position on the route | What happens |
|---|---|---|
| Start | 0 m | Urban avenue |
| **S1 Pedestrian crossing** | ~207 m | Pedestrians keep crossing and block the road. If you stop in front of the crosswalk, they clear the way. |
| Urban → highway | 240 – 545 m | Three intersections, a left turn onto the highway, curves |
| **S2 Slow traffic** | ~545 – 965 m | Slow cars (15–22 km/h) in all three highway lanes; they do not change lanes. |
| **S3 Static obstacles** | ~1,050 / 1,095 / 1,140 m | A broken-down car and cones block lanes 2 → 3 → 1 one after another. Change lanes to avoid each obstacle. |
| Goal | 1,185 m | |

All traffic lights are fixed to green and there is no other traffic besides the scenarios.
The course and scenarios are the same in every run.

---

## 3. Setup

**Required:** CARLA 0.9.16 and Python 3.12 (the grading uses them). Other packages and versions are up to you.

- **This release:** download it from KLMS and unzip it. Run every command in that folder (the one with this README).
- **CARLA:** the same installation as in the interim project (CARLA 0.9.16 server + its Python API). If it still
  works, only `pip install -r requirements.txt` below is new (a few packages the course needs).

```bash
pip install -r requirements.txt
```

`requirements.txt` is the recommended environment, tested by the TAs. For a GPU on Windows, first install the same
torch version with the command from https://pytorch.org.
You may use other versions or extra packages (Stable-Baselines3, OpenCV, ...): `make_submission.py` records the
packages your agent uses and the TAs install exactly those ([Submission](#9-submission)).
Installing an extra package can upgrade numpy to 2.x (the course is tested with numpy 1.26.4). To keep it, add the
pin to the same command: `pip install opencv-python "numpy==1.26.4"`.

Start the CARLA server before running any script:

```bash
CarlaUE4.exe                                   # Windows
./CarlaUE4.sh                                  # Linux
./CarlaUE4.sh -RenderOffScreen                 # Linux, no server window (faster)
```

Every script that connects to CARLA takes `--port` (default 2000). To run several servers, start them 1000 ports
apart, e.g. `./CarlaUE4.sh -carla-rpc-port=3000` and `python train_rl.py --port 3000`.

---

## 4. Files in This Release

| File | What it is | Change it? | Submit? |
|---|---|---|---|
| `agent/agent.py` | Your agent: sensors, observation, network, `act()` | **Yes** | **Yes** |
| `agent/requirements.txt` | Written by `make_submission.py`: packages your agent uses | Only to add a missing package ([9.1](#91-final-check)) | **Yes** |
| `agent/check_result.json` | Written by `make_submission.py`: the check record | No | **Yes** |
| `agent/training/` | **The code you trained with** (copies of your training scripts, see below) | **Yes** | **Yes** |
| `train_rl.py` | Reinforcement learning skeleton (PPO) | Yes, or write your own | Copy to `agent/training/` |
| `collect_data.py`, `train_il.py` | Imitation learning: drive with the keyboard, then train on it (optional) | Yes | Copy to `agent/training/` if used |
| `gym_carla/envs/training.py` | Training reward and termination (not used by the evaluation) | **Yes** | Copy to `agent/training/` |
| `gym_carla/envs/carla_env.py` | The environment: episode start, sensors dict, official evaluation | For training only | No |
| `evaluate.py` | Official evaluation | No | No |
| `make_submission.py`, `grading/` | Final check, same code as the TA grading | No | No |
| `gym_carla/course/`, `gym_carla/envs/sensors.py`, `actions.py`, `gym_carla/third_party/` | Course, scenarios, scoring, sensor and action handling | For training only | No |

"For training only": you may change it for training (e.g. a curriculum), but the grading always uses the original
release, and `make_submission.py` warns if these files differ (then check your score in an unmodified copy).
`training.py` is not part of the evaluation: change it freely.

---

## 5. Writing Your Agent

`evaluate.py` and the grading import `agent/agent.py` and use only these four names. Everything else is up to you.

| Name | When it is called | What it must do | If missing |
|---|---|---|---|
| `SENSORS` | Before `Agent()` is created | List of sensors on your car ([Sensors](#6-sensors)) | Default: one front RGB camera |
| `Agent(folder)` | Once (again after an error in a run) | Load your model from `folder` (= the agent folder). Limit: 600 s | 0 points |
| `Agent.reset()` | At the start of every run | Reset internal state (frame stack, RNN state, ...). Limit: 60 s | 0 points |
| `Agent.act(sensors)` | Every 0.1 s of simulation | Return an action (below). Limit: 60 s for the first call of a run, then 10 s per call | 0 points |

Minimal agent (the network class must be the same as in training):

```python
import os
import numpy as np
import torch
import torch.nn as nn

SENSORS = [{'name': 'lidar', 'type': 'lidar_2d'}]

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(92, 128), nn.ReLU(), nn.Linear(128, 2), nn.Tanh())

    def forward(self, x):
        return self.mlp(x)

class Agent:
    def __init__(self, folder):
        self.net = Net()
        self.net.load_state_dict(torch.load(os.path.join(folder, 'model.pth'), map_location='cpu'))
        self.net.eval()

    def reset(self):
        pass

    def act(self, sensors):
        obs = np.concatenate([[sensors['speed'], sensors['route_offset']], sensors['lidar'] / 200.0])
        with torch.no_grad():
            out = self.net(torch.as_tensor(obs, dtype=torch.float32)[None])[0]
        return out.numpy()          # [pedal, steering rate]
```

- Put every file your agent reads inside `agent/`. Recommended: load it with `os.path.join(folder, ...)`.
  The evaluation also finds files in `agent/` that you open with another path (`'model.pth'`, `'models\\m.pth'`,
  an absolute path of your PC, other upper / lower case) and `make_submission.py` lists them. This works for
  everything that opens files through Python (`open`, `torch.load`, `np.load`, `pickle`, PIL, Stable-Baselines3),
  but not for loaders written in C/C++ (`torch.jit.load`, onnxruntime, `cv2.imread`): use
  `os.path.join(folder, ...)` with those.
- Files and modules **outside** `agent/` cannot be used in `make_submission.py` and the grading, even if they
  exist on your PC: a model loaded with an absolute path to another folder, pretrained weights in a download
  cache, a folder added with `sys.path.append`, your own project installed with `pip install -e`. They are
  treated as missing. Installed packages and files your agent writes while it runs are not affected.
- Load models with `map_location='cpu'` (or check `torch.cuda.is_available()`): the grading GPU may differ from yours.
  On a PC without CUDA, a `torch.load()` without `map_location` of a model saved on a GPU is retried on the CPU
  and `make_submission.py` warns: the grading machine has a GPU, so there the same line loads it on the GPU.
- The four names only need to be reachable from `agent.py`; you may split your code into several files inside
  `agent/` (`from my_net import Net`).
- The skeleton `agent/agent.py` uses one front RGB camera. Its `make_obs()` (sensors → observation) gives 9 ego
  values (speed, steer, route offset and heading error, route curvature ahead) and the camera image at half
  resolution, flattened. It also contains an actor-critic network to complete, observation normalization and
  `save_checkpoint()`. It matches `train_rl.py` and `train_il.py`.

### The `sensors` dict

`act(sensors)` receives the dict built by `CarlaEnv.sensors()` in `gym_carla/envs/carla_env.py`: these keys, plus
one key per sensor in `SENSORS`.

| Key | Content |
|---|---|
| `speed`, `v_lat` | Ego speed along its heading and lateral speed [m/s] |
| `a_long`, `a_lat`, `yaw_rate` | Accelerations [m/s²], yaw rate [deg/s] |
| `steer`, `throttle`, `brake` | Current control command of the ego |
| `x`, `y`, `yaw` | Ego pose in the CARLA world frame [m, m, deg] |
| `route_heading_error` | Route direction − ego heading [deg] |
| `route_distance`, `route_offset` | Distance to the route [m], unsigned / signed (+ = ego right of the route) |
| `route_preview` | `(5,)` heading change of the route 10, 20, ..., 50 m ahead [deg] |
| `route_ahead` | `(10, 2)` route points 5–50 m ahead in the ego frame [m] (x forward, y right) |
| `route_s` | Progress along the course [m] (0 – 1,185) |
| `time` | Time since the start of the run [s] |
| `<name>` of each sensor | That sensor's data of this step ([Sensors](#6-sensors)) |

Other actors (pedestrians, cars, cones) are not in the dict: your agent must detect them with its sensors.

### Actions

`act()` returns one of two forms (`gym_carla/envs/actions.py`). You may design any action space (discrete,
target steering angle, ...) as long as `act()` converts it to one of these directly, without a controller
([Rules](#10-rules)).

| Form | Meaning |
|---|---|
| `[pedal, steering rate]` (default, used by the skeleton) | Two numbers in [−1, 1]. pedal > 0: throttle, < 0: brake. steering rate: change of the steering angle (rate 1 adds 1.555 per step to the steering angle, which is in [−1, 1]) |
| `{'throttle': 0..1, 'steer': -1..1, 'brake': 0..1, 'reverse': bool, 'hand_brake': bool}` | Direct vehicle control. Any subset of the keys; missing keys are 0 / False |

Values out of range are clipped. A NaN / inf value is used as 0 (dict form: 0 / False) and unknown dict keys are
ignored; `make_submission.py` warns about both. A wrong number of values or a value that is not a number is an
error: in `make_submission.py` and the grading the run ends there ([If your agent fails](#93-if-your-agent-fails));
`evaluate.py` stops with the error message.
`env.step()` in training accepts the same two forms.

---

## 6. Sensors

Sensors are free: type, number, mounting position, angle and settings. Declare them in `SENSORS` in
`agent/agent.py`. Training scripts, data collection, evaluation and grading all mount exactly this list.

```python
SENSORS = [
    {'name': 'camera', 'type': 'sensor.camera.rgb',                           # default: front camera
     'x': 1.3, 'z': 2.3, 'pitch': -5,                                         # above the windshield, 5° down
     'attributes': {'image_size_x': 160, 'image_size_y': 120, 'fov': 90}},
    {'name': 'lidar', 'type': 'lidar_2d'},                                    # 2D LiDAR of the course
    {'name': 'lidar3d', 'type': 'sensor.lidar.ray_cast', 'z': 1.8,
     'attributes': {'channels': 32, 'range': 50, 'points_per_second': 200000}},
]
# in act(sensors): sensors['camera'], sensors['lidar'], sensors['lidar3d']
```

| Field | Meaning | Default |
|---|---|---|
| `name` | Key in the `sensors` dict. Unique, and different from the keys in [the table above](#the-sensors-dict) | required |
| `type` | A CARLA sensor blueprint id, or `lidar_2d` | required |
| `x`, `y`, `z` | Mounting position on the car [m] (x forward, y right, z up) | 0 (`lidar_2d`: x 2.0, z 0.5) |
| `roll`, `pitch`, `yaw` | Mounting angle [°] (`yaw` 180 looks backward) | 0 |
| `attributes` | Blueprint attributes from the [CARLA sensor reference](https://carla.readthedocs.io/en/0.9.16/ref_sensors/) | CARLA defaults |

Data in `sensors[name]` every step:

| `type` | Data |
|---|---|
| `lidar_2d` | `(90,)` distances [m], −45° to +45° in 1° steps, 200 = nothing. One horizontal ray layer at 0.5 m, so the road ahead on an uphill slope looks like an obstacle |
| `sensor.camera.rgb` (and other image cameras) | `(H, W, 3)` uint8 RGB |
| `sensor.camera.depth` | `(H, W)` float32 distance [m] |
| `sensor.camera.semantic_segmentation` | `(H, W)` uint8 class id |
| `sensor.lidar.ray_cast` | `(N, 4)` float32 points (x, y, z, intensity) in sensor coordinates |
| `sensor.lidar.ray_cast_semantic` | `(N, 6)` float32 (x, y, z, cos angle, object id, class id) |
| `sensor.other.radar` | `(N, 4)` float32 (velocity, azimuth, altitude, depth) |
| `sensor.other.gnss` / `sensor.other.imu` | `(3,)` lat, lon, alt / `(7,)` accel xyz, gyro xyz, compass |
| Event sensors (`sensor.other.collision`, `lane_invasion`, ...) | List of this step's events (`[]` if none) |

The full list is at the top of `gym_carla/envs/sensors.py`.

- Data is always from the current step. Only sensors with a `sensor_tick` attribute are not waited for: they give
  their latest data, and `None` before the first measurement.
- A LiDAR without `rotation_frequency` is set to one full turn per simulator tick (0.05 s, 20 Hz).
- A wrong `SENSORS` entry (unknown type or attribute, a text where a number is expected) raises an error when the
  environment is created, with the list of valid names. In a submission this means 0 points.
- More sensors and higher resolution make training and evaluation slower. Any camera makes the server render
  frames, which is much slower.
- **Sensors must be mounted on the car.** A position far from the car (e.g. a camera high above it looking down) is
  not allowed; mounting positions are listed in the grading report.

---

## 7. Training

Any algorithm and library is allowed (the skeleton is only a starting point). Imitation learning may be used, but
the final model must include reinforcement learning ([Rules](#10-rules)).

### 7.1 Reinforcement learning (`train_rl.py`)

The PPO skeleton. Complete the TODOs first: the network in `agent/agent.py` (`ActorCritic.pi`, `ActorCritic.v`) and
the PPO update in `train_rl.py`. Design the observation in `make_obs()` (`OBS_DIM` must match its length) and the
reward in `get_reward()` of `gym_carla/envs/training.py`.

```bash
python train_rl.py                                # default: start segment mixed, pygame window
python train_rl.py --segment S1 --render 0        # start before S1 only, no window (faster)
python train_rl.py --pretrained agent/model.pth   # continue from a saved model (e.g. imitation learning)
```

| `--segment` | Episode starts | Episode ends |
|---|---|---|
| `full` | At the course start | At the goal |
| `S1` | At the course start | 270 m (after the S1 crosswalk) |
| `S2` | Before the highway curve | 965 m (after S2) |
| `S3` | ~80 m before the first obstacle | At the goal |
| `mix` (default) | A random one of the above for every episode | |

- The best model (mean of the last 10 episode returns) is saved to `agent/model.pth`, others to `models/`.
  With `--pretrained`, a copy of the starting model is kept as `models/pretrained_start.pth`.
  Every new run of `train_rl.py` starts its "best" from zero, so it **overwrites `agent/model.pth`** (and
  `models/ppo_*.pth`) at its first update: copy a model you want to keep before you start training again.
- In training, a collision ends the episode (in evaluation the run continues). Change `is_terminal()` in
  `gym_carla/envs/training.py` if you want.
- `--render 0` opens no pygame window. With cameras (the default) the server must still render images, so a
  setup without cameras (e.g. only `lidar_2d`) trains several times faster.

### 7.2 Imitation learning (optional: `collect_data.py`, `train_il.py`)

Drive the course yourself and record data:

```bash
python collect_data.py                    # full course
python collect_data.py --segment S1       # start before a scenario (S1 | S2 | S3 | full)
```

| Key | Action |
|---|---|
| ↑ / ↓ | Throttle / brake |
| ← / → | Steer |
| 1 / 2 | Practice (not saved) / record (every step saved) |
| R | Restart the episode |
| ESC | Quit |

Every episode is saved as `data/<date>/episode_<n>.npz` with `obs` (`make_obs()` output), `action`
(`[pedal, steering rate]`), `reward`, `done`, `end_reason` and `sensor_<key>` (all base values and `lidar_2d` data).
Other sensors (cameras, 3D LiDAR, ...) are saved per step in `episode_<n>/<step>.npz`.
With the default camera this is about 50 KB per step (about 190 MB for the full course).

Then complete the loss (`compute_loss`) in `train_il.py` and train:

```bash
python train_il.py --data data                   # train on the saved obs -> agent/model.pth
python train_il.py --data data --rebuild-obs 1   # after changing make_obs(): rebuild obs from the saved sensors
python train_rl.py --pretrained agent/model.pth  # then continue with reinforcement learning
```

If you change `SENSORS` itself, record the data again.

### 7.3 Your own training code

Your training code can be anything; submit a copy of it in `agent/training/` ([Submit](#92-submit)). Only the
inference in `agent/` must match it:
**the same sensors, the same observation preprocessing and the same action format** in training and in `act()`.
Create the environment with your `SENSORS` so that training sees the same sensors as the evaluation:

```python
import gym
import gym_carla  # noqa: F401  (registers carla-v0)
from evaluate import load_agent_module

A = load_agent_module('agent')
env = gym.make('carla-v0', params={'mode': 'train', 'segment': 'mix', 'render': False, 'port': 2000,
                                   'sensors': A.SENSORS,   # same sensors as the evaluation
                                   'obs_fn': None},        # None: reset()/step() return the sensors dict
               disable_env_checker=True)
sensors = env.reset()
sensors, reward, done, info = env.step([0.3, 0.0])        # gym 0.25 API
env.unwrapped.quit()                                       # always quit: it restores the server settings
```

- Pass `'obs_fn': A.make_obs` to get your observation vector instead of the dict.
- With `obs_fn`, `env.observation_space` is set at the first `reset()`. Libraries that read it when they are created
  (e.g. Stable-Baselines3, which also needs a gymnasium wrapper) must be created after one `reset()`.
- For reward and termination you may use any simulator information (e.g. `env.s` progress, collisions in `training.py`): it is
  used only in training. The policy input must come from the sensors.

---

## 8. Evaluation and Score

```bash
python evaluate.py                                   # official evaluation: 3 runs, no window (faster)
python evaluate.py --render 1                        # pygame window with the live score (real speed)
python evaluate.py --render 1 --runs 1 --real-time 0 # one run, as fast as possible
python evaluate.py --agent other_folder              # another agent folder
```

The window shows the score if the run ended now, collisions, lane departures, progress, the stuck timer and recent
events (pedestrians clearing, S2 reached, obstacles passed, ...). The final result is printed in the terminal.

```
Driving Score = RC × IP                                                  (0 – 100, mean of 3 runs)
RC = sections passed / 3 × 100
IP = 1 / (1 + 1.0·pedestrian + 0.7·vehicle + 0.6·static collisions + 0.05·lane departures)
```

- **Sections:** ① start → 240 m (S1), ② 240 → 965 m (S2), ③ 965 m → goal (S3). A section counts when you pass its end
  (not the same as the training starts of `--segment`).
- **Collisions:** the run continues; each collision is counted. Touching the same object again within 5 s or 5 m
  counts once. Being hit while standing still does not count. The broken-down car in S3 counts as static.
- **Lane departure:** the car center is outside the lanes of its driving direction (opposite lane, shoulder,
  sidewalk). It counts once after 1 s outside, then once more every 3 s while still outside (30 s outside ≈ 10
  departures). Back inside for 1 s ends it. Changing lanes is fine.
- **A run ends** at the goal, after 600 s, after 60 s without 5 m of progress, or 30 m away from the route; also
  when your agent fails ([If your agent fails](#93-if-your-agent-fails)), with the score reached until then.

| Example | Score |
|---|---|
| All scenarios handled, goal, no infractions | 100 |
| Goal, 1 lane departure (1–3 s outside) | 95.2 |
| Goal, 12 s outside the lanes (4 departures) | 83.3 |
| Stopped before S3 | 66.7 |
| Goal, 1 cone hit | 62.5 |
| Goal, 1 pedestrian hit | 50.0 |
| Stopped before S2 | 33.3 |

Scenarios are not scored separately; they are built so that you cannot pass them without handling them (driving
through the crosswalk hits pedestrians, detours over sidewalks or shoulders are blocked).

**Grading:**

| Part | Weight | How |
|---|---|---|
| Driving performance | 80% | Scores are given differentially according to the ranking of the Driving Score in the TA grading (mean of 3 runs). Higher Driving Score → higher score. |
| Novelty | 20% | New ideas in your design, described in the report ([Submission](#92-submit)): what you changed, why, and its effect compared with your baseline. |

Novelty can be in the sensors / observation, action, reward, network, training (curriculum, ...) or the RL
algorithm. Examples: supervised learning combined with RL (imitation pre-training, auxiliary losses, learned
detectors or predictors), new observation features, a new reward design or action representation, a new network
architecture, improvements to the RL algorithm. It must follow the [Rules](#10-rules): RL stays the core of the
policy.

---

## 9. Submission

### 9.1 Final check

Use `evaluate.py` while developing. **Right before you submit, run once** (CARLA server running), with your
student id and name:

```bash
python make_submission.py --name 20241234_GildongHong                  # checks agent/ (3 runs) and zips it
python make_submission.py path/to/agent --name 20241234_GildongHong    # another agent folder
```

It is the same code as the TA grading (`grading/runner.py`):
1. Copies **only `agent/`** to an empty folder: files outside `agent/` do not exist for your agent, and reading a
   file or importing a module outside it (even if it exists on your PC) fails as in the grading.
2. Runs your agent in a separate process with the time limits (loading 600 s; `reset()` and the first `act()` of
   a run 60 s; every later `act()` 10 s) and checks every action ([If your agent fails](#93-if-your-agent-fails)).
3. Drives the full course 3 times with your `SENSORS` and prints the Driving Score.
4. Writes `agent/requirements.txt`: the packages your agent used, with your versions. The TAs install exactly these
   with pip on Linux (so they must be pip packages that exist for Linux). To add a package by hand, write it below
   the last line of the file.
5. Writes `agent/check_result.json`: the result, the scores and a fingerprint of your `agent/` files.
6. Writes the submission zip **`submission/<name>.zip`** (next to `make_submission.py`): the `agent/` folder
   exactly as checked. Without `--name` it is called `studentid_name.zip`: rename it before you upload it.

It also warns about common problems: imports from outside `agent/`, absolute paths in your code, a Python other
than 3.12, modified evaluation files in your copy of the release, runs so slow that the grading may hit the
3-hour limit, and files your agent opened with a path that does not exist when grading but were found in
`agent/` (they work, but `os.path.join(folder, ...)` is safer).

- `RESULT: READY TO SUBMIT` and `Submit this file: submission/<name>.zip` → upload that file (read any warnings).
- `RESULT: PROBLEM (agent_error)` → `reset()` / `act()` failed in a run: that run only gets the score reached until
  the error. The zip is written anyway, but fix it and run the check again.
- `RESULT: PROBLEM (load_error)` → your agent cannot be loaded: submitted like this, it gets 0 points. No zip is
  written (an old one with the same name is deleted).
- `RESULT: PROBLEM (env_error)` → the check could not be finished, usually because the CARLA server is not running
  or stopped responding (see the message above it). Restart the server and run the check again. No zip is written.
- `RESULT: PROBLEM (changed)` → files in `agent/` changed while the check was running (e.g. `train_rl.py` still
  saving `agent/model.pth`). Stop it and run the check again. No zip is written.
- `RESULT: PROBLEM - no agent.py in ...` → run it from the release folder, or give the agent folder:
  `python make_submission.py path/to/agent --name ...`.
- Your agent's output (prints, tracebacks) is in `make_submission.log`.

### 9.2 Submit

Upload `submission/<student id>_<name>.zip`, e.g. `submission/20241234_GildongHong.zip`, written by
`make_submission.py`. It contains the `agent/` folder itself (without `__pycache__`):

```
20241234_GildongHong.zip
└── agent/
    ├── agent.py
    ├── model.pth            (your model files)
    ├── ...                  (your helper modules)
    ├── training/            (the code you trained with)
    ├── requirements.txt
    └── check_result.json
```

- **Training code:** copy all the code you used for training into **`agent/training/`**: your `train_rl.py` (or
  your own trainer), your reward and termination (`gym_carla/envs/training.py`), `train_il.py` / `collect_data.py`
  if you used imitation learning, and any other script or config you wrote (other changed `gym_carla/` files
  too). Code only: no data, logs or checkpoints. It is not run when grading: the TAs read it to see how your
  model was trained (RL is required), and they may ask you to run it. `make_submission.py` skips it in its
  checks (it may import `gym_carla`, ...) and warns if it is empty.
- Everything else in `agent/` is what your agent needs at evaluation time: no training data, logs or old
  checkpoints.
- **If you change anything in `agent/` after the check, run the check again** (it writes the zip again).
  If `check_result.json` is missing, or the grading fails because of a file changed after the check, regrading
  requests are not accepted.
- The TAs grade every submission with the same code and publish the results. The official score is the TA's;
  it may differ slightly from yours.
- The whole grading of one submission is limited to 3 hours. Keep `act()` well under 0.5 s on average.

**Report:** upload a report with the zip (via KLMS): **`<student id>_<name>_report.pdf`**, e.g.
`20241234_GildongHong_report.pdf` (PDF, not inside `agent/`). It describes:
- your method: sensors, observation, action, reward, network, RL algorithm (and imitation learning, if used);
- your novelty (20% of the grade, [Grading](#8-evaluation-and-score)): what you changed, why, and its effect
  compared with your baseline (e.g. Driving Score or learning-curve comparison). Without a novelty, describe the
  method only.

### 9.3 If your agent fails

| What happens | Result |
|---|---|
| The agent cannot be loaded: a file or module outside `agent/`, any other error in `agent.py` or `Agent(folder)`, invalid `SENSORS`, loading over 600 s | **0 points** |
| An error in `reset()` / `act()`, an invalid action (wrong number of values, not a number), `reset()` or the first `act()` of a run over 60 s, a later `act()` over 10 s | That run ends at that moment with the score reached so far (RC of the sections passed × IP so far). The next run starts with a new `Agent(folder)` |
| The agent process crashes without a Python error (e.g. segmentation fault) | Loading or that run is repeated once; if it crashes again, it ends as above |
| NaN / inf in an action, unknown keys in the control dict | The value is used as 0 / the key is ignored; the run continues (`make_submission.py` warns) |
| A model saved on a GPU, loaded with `torch.load()` without `map_location` on a machine without CUDA | Loaded again on the CPU (`make_submission.py` warns: use `map_location='cpu'`) |

The errors are recorded in the grading results, with the traceback.

---

## 10. Rules

**End-to-end driving:** the action must be produced by a trained neural network from the sensor input.

| Allowed | Not allowed |
|---|---|
| Any algorithm, network and library (Stable-Baselines3, ...) | Hand-written driving rules, e.g. "brake if the LiDAR distance < 12 m" (choosing or overriding actions with conditions on sensor values) |
| Imitation learning, if the final model also uses reinforcement learning | Driving with a rule-based controller (PID, pure pursuit, Stanley, MPC, ...), fully or partially, e.g. following a trajectory predicted by the network with a controller |
| Rule-based controllers **only for collecting training data** | Feeding the output of a rule-based controller into the policy as an input, or mixing it into the action |
| | Simulator information as policy input: positions or speeds of other actors read from CARLA (`import carla` in the agent), values from `gym_carla/course/` |
| Preprocessing: selecting / normalizing sensor values, resizing images, frame stacking | Sensors not mounted on the car |
| Converting the network output to an action (target steering angle → `steer`, discrete action index → value), clipping | |
| Any change to `gym_carla/` for training (reward, termination, curriculum) | |

Submitted code is analysed automatically and reviewed by the TAs. Rule-based driving leads to a deduction or
0 points.

---

## 11. Troubleshooting

| Problem | What to do |
|---|---|
| Script waits forever or `time-out` connecting | Start the CARLA server first; use the same `--port` as the server |
| Server is frozen / wrong camera colors | Restart the server. Actors left by a crashed run are removed automatically at the next start |
| Server stays very slow or frozen after a script crashed | The script could not restore the server settings: restart the server |
| `FileNotFoundError: outside the agent folder` in `make_submission.py` but not in `evaluate.py` | Your agent reads a file outside `agent/` (absolute path, download cache): copy it into `agent/` and load it with `os.path.join(folder, ...)` |
| `ModuleNotFoundError` in `make_submission.py` but not in `evaluate.py` | Your agent imports something from outside `agent/` (e.g. `train_rl.py`, a folder added to `sys.path`): copy it into `agent/` |
| `FileNotFoundError` for the model | The file is not inside `agent/`, or it is loaded by C/C++ code (`torch.jit.load`, ...): use `os.path.join(folder, ...)` |
| Model saved on GPU fails to load | `torch.load(..., map_location='cpu')` |
| Score in a training copy differs from `make_submission.py` | Your training copy has modified evaluation files; check in a clean copy |
| Training is slow | `--render 0`, fewer / smaller cameras; one server per GPU, several servers on different ports |
