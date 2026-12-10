# AX.50021 / MO.50102 Final Project Instructions

- Date: 2026.11.24
- Teaching Assistants:
  - Seokjun Lee (seokjunlee@kaist.ac.kr)
  - Siewoo Kim (siewoo.kim@kaist.ac.kr)
  - Woongchan Byun (woongchan.byun@kaist.ac.kr)

> Source: `Final_Project_Instructions.pptx` (11 slides). Slide numbers are retained for reference. Original English text is preserved, with Markdown formatting and a textual transcription of the route diagram. Embedded videos and decorative images are not included.

## 2. Project Overview

- Goal: train an end-to-end driving agent with RL that drives a fixed route in Town05 and handles three scenarios without collision.
- Environment: CARLA 0.9.16, Python 3.12 (required for grading).
- Imitation learning is allowed, but RL is required in the final model.
- Submit your `agent/` folder (agent, model and training code) and a report.
- Grading: 80% Driving Score ranking + 20% novelty (report).

Original slide video caption: Example run of the whole route (4x speed).

## 3. Route Overview

- Total length ~1,185 m, split into 3 sections.
- Section 1 (0–240 m): downtown avenue, 2 junctions, S1.
- Section 2 (240–965 m): 3 junctions, left turn onto the highway, curve, S2.
- Section 3 (965–1,185 m): junction, S3, goal.
- Same route and scenarios every run; traffic lights green; no other traffic.

### Route diagram (transcribed from the figure on slide 3)

Here, `s` denotes distance along the route, as shown in the figure.

| Route landmark | Distance (s) |
| --- | --- |
| START | 0 m |
| S1 Pedestrian crossing | ≈ 207 m |
| End of Section 1 | 240 m |
| Highway entry (left turn) | ≈ 342 m |
| S2 Slow traffic in all 3 lanes | ≈ 545–965 m |
| End of Section 2 | 965 m |
| S3 Static obstacles | ≈ 1,050 / 1,095 / 1,140 m |
| GOAL | ≈ 1,185 m |

## 4. Scenarios

### S1 — Pedestrian crossing

- Pedestrians keep crossing the road.
- Stop before the crosswalk and go when the road is clear.

### S2 — Slow traffic

- Slow cars drive in every highway lane.
- Follow them, or pass through a free lane.

### S3 — Static obstacles

- Cones and a broken-down car block the lanes one after another.
- Change lanes to avoid them.

Speaker notes: Video playback speed: S1 2x, S2 4x, S3 1x.

## 5. Your Agent and Sensors

`agent/agent.py`: the interface used by evaluation and grading.

| Name | Called | If missing |
| --- | --- | --- |
| `SENSORS` | before `Agent()` is created | default front camera |
| `Agent(folder)` | once, load your model (≤ 600 s) | 0 points |
| `reset()` | start of every run (≤ 60 s) | 0 points |
| `act(sensors)` | every 0.1 s (1st ≤ 60 s, then ≤ 10 s) | 0 points |

### `act(sensors)` returns one of

- `[pedal, steering rate]`, both in [−1, 1] (as in the interim project).
- `{'throttle', 'steer', 'brake', 'reverse', 'hand_brake'}`: CARLA vehicle control.
- Your own action design (discrete, target steering angle, ...) is allowed: convert it to one of these in `act()`, the same as in training.

### `sensors` dict

- Ego state, reference route (offset, heading error, points ahead, progress).
- One entry per sensor in `SENSORS`: `sensors[name]`.
- No information on other vehicles or pedestrians: detect them with your sensors.

### `SENSORS`: list of sensors on your car

```python
SENSORS = [   # default: one front camera
  {'name': 'camera',
   'type': 'sensor.camera.rgb',
   'x': 1.3, 'z': 2.3, 'pitch': -5,
   'attributes': {'image_size_x': 160,
                  'image_size_y': 120}},
  {'name': 'lidar', 'type': 'lidar_2d'},  # extra
]
# act(): sensors['camera']  (120, 160, 3) RGB
#        sensors['lidar']   (90,) ranges [m]
```

- Any CARLA sensor type and number (camera, LiDAR, radar, ...).
- Sensors must be mounted on the car (e.g. no camera high above the car looking down).

## 6. Rules

### End-to-end

- End-to-end: the action must come from a trained neural network, directly from the sensor input.
- Not allowed: hand-written driving rules (e.g. "brake if LiDAR < 12 m"), driving with a rule-based controller (PID, pure pursuit, Stanley, MPC), fully or partially (e.g. a predicted trajectory followed by a controller).
- Not allowed: feeding the output of a rule-based controller into the policy as an input, or mixing it into the action.
- A rule-based controller is allowed only for collecting training data.
- Rule-based driving → penalty or 0 points.

### Reinforcement learning

- Reinforcement learning: the final model must include RL.
- External libraries (e.g. Stable-Baselines3) and imitation learning are allowed.

### Input: the `sensors` dict only

- Pedestrians, cars and cones must be detected with your sensors.
- Not allowed: simulator information as input (`import carla` in the agent, `gym_carla/course/` values).

## 7. Evaluation: Driving Score

**Driving Score = RC × IP** (0–100, mean of 3 `evaluate.py` runs).

### RC (Route Completion)

**RC = sections passed / 3 × 100**

- Section ① 0–240 m (S1)
- Section ② 240–965 m (S2)
- Section ③ 965 m–goal (S3)
- A section counts only when its end is passed → RC = 0, 33.3, 66.7 or 100.

Run ends at:

- Goal.
- 600 s.
- < 5 m progress in 60 s.
- > 30 m off the route.
- An agent error (score so far).

### IP (Infraction Penalty)

**IP = 1 / (1 + Σ weight × count)**

| Infraction | Weight | Counted when |
| --- | ---: | --- |
| Pedestrian collision | 1.0 | hit a pedestrian |
| Vehicle collision | 0.7 | hit a car (S2) |
| Static collision | 0.6 | cones, broken-down car, walls, poles |
| Lane departure | 0.05 | center outside own lanes: 1 after 1 s, +1 every 3 s |

Driving continues after a collision; same object within 5 s / 5 m = once.

### Examples

| Example | RC | IP | Driving Score |
| --- | ---: | --- | ---: |
| Finished, no infraction | 100 | 1 | 100 |
| Finished, 1 cone hit | 100 | 1 / (1 + 0.6) = 0.625 | 62.5 |
| Finished, 1 pedestrian hit | 100 | 1 / (1 + 1.0) = 0.5 | 50.0 |
| Stuck before S3 (sections ① ② passed) | 66.7 | 1 | 66.7 |

## 8. Grading

### (80%) Driving Performance

Scores are given by the ranking of your Driving Score in the TA grading (mean of 3 runs): higher Driving Score → higher score.

### (20%) Novelty

- Try new ideas in your design: sensors / observation, action, reward, network, training (curriculum, ...) or the RL algorithm.
- Describe it in the report (p. 11): what you changed, why, and its effect compared with your baseline (e.g. Driving Score or learning-curve comparison).
- Examples: supervised learning combined with RL (imitation pre-training, auxiliary losses, learned detectors / predictors), new observation features, new reward design or action representation, new network architecture, improvements to the RL algorithm.
- Your novelty must follow the Rules (p. 6): RL stays the core of the policy.

## 9. Code Instructions

### Setup

- Download the release from KLMS and unzip it. Run every command in that folder.
- CARLA 0.9.16 (the same installation as in the interim project), Python 3.12, then:

```bash
pip install -r requirements.txt
```

- Full reference (setup, sensors, training, scoring, troubleshooting): `README.md` in the release.

### Skeleton code (fill in the TODOs)

- `agent/agent.py`: the network (`ActorCritic`: actor `pi`, critic `v`). `make_obs()` (observation) is optional; `Agent` and `act()` are already complete.
- `train_rl.py`: PPO update. Saves `agent/model.pth` when the training return improves.
- `gym_carla/envs/training.py`: reward (`get_reward`) and training termination (`is_terminal`). Training only: change it freely (submit a copy in `agent/training/`); the evaluation never uses it.
- Beyond the TODOs, change anything for training (algorithm, network, reward, curriculum, ...). The evaluation uses only your `agent/` folder with the original release code.

### How to run (start the CARLA server first)

Training:

```bash
python train_rl.py --segment mix --render 0
```

Segment options: `full`, `S1`, `S2`, `S3`, `mix`.

Evaluation (official score, 3 runs):

```bash
python evaluate.py
```

Live score window (`--render 1 --runs 1`):

```bash
python evaluate.py --render 1 --runs 1
```

Final check (writes the zip to submit):

```bash
python make_submission.py --name studentid_name
```

Optional IL: `collect_data.py` (keyboard driving) → `train_il.py` (TODO: the loss) → `train_rl.py --pretrained`.

## 10. Preparing Your Submission

Submit the zip written by `make_submission.py`: `submission/studentid_name.zip` (p. 11).

```text
submission/studentid_name.zip
└── agent/
    ├── agent.py           # required
    ├── model.pth          # your model file(s)
    ├── my_net.py, ...     # your modules
    ├── training/          # the code you trained with
    ├── requirements.txt   # by make_submission.py
    └── check_result.json  # by make_submission.py
```

1. Put everything your agent needs in `agent/`: model files and the code for the network and preprocessing.
2. Copy all the code you trained with into `agent/training/`: `train_rl.py` (or your own trainer), your `training.py` (reward), `train_il.py` / `collect_data.py` if used, and other scripts or configs you wrote or changed. Code only (no data, logs, checkpoints). Not run when grading: the TAs read it to check how your model was trained (RL) and may ask you to run it.
3. Keep `SENSORS`, `Agent(folder)`, `reset()` and `act(sensors)` in `agent.py` (p. 5).
4. Files and modules outside `agent/` cannot be used, even if they are on your PC (`gym_carla`, absolute paths, download caches, `sys.path.append`): loading fails → 0 points. `make_submission.py` finds this before you submit.
5. Besides `training/`: only what the agent needs to drive. No training data, logs or old checkpoints anywhere in `agent/`.

## 11. Final Check and Submission

**Due date: December 20th, 23:59 (via KLMS) — the zip and the report.**

### Before you submit

1. Start CARLA and run `python make_submission.py --name studentid_name` (e.g. `--name 20241234_GildongHong`).
2. Do not train or edit `agent/` while it runs (otherwise `PROBLEM (changed)`, no zip).
3. It must print `RESULT: READY TO SUBMIT`. Read any warnings (e.g. absolute paths in your code).
4. Upload the zip it writes: `submission/studentid_name.zip`.

The check writes `agent/requirements.txt`: the TAs pip install exactly these packages (Linux). Add a missing package below its last line.

### Report

Upload a report with the zip: `studentid_name_report.pdf` (PDF, not inside `agent/`).

- Your method: sensors, observation, action, reward, network, RL algorithm (and IL, if used).
- Your novelty (20%): what you changed, why, and its effect vs. your baseline (e.g. Driving Score, learning curves). Without a novelty, describe the method only.

### Check result

| RESULT | What to do |
| --- | --- |
| `READY TO SUBMIT` | Upload the zip |
| `PROBLEM (...)` | Fix it (details in `make_submission.log`) |

Changed `agent/` after the check → run it again (it writes a new zip). No regrading if the check is missing or a later change breaks it.

### Failures in grading

- Agent cannot be loaded (error, file outside `agent/`, invalid `SENSORS`, over 600 s) → 0 points.
- Error or invalid action in `reset()` / `act()`, or over the time limit (p. 5) → that run ends with the score so far; the next run starts normally.
- Keep `act()` well under 0.5 s on average (grading limit: 3 h per submission).
