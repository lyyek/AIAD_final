#!/usr/bin/env python
# TRAINING ONLY: the reward and when a training episode ends. Change this file freely.
# gym_carla/envs/carla_env.py calls these two functions every step in training (mode 'train', e.g. train_rl.py,
# collect_data.py). The official evaluation (evaluate.py, make_submission.py, TA grading) never uses this file,
# and make_submission.py does not report it as a modified release file.
#
# `env` is the CarlaEnv (gym_carla/envs/carla_env.py). Useful values:
#   env.s - env.prev_s        route progress of this step [m]       env.s, env.end_s   progress / segment end [m]
#   env.collision_hist        type ids of the actors hit so far       env.new_events     e.g. 'lane_departure'
#   env.last_sensors          this step's sensors dict                env.time_limit     segment time limit [s]
#   env.stall_anchor          (s, time) of the last 5 m of progress
# The reward is only used for training, so it may also use other simulator information (env.ego, env.world ...).

TRAIN_STALL_SECONDS = 40.0        # less than 5 m of progress in 40 s ends the episode

# Baseline reward weights (tune them in experiments; record changes in EXPERIMENTS.md)
W_PROGRESS = 1.0      # per metre of route progress this step (~0 .. 1.5 m per 0.1 s step)
W_LANE = 5.0          # per lane-departure event (the evaluation counts 1 after 1 s outside, +1 every 3 s)
W_STEER = 0.1         # per unit of steering change this step (|steer_rate| <= 1.555): discourages zig-zag

# Reward variants for experiments (train_rl.py --reward <name> sets REWARD_VARIANT; recorded in config.json).
#   base  : the baseline above
#   stall : base - W_STALL per step while slower than STALL_SPEED. The baseline only punishes standing still
#           once, 40 s later (-100 discounted by 0.99^400 ~ 0.02), so a policy that stops pays almost nothing
#           now, while moving costs lane / steering penalties at once -> PPO converged to braking (run
#           20261210-1555_local_ppo-camlidar). A dense penalty makes standing still cost something every step.
REWARD_VARIANTS = ('base', 'stall')
REWARD_VARIANT = 'base'
W_STALL = 0.1         # per step (0.1 s) slower than STALL_SPEED ~ the progress reward of driving at 1 m/s
STALL_SPEED = 1.0     # [m/s]


def get_reward(env, steer_rate):
    """Reward of this step (steer_rate: steering change of this step).
    Baseline: dense route progress (drives the car forward along the route), a penalty for lane departures
    (the evaluation's lane infraction) and a small smoothness penalty. Collisions / stalls / leaving the route
    are punished once, at the end of the episode, in is_terminal() below."""
    progress = env.s - env.prev_s
    reward = W_PROGRESS * progress
    reward -= W_STEER * abs(steer_rate)
    reward -= W_LANE * env.new_events.count('lane_departure')
    if REWARD_VARIANT == 'stall':
        v = env.ego.get_velocity()
        if (v.x ** 2 + v.y ** 2) ** 0.5 < STALL_SPEED:
            reward -= W_STALL
    return reward


def is_terminal(env, now, failed):
    """True if the training episode ends now (now: episode time [s], failed: 30 m away from the route).
    Set env.end_reason; change env.step_reward to add a final reward / penalty."""
    if env.s >= env.end_s:
        env.step_reward += 100  # Set the amount of reward for reaching the goal
        env.end_reason = 'goal'
        return True

    if len(env.collision_hist) > 0:
        env.step_reward -= 100  # Set the amount of penalty for collision
        env.end_reason = 'collision'
        return True

    if now - env.stall_anchor[1] >= TRAIN_STALL_SECONDS:
        env.step_reward -= 100  # Set the amount of penalty for being stuck
        env.end_reason = 'too_slow'
        return True

    if failed:                  # 30 m away from the route
        env.step_reward -= 100  # Set the amount of penalty for leaving the route
        env.end_reason = 'route_deviation'
        return True

    if now >= env.time_limit:
        env.end_reason = 'time_over'   # cut by the segment time limit (see train_rl.py)
        return True

    # You can add more termination conditions here if you need.
    return False
