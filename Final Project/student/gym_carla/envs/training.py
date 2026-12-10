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


def get_reward(env, steer_rate):
    """Reward of this step (steer_rate: steering change of this step)."""
    reward = 0.0
    # TODO: Define your reward function here, e.g. reward += 1.0 * (env.s - env.prev_s)
    progress = env.s - env.prev_s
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
