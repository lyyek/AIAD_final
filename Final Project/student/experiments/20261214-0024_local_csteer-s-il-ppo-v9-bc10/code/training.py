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

from gym_carla.course import config as C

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
#   safe  : aimed at the Driving Score (RC x IP), where speed earns nothing and collisions cost a lot:
#           - progress counts only up to SAFE_SPEED (no reward for driving faster)
#           - the stall penalty applies only when the path ahead is clear or blocked by something static:
#             waiting for a pedestrian or a moving vehicle in the path (S1: pedestrians clear the crosswalk
#             once you stop) is free, waiting in front of a prop or a parked car (S3: never moves, change
#             lanes) is not
#           - approaching something in the path too fast (time to collision < TTC_MIN) costs every step,
#             so the policy learns to slow down before an obstacle, not only that the crash ends the episode
#           - too_slow ends the episode after 60 s (as in the evaluation) instead of 40 s
#   safe2 : safe with two changes, for PPO fine-tuning of a policy imitated from the expert of collect_expert.py.
#           They make the expert's behaviour the optimum of the reward, so PPO refines the policy instead of
#           pulling it away from what it imitated:
#           - progress counts only up to SAFE2_SPEED (the expert's cruise speed). Above the cap an episode has
#             fewer steps with the same reward each, so driving faster lowers the return. (With the cap of 8 m/s
#             the car would close in on the S2 vehicle of its lane before that vehicle is removed.)
#           - waiting is free while ANY pedestrian is on the road less than PATH_LOOKAHEAD ahead, not only one in
#             the ego's own path: the pedestrians cross the whole road and the expert waits until it is empty.
#   safe3 : safe2 + a speed limit in front of pedestrians. With safe2, PPO fine-tuning slowly wore down the stop at
#           the S1 crosswalk (run 20261212-0246_local_csteer-s-il-ppo): rolling towards the pedestrians earns
#           progress and only a collision costs anything, which the small exploration noise rarely produces. The
#           gap at standstill went from 6.6 m to 5.1 m in 100 updates, and update 60 crept into the pedestrians in
#           one of four evaluation runs.
#           - while a pedestrian is on the road ahead, every m/s above PED_GAIN x (gap - PED_STOP_GAP) costs W_PED
#             per step (gap: front bumper to the nearest pedestrian on the road, in any lane). W_PED is three
#             times the progress reward of that speed, so closer than PED_STOP_GAP any movement loses reward,
#             and so does driving off before the road is empty.
#   safe4 : safe3 + waiting pays. safe3 kept the stop intact without disturbances (run
#           20261212-1021_local_csteer-s-il-ppo-safe3), but with action noise its update 100 drove through the
#           crosswalk before the road was empty in 4 of 30 runs (update 20 and the imitation policy: 0 of 30).
#           Assumed reason: with gamma 0.99 a 12 s wait at zero reward discounts everything after it to 30 %, so
#           "drive through" still has the higher return unless a collision is likely; safe3 only made it less
#           attractive.
#           - standing still (< WAIT_SPEED) while a pedestrian is on the road less than WAIT_MAX_GAP ahead earns
#             W_WAIT per step = the progress reward of cruising. Waiting then costs nothing compared to driving,
#             and passing the pedestrians only adds the safe3 penalty and the collision risk.
#             It cannot be collected for long: the pedestrians leave once the car has stopped.
#           Result (run 20261212-1308_local_csteer-s-il-ppo-safe4): no measurable gain over safe3. With action noise
#           update 100 still drove off before the road was empty in 2 of 40 runs and update 20 in 1 of 40.
REWARD_VARIANTS = ('base', 'stall', 'safe', 'safe2', 'safe3', 'safe4')
REWARD_VARIANT = 'base'
W_STALL = 0.1         # per step (0.1 s) slower than STALL_SPEED ~ the progress reward of driving at 1 m/s
STALL_SPEED = 1.0     # [m/s]

STEP_SECONDS = 0.1    # one env step (carla_env.py TICKS_PER_STEP x 0.05 s)
SAFE_SPEED = 8.0      # [m/s] 'safe': progress beyond SAFE_SPEED x STEP_SECONDS per step earns nothing
SAFE2_SPEED = 7.0     # [m/s] 'safe2': the cap of the progress reward (= V_CRUISE of collect_expert.py).
                      #       train_rl.py --speed-cap sets it (and W_WAIT) for a policy imitated from a faster expert.
SAFE_STALL_SECONDS = 60.0   # 'safe' .. 'safe4': too_slow after 60 s without 5 m of progress (evaluation: 60 s)
PATH_LOOKAHEAD = 30.0       # [m] obstacles further ahead along the route are ignored
PATH_HALF_WIDTH = 2.0       # [m] an actor is "in the path" when its lateral position is within this of the ego's
CAR_HALF_LENGTH = 2.5       # [m] subtracted from the centre-to-centre distance to get the gap
CLEAR_DISTANCE = 15.0       # [m] standing still is not punished when the gap to an obstacle in the path is shorter
TTC_MIN = 3.0               # [s] time to collision below which approaching costs W_TTC x (1 - ttc / TTC_MIN)
W_TTC = 2.0                 # > max progress reward per step (0.8): the step reward turns negative below ttc ~1.8 s
OBSTACLE_PREFIXES = ('vehicle.', 'walker.', 'static.prop.')
STATIC_SPEED = 0.5          # [m/s] a non-pedestrian obstacle slower than this counts as static (no free waiting)
PED_STOP_GAP = 7.0          # [m] 'safe3': allowed speed is 0 closer than this to a pedestrian on the road (the expert
                            #     of collect_expert.py stands at 6.6 m: standing there is free, creeping is not)
PED_GAIN = 0.5              # [1/s] 'safe3': allowed speed per metre of gap beyond PED_STOP_GAP (= the expert's GAP_GAIN)
W_PED = 0.3                 # 'safe3': per m/s above the allowed speed and step (progress earns 0.1 per m/s and step)
EGO_FRONT = 2.4             # [m] ego centre to front bumper
WAIT_SPEED = 0.1            # [m/s] 'safe4': "standing" (the course counts a stop below 0.1 m/s)
WAIT_MAX_GAP = 15.0         # [m] 'safe4': the waiting reward needs a pedestrian on the road this close (front bumper)
W_WAIT = 0.7                # 'safe4': per step of waiting = W_PROGRESS x SAFE2_SPEED x STEP_SECONDS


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
    elif REWARD_VARIANT in ('safe', 'safe2', 'safe3', 'safe4'):
        cap = SAFE_SPEED if REWARD_VARIANT == 'safe' else SAFE2_SPEED
        reward -= W_PROGRESS * max(progress - cap * STEP_SECONDS, 0.0)           # cap the progress reward
        v = env.ego.get_velocity()
        speed = (v.x ** 2 + v.y ** 2) ** 0.5
        gap, closing, static = path_obstacle(env)
        if speed < STALL_SPEED:
            may_wait = gap <= CLEAR_DISTANCE and not static
            if not may_wait and REWARD_VARIANT in ('safe2', 'safe3', 'safe4'):
                may_wait = pedestrian_on_road_ahead(env)
            if not may_wait:
                reward -= W_STALL
        if closing > 0.5 and gap / closing < TTC_MIN:
            reward -= W_TTC * (1.0 - gap / closing / TTC_MIN)
        if REWARD_VARIANT in ('safe3', 'safe4'):
            ahead = nearest_pedestrian_ahead(env)
            if ahead < PATH_LOOKAHEAD:
                allowed = PED_GAIN * max(ahead - EGO_FRONT - PED_STOP_GAP, 0.0)
                reward -= W_PED * max(speed - allowed, 0.0)
                if REWARD_VARIANT == 'safe4' and speed < WAIT_SPEED and ahead - EGO_FRONT < WAIT_MAX_GAP:
                    reward += W_WAIT
    return reward


def path_obstacle(env):
    """(gap [m], closing speed [m/s], is static) of the nearest vehicle / walker / prop ahead in the ego's path, from the
    simulator (training reward only, never an observation). "In the path": 0 < distance along the route <
    PATH_LOOKAHEAD and lateral position within PATH_HALF_WIDTH of the ego's own (so after a lane change the
    blocked lane no longer counts). (inf, 0, False) if the path is clear."""
    ego_loc = env.ego.get_location()
    s_ego, hint, lat_ego = env.geom.project(ego_loc, env.hint)
    fwd = env.ego.get_transform().get_forward_vector()
    v = env.ego.get_velocity()
    v_ego = v.x * fwd.x + v.y * fwd.y
    best_gap, best_closing, best_static = float('inf'), 0.0, False
    for actor in env.world.get_actors():
        if actor.id == env.ego.id or not actor.type_id.startswith(OBSTACLE_PREFIXES):
            continue
        loc = actor.get_location()
        if abs(loc.x - ego_loc.x) > PATH_LOOKAHEAD + 5 or abs(loc.y - ego_loc.y) > PATH_LOOKAHEAD + 5:
            continue
        s, _, lat = env.geom.project(loc, hint)
        ahead = s - s_ego
        if not 0.0 < ahead < PATH_LOOKAHEAD or abs(lat - lat_ego) > PATH_HALF_WIDTH:
            continue
        gap = max(ahead - CAR_HALF_LENGTH, 0.0)
        if gap < best_gap:
            va = actor.get_velocity()
            best_gap, best_closing = gap, v_ego - (va.x * fwd.x + va.y * fwd.y)
            best_static = (not actor.type_id.startswith('walker.')                # prop or parked car
                           and (va.x ** 2 + va.y ** 2) ** 0.5 < STATIC_SPEED)
    return best_gap, best_closing, best_static


def nearest_pedestrian_ahead(env):
    """Route distance [m] from the ego's centre to the nearest pedestrian on the carriageway at the S1 crosswalk
    that is less than PATH_LOOKAHEAD ahead; inf if there is none (from the simulator: training reward only, never
    an observation)."""
    (x0, x1), (y0, y1) = C.S1['road_x'], C.S1['crosswalk_y']
    s_ego, hint, _ = env.geom.project(env.ego.get_location(), env.hint)
    nearest = float('inf')
    for actor in env.world.get_actors().filter('walker.*'):
        p = actor.get_location()
        if x0 - 0.3 < p.x < x1 + 0.3 and y0 - 3.0 < p.y < y1 + 3.0:
            ahead = env.geom.project(p, hint)[0] - s_ego
            if 0.0 < ahead < PATH_LOOKAHEAD:
                nearest = min(nearest, ahead)
    return nearest


def pedestrian_on_road_ahead(env):
    """True while a pedestrian is on the carriageway at the S1 crosswalk, less than PATH_LOOKAHEAD ahead of the ego."""
    return nearest_pedestrian_ahead(env) < PATH_LOOKAHEAD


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

    if now - env.stall_anchor[1] >= (SAFE_STALL_SECONDS if REWARD_VARIANT in ('safe', 'safe2', 'safe3', 'safe4')
                                     else TRAIN_STALL_SECONDS):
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
