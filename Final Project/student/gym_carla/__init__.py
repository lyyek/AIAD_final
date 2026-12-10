import os
import sys

# course dependencies shipped with the project (CARLA leaderboard / scenario_runner, CARLA agents)
_TP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'third_party')
for _p in ('scenario_runner', 'leaderboard', 'carla_agents'):
    _path = os.path.join(_TP, _p)
    if _path not in sys.path:
        sys.path.insert(0, _path)

from gym.envs.registration import register

register(
    id='carla-v0',
    entry_point='gym_carla.envs:CarlaEnv',
)
