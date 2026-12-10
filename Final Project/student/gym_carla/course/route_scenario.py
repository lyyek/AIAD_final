"""Leaderboard RouteScenario adapted to the fixed course.

Differences to the CARLA leaderboard 2.0 RouteScenario:
  * only the three course scenario classes are loaded,
  * no BackgroundActivity (no random traffic) and no parked vehicles,
  * no red-light / stop-sign / minimum-speed criteria, and no OutsideRouteLanesTest (it treats a
    legal lane change as leaving the route lanes; lane departures are judged by LaneDepartureTest),
  * every traffic light is kept green (KeepTrafficLightsGreen),
  * course criteria (criteria.py): lane departures counted as events, run ends after 60 s
    without route progress or after a fixed 600 s limit.
"""
import carla
import py_trees

from leaderboard.scenarios.route_scenario import RouteScenario
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import AtomicBehavior, ScenarioTriggerer
from srunner.scenariomanager.timer import GameTime
from srunner.scenariomanager.scenarioatomics.atomic_criteria import InRouteTest, RouteCompletionTest
from leaderboard.utils.route_parser import DIST_THRESHOLD, RouteParser

from gym_carla.course.criteria import CourseCollisionTest, FixedRouteTimeout, LaneDepartureTest, ProgressStallTest
from gym_carla.course.scenarios.s1_pedestrian_crossing import PedestrianCrossing
from gym_carla.course.scenarios.s2_slow_traffic import SlowTraffic
from gym_carla.course.scenarios.s3_lane_closures import LaneClosures

class KeepTrafficLightsGreen(AtomicBehavior):
    """Keeps every traffic light green and frozen for the whole route.

    A single freeze right after loading the map is not enough: the lights get reset to their default
    pattern while the route is set up, so this re-applies green at the first tick and checks every 2 s.
    """

    def __init__(self, name="KeepTrafficLightsGreen", period=2.0):
        super().__init__(name)
        self._period = period
        self._next = 0.0

    def update(self):
        now = GameTime.get_time()
        if now >= self._next:
            self._next = now + self._period
            for tl in CarlaDataProvider.get_world().get_actors().filter('traffic.traffic_light'):
                if tl.get_state() != carla.TrafficLightState.Green or not tl.is_frozen():
                    tl.set_state(carla.TrafficLightState.Green)
                    tl.freeze(True)
        return py_trees.common.Status.RUNNING


def freeze_traffic_lights_green(world):
    """Keep every traffic light on green (lights stay in the map)."""
    lights = list(world.get_actors().filter('traffic.traffic_light'))
    for tl in lights:
        tl.set_state(carla.TrafficLightState.Green)
        tl.freeze(True)
    world.tick()


COURSE_SCENARIOS = {c.__name__: c for c in (PedestrianCrossing, SlowTraffic, LaneClosures)}


class CourseRouteScenario(RouteScenario):
    # build all three scenarios when the route is loaded (they are all within ~400 m of the start),
    # so nothing is created later by the leaderboard's background thread -> identical timing every run
    INIT_THRESHOLD = 1e6

    def build_scenarios(self, ego_vehicle, debug=False):
        CarlaDataProvider.on_carla_tick()   # make sure the ego location is known on the first call
        # The leaderboard implementation removes items from the list it is iterating over, so it skips
        # the scenario right after each one it builds (normally fixed later by its background thread).
        # Repeat until nothing is missing, so all scenarios exist from the very first tick.
        expected = [c.name for c in self.missing_scenario_configurations]
        while True:
            missing = len(self.missing_scenario_configurations)
            super().build_scenarios(ego_vehicle, debug)
            if not self.missing_scenario_configurations or len(self.missing_scenario_configurations) == missing:
                break
        # the leaderboard skips a scenario that fails to build (only a console line): never run without one
        if len(self.list_scenarios) != len(expected):
            built = {s.config.name for s in self.list_scenarios}
            raise RuntimeError('course scenario(s) could not be built: %s (restart the CARLA server)'
                               % ', '.join(n for n in expected if n not in built))

    def _filter_scenarios(self, scenario_configs):
        # a training segment that starts past a scenario simply does not contain it (no warning)
        out = []
        for number, config in enumerate(scenario_configs):
            if RouteParser.is_scenario_at_route(config.trigger_points[0], self.route):
                config.route_var_name = "ScenarioRouteNumber{}".format(number)
                out.append(config)
        return out

    def get_all_scenario_classes(self):
        return dict(COURSE_SCENARIOS)

    def _get_parking_slots(self, max_distance=100, route_step=10):
        self.available_parking_locations = []

    def spawn_parked_vehicles(self, ego_vehicle, max_scenario_distance=10):
        return

    def _create_behavior(self):
        behavior = py_trees.composites.Parallel(name="Route Behavior",
                                                policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)
        self.behavior_node = behavior
        self.scenario_triggerer = ScenarioTriggerer(self.ego_vehicles[0], self.route, [], DIST_THRESHOLD)
        behavior.add_child(self.scenario_triggerer)
        behavior.add_child(KeepTrafficLightsGreen())
        return behavior

    def _create_test_criteria(self):
        # SUCCESS_ON_ALL: the criteria never 'succeed' as a group. With SUCCESS_ON_ONE the route completion
        # (~10 m before the end) made the tree restart every tick (collision sensor re-created, contacts lost);
        # the env ends the episode itself. Any failure (route deviation, stall) still ends it.
        criteria = py_trees.composites.Parallel(name="Criteria",
                                                policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)
        self.criteria_node = criteria
        criteria.add_child(RouteCompletionTest(self.ego_vehicles[0], route=self.route))
        criteria.add_child(CourseCollisionTest(self.ego_vehicles[0], name="CollisionTest"))
        criteria.add_child(InRouteTest(self.ego_vehicles[0], route=self.route, offroad_max=30,
                                       terminate_on_failure=True))
        criteria.add_child(LaneDepartureTest(self.ego_vehicles[0]))
        criteria.add_child(ProgressStallTest(self.ego_vehicles[0]))
        return criteria

    def _create_timeout_behavior(self):
        return FixedRouteTimeout(self.ego_vehicles[0], self.route)
