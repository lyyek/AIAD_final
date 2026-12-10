"""S3 static obstacles: one lane closure (broken-down car or cones) per highway lane at different positions.

Order along the route: lane 2 (nearest) -> lane 3 (middle) -> lane 1 (farthest). Every lane is
closed once, so any policy must change lanes at least once. Each closure covers the full lane
width (cones <= 0.7 m apart) and the shoulder next to an outer lane, so there is no way through.
Props are static and spawned when the route is loaded.
Events: s3_closure_passed (ego lane at each closure).
"""
import carla
import py_trees

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import AtomicBehavior
from srunner.scenarios.basic_scenario import BasicScenario

from gym_carla.course import config as C
from gym_carla.course import events
from gym_carla.course.geometry import full_route_geometry, untrack_static_actor

P = C.S3
CONE = 'static.prop.constructioncone'


def _offset(wp, lateral, dz=0.0, yaw=0.0):
    tf = wp.transform
    r = tf.get_right_vector()
    loc = tf.location + carla.Location(r.x * lateral, r.y * lateral, dz)
    return carla.Transform(loc, carla.Rotation(yaw=tf.rotation.yaw + yaw))


class ClosureMonitor(AtomicBehavior):

    def __init__(self, ego, geom, name="ClosureMonitor"):
        super().__init__(name)
        self._ego = ego
        self._geom = geom
        self._hint = None
        self._pending = [dict(c) for c in P['closures']]

    def update(self):
        loc = CarlaDataProvider.get_location(self._ego)
        s, self._hint, _ = self._geom.project(loc, self._hint)
        for c in list(self._pending):
            if s >= c['s'] + P['length'] / 2:
                events.log('s3_closure_passed', closure=c['name'], closed_lane=c['lane'],
                           ego_lane=self._geom.lane_index_of(loc))
                self._pending.remove(c)
        if s >= P['end_s']:
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


class LaneClosures(BasicScenario):

    def __init__(self, world, ego_vehicles, config, debug_mode=False, criteria_enable=True, timeout=10000):
        self.timeout = timeout
        self._geom = full_route_geometry(CarlaDataProvider.get_map())
        super().__init__("LaneClosures", ego_vehicles, config, world, debug_mode,
                         criteria_enable=criteria_enable)

    def _spawn(self, model, transform, physics=False):
        actor = CarlaDataProvider.request_new_actor(model, transform, rolename='scenario', tick=False)
        if actor is None:
            raise RuntimeError(f"could not spawn {model} at {transform.location}")
        actor.set_simulate_physics(physics)
        self.other_actors.append(actor)
        if model.startswith('static.prop'):
            untrack_static_actor(actor)   # props never move; the broken car stays tracked (it is a vehicle)
        return actor

    def _closure(self, c):
        length = P['length']
        start = self._geom.lane_waypoint_at(c['s'], c['lane'])
        half = start.lane_width / 2.0 - 0.3
        along = lambda d: start.next(d)[0] if d > 0 else start  # noqa: E731

        # front and back rows across the full lane width
        n_front = 6
        for k in range(n_front):
            self._spawn(CONE, _offset(start, -half + 2 * half * k / (n_front - 1), 0.1))
        end = along(length)
        for lat in (-half, 0.0, half):
            self._spawn(CONE, _offset(end, lat, 0.1))
        # cones along both lane edges
        d = 2.5
        while d < length:
            wp = along(d)
            for lat in (-half, half):
                self._spawn(CONE, _offset(wp, lat, 0.1))
            d += 2.5
        # main object
        mid = along(length * 0.45)
        if c['kind'] == 'broken_car':
            car = self._spawn('vehicle.nissan.patrol', _offset(mid, 0.0, 0.2, yaw=4.0))
            car.set_light_state(carla.VehicleLightState(carla.VehicleLightState.LeftBlinker |
                                                        carla.VehicleLightState.RightBlinker))
            self._spawn('static.prop.warningaccident', _offset(along(1.0), 0.0, 0.05, yaw=180.0))
        else:
            self._spawn('static.prop.trafficwarning', _offset(along(1.5), 0.0, 0.05, yaw=180.0))
            for lat in (-0.9, 0.9):
                self._spawn('static.prop.streetbarrier', _offset(mid, lat, 0.05, yaw=90.0))
        # shoulder next to an outer lane
        side = c.get('close_shoulder')
        if side:
            sh = start.get_right_lane() if side == 'right' else start.get_left_lane()
            if sh is not None and sh.lane_type == carla.LaneType.Shoulder and sh.lane_width > 1.0:
                sign = 1.0 if side == 'right' else -1.0
                for dd in (0.0, length / 2, length):
                    base = along(dd)
                    for k in range(4):
                        lat = sign * (start.lane_width / 2 + 0.4 + (sh.lane_width - 0.6) * k / 3)
                        self._spawn(CONE, _offset(base, lat, 0.1))

    def _initialize_actors(self, config):
        for c in P['closures']:
            self._closure(c)

    def _create_behavior(self):
        return ClosureMonitor(self.ego_vehicles[0], self._geom, name="S3_LaneClosures")

    def _create_test_criteria(self):
        return []

    def __del__(self):
        self.remove_all_actors()
