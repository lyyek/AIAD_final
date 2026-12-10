"""S1: a dense ring of pedestrians occupies the crosswalk until the ego stops in front of it.

Logic (all deterministic, nothing depends on the ego's speed):
  flow      from the route start, `ring_walkers` walkers circulate on the crosswalk: eastbound in one
            band, westbound in the other, turning around 0.8 m inside both road edges. Every walker
            follows its own slot on the ring (fixed speed, fixed spacing), so at every moment both
            bands are covered over the full road width with gaps smaller than the ego. A car that
            does not stop cannot cross without hitting a pedestrian, at any speed, in any lane,
            at any time.
  draining  the ego stood still (< stop_speed for stop_duration) with its front inside the stop
            zone in front of the crosswalk. Every walker finishes its current crossing and then
            leaves the road (it is put on a spot on that sidewalk).
  clear     no walker is on, or still heading into, the ego's half of the road. From now on the
            ego may go.
Events: s1_activated, s1_stop_detected, s1_clear, s1_no_stop (crossed without stopping),
        s1_entered_before_clear (went before the crosswalk was clear), s1_ego_entered_after_clear,
        s1_walker_reset (a walker was put back on its slot after being pushed / stuck).
"""
import math

import carla
import py_trees

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import AtomicBehavior
from srunner.scenariomanager.timer import GameTime
from srunner.scenarios.basic_scenario import BasicScenario

from gym_carla.course import config as C
from gym_carla.course import events
from gym_carla.course.geometry import full_route_geometry, front_offset, speed_of

P = C.S1
X0, X1 = P['ring_x']
YE, YW = P['ring_y']
SEGS = [  # (start, end) of the 4 ring segments: eastbound, east turn, westbound, west turn
    ((X0, YE), (X1, YE)), ((X1, YE), (X1, YW)), ((X1, YW), (X0, YW)), ((X0, YW), (X0, YE))]
SEG_LEN = [math.dist(a, b) for a, b in SEGS]
RING_LEN = sum(SEG_LEN)


def ring_point(u):
    """(x, y, segment index, distance left in that segment) of ring position u [m]."""
    u %= RING_LEN
    for k, ((ax, ay), (bx, by)) in enumerate(SEGS):
        if u <= SEG_LEN[k]:
            f = u / SEG_LEN[k]
            return ax + f * (bx - ax), ay + f * (by - ay), k, SEG_LEN[k] - u
        u -= SEG_LEN[k]
    return X0, YE, 0, SEG_LEN[0]


class _Walker:
    def __init__(self, actor, index, phase):
        self.actor = actor
        self.index = index
        self.phase = phase        # ring position at t = 0
        self.state = 'ring'       # ring | off
        self.off_for = 0.0        # time spent far from its slot
        self.exit_seg = None      # segment it leaves the road after (set when draining starts)
        self.grace = 0.0
        self.spots = {}           # 'W' / 'E' -> carla.Transform on the sidewalk


class PedestrianFlowController(AtomicBehavior):

    def __init__(self, ego, walkers, geom, ground_z, name="PedestrianFlowController"):
        super().__init__(name)
        self._ego = ego
        self._walkers = walkers
        self._geom = geom
        self._cw_s, _, _ = geom.project(carla.Location(*P['crosswalk_entry'], 0.0))
        self._state = 'flow'
        self._t0 = None
        self._still_since = None
        self._entered = False
        self._hint = None
        self._z = ground_z

    def _ego_front_s(self):
        s, self._hint, _ = self._geom.project(CarlaDataProvider.get_location(self._ego), self._hint)
        return s + front_offset(self._ego)

    def _slot(self, w, now):
        return w.phase + P['ring_speed'] * now

    def _put(self, w, x, y, yaw, now):
        w.actor.set_transform(carla.Transform(carla.Location(x, y, self._z + 0.95), carla.Rotation(yaw=yaw)))
        w.grace = now + 1.0   # the teleport itself shows up as a high speed for a moment
        w.off_for = 0.0

    def _drive_ring(self, w, now):
        loc = CarlaDataProvider.get_location(w.actor)
        u = self._slot(w, now)
        tx, ty, seg, _ = ring_point(u)
        err = math.hypot(tx - loc.x, ty - loc.y)
        flung = speed_of(w.actor) > P['max_walker_speed'] and now >= w.grace
        w.off_for = w.off_for + 0.05 if err > P['max_track_error'] else 0.0
        if flung or w.off_for >= 1.0:
            ego = CarlaDataProvider.get_location(self._ego)
            if ego is not None and math.hypot(ego.x - tx, ego.y - ty) < P['reset_clearance']:
                # never put a walker into / right next to the ego (e.g. the ego stands on the crosswalk
                # after a collision); try again on a later tick when the slot has moved on
                w.actor.apply_control(carla.WalkerControl(carla.Vector3D(1.0, 0.0, 0.0), 0.0))
                return
            ax, ay = SEGS[seg][1][0] - SEGS[seg][0][0], SEGS[seg][1][1] - SEGS[seg][0][1]
            self._put(w, tx, ty, math.degrees(math.atan2(ay, ax)), now)
            events.log('s1_walker_reset', walker=w.actor.type_id, x=round(loc.x, 1), y=round(loc.y, 1))
            return
        # aim slightly ahead of the slot; walking speed scales with the distance to that point, so a
        # walker that fell behind catches up and one that is ahead waits
        lx, ly, _, _ = ring_point(u + 0.6)
        dx, dy = lx - loc.x, ly - loc.y
        d = math.hypot(dx, dy)
        if d < 1e-3:
            w.actor.apply_control(carla.WalkerControl(carla.Vector3D(1.0, 0.0, 0.0), 0.0))
            return
        speed = max(0.0, min(2.4, P['ring_speed'] * d / 0.6))
        w.actor.apply_control(carla.WalkerControl(carla.Vector3D(dx / d, dy / d, 0.0), speed))

    def _leave_road(self, w, now, side):
        w.actor.set_transform(w.spots[side])
        w.actor.apply_control(carla.WalkerControl(carla.Vector3D(1.0 if side == 'W' else -1.0, 0.0, 0.0), 0.0))
        w.state = 'off'

    def _ego_side_blocked(self, now):
        lo = P['ego_side_x'][0] - P['conflict_margin']
        hi = P['ego_side_x'][1] + P['conflict_margin']
        for w in self._walkers:
            if w.state != 'ring':
                continue
            x = CarlaDataProvider.get_location(w.actor).x
            _, _, seg, _ = ring_point(self._slot(w, now))
            if lo < x < hi:
                return True
            if seg in (1, 2):   # turning at the east edge or westbound: will cross the ego side
                return True
        return False

    def update(self):
        now_abs = GameTime.get_time()
        if self._t0 is None:
            self._t0 = now_abs
            events.log('s1_activated', ego_dist=round(self._cw_s - self._ego_front_s(), 1),
                       ego_speed=round(speed_of(self._ego), 2))
        now = now_abs - self._t0
        front_s = self._ego_front_s()
        to_cw = self._cw_s - front_s
        v = speed_of(self._ego)

        if self._state == 'flow':
            in_zone = P['stop_zone'][0] <= to_cw <= P['stop_zone'][1]
            if in_zone and v < P['stop_speed']:
                self._still_since = now if self._still_since is None else self._still_since
                if now - self._still_since >= P['stop_duration']:
                    self._state = 'draining'
                    events.log('s1_stop_detected', ego_dist=round(to_cw, 1))
                    for w in self._walkers:
                        _, _, seg, _ = ring_point(self._slot(w, now))
                        w.exit_seg = seg
            else:
                self._still_since = None

        for w in self._walkers:
            if w.state != 'ring':
                continue
            if self._state != 'flow':
                _, _, seg, _ = ring_point(self._slot(w, now))
                if w.exit_seg in (1, 3) or seg != w.exit_seg:
                    # standing at a turn when the ego stopped, or the current crossing is finished
                    end = w.exit_seg if w.exit_seg in (1, 3) else (w.exit_seg + 1) % 4
                    self._leave_road(w, now, 'E' if end == 1 else 'W')
                    continue
            self._drive_ring(w, now)

        if self._state == 'draining' and not self._ego_side_blocked(now):
            self._state = 'clear'
            events.log('s1_clear')

        if not self._entered and to_cw < 0.0:
            self._entered = True
            if self._state == 'flow':
                events.log('s1_no_stop', state=self._state)
            elif self._state == 'draining':
                events.log('s1_entered_before_clear')
            else:
                events.log('s1_ego_entered_after_clear')

        if -to_cw > P['end_after_crosswalk'] + (P['crosswalk_y'][1] - P['crosswalk_y'][0]):
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


class PedestrianCrossing(BasicScenario):

    def __init__(self, world, ego_vehicles, config, debug_mode=False, criteria_enable=True, timeout=10000):
        self._world = world
        self._map = CarlaDataProvider.get_map()
        self.timeout = timeout
        self._geom = full_route_geometry(self._map)
        self._walkers = []
        super().__init__("PedestrianCrossing", ego_vehicles, config, world, debug_mode,
                         criteria_enable=criteria_enable)

    def _ground_z(self, x, y, lane_type):
        wp = self._map.get_waypoint(carla.Location(x, y, 0.0), project_to_road=True, lane_type=lane_type)
        return wp.transform.location.z if wp else 0.2

    def _spot(self, i, side):
        """Sidewalk spot of walker i on kerb `side` (two columns, checked free of street furniture)."""
        x = P['spot_x'][0] - 0.6 * (i % 2) if side == 'W' else P['spot_x'][1] + 0.6 * (i % 2)
        y = P['spot_y'][0] + P['spot_y'][1] * (i // 2)
        z = self._ground_z(x, y, carla.LaneType.Sidewalk) + 0.95
        return carla.Transform(carla.Location(x, y, z), carla.Rotation(yaw=0.0 if side == 'W' else 180.0))

    def _initialize_actors(self, config):
        n = P['ring_walkers']
        self._road_z = self._ground_z((X0 + X1) / 2, (YE + YW) / 2, carla.LaneType.Driving)
        z = self._road_z + 1.0
        for i in range(n):
            phase = RING_LEN * i / n
            x, y, seg, _ = ring_point(phase)
            (ax, ay), (bx, by) = SEGS[seg]
            yaw = math.degrees(math.atan2(by - ay, bx - ax))
            model = f'walker.pedestrian.{i + 1:04d}'
            actor = CarlaDataProvider.request_new_actor(model, carla.Transform(carla.Location(x, y, z),
                                                                               carla.Rotation(yaw=yaw)), tick=False)
            if actor is None:
                raise RuntimeError(f"could not spawn walker {model} at ({x:.1f},{y:.1f})")
            self.other_actors.append(actor)
            w = _Walker(actor, i, phase)
            w.spots = {side: self._spot(i, side) for side in ('W', 'E')}
            self._walkers.append(w)

    def _create_behavior(self):
        return PedestrianFlowController(self.ego_vehicles[0], self._walkers, self._geom, self._road_z,
                                        name="S1_PedestrianFlow")

    def _create_test_criteria(self):
        return []

    def __del__(self):
        self.remove_all_actors()
