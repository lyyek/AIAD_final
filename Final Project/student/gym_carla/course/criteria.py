"""Evaluation criteria of the course (used by gym_carla/course/route_scenario.py).

  LaneDepartureTest   counts lane departures (event 'lane_departure'): the vehicle centre is
                      outside the legal lanes (= at least half of the body is out) for longer than
                      lane_debounce (1 s). Legal: the same-direction driving lanes of the route (lane
                      changes are fine) and junctions. Illegal: opposite-direction lanes, shoulders,
                      sidewalks, medians, off-road. Touching a line, or crossing it briefly (cutting a
                      corner, wobbling in a lane change), is not counted. Staying outside adds one more
                      count every lane_repeat (3 s), e.g. ~10 for 30 s outside. The departure ends once
                      the centre is back inside for lane_release (1 s); leaving again is a new departure.
  ProgressStallTest   ends the run when the route progress stays below stall_min_progress m for
                      stall_seconds s (stopped, creeping, stuck after a collision).
  FixedRouteTimeout   ends the run after time_limit s.

Collisions are counted by CourseCollisionTest = the leaderboard CollisionTest (one event per object;
repeated contact with the same object within 5 s, or any contact within 5 m of the last one, counts once),
except that contact with the road surface (C.IGNORED_COLLISIONS) is ignored completely.
"""
import py_trees

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest, Criterion
from srunner.scenariomanager.timer import GameTime, RouteTimeoutBehavior
from srunner.scenariomanager.traffic_events import TrafficEvent, TrafficEventType

from gym_carla.course import config as C
from gym_carla.course import events
from gym_carla.course.geometry import full_route_geometry, lane_departure

E = C.EVAL


class _RouteTracker:
    def __init__(self):
        self.geom = full_route_geometry(CarlaDataProvider.get_map())
        self.hint = None

    def s(self, loc):
        s, self.hint, _ = self.geom.project(loc, self.hint)
        return s


class LaneDepartureTest(Criterion):
    """Counts lane departures ('lane_departure' events), see the module docstring."""

    def __init__(self, actor, name="LaneDepartureTest"):
        super().__init__(name, actor, optional=False, terminate_on_failure=False)
        self._track = _RouteTracker()
        self._map = CarlaDataProvider.get_map()
        self._out_since = None     # outside since (not yet counted)
        self._in_since = None      # back inside since (departure still open)
        self._open = None          # open departure: dict(t, kind, s, max_m)
        self.count = 0

    def update(self):
        status = py_trees.common.Status.RUNNING
        loc = CarlaDataProvider.get_location(self.actor)
        if loc is None:
            return status
        now = GameTime.get_time()
        s = self._track.s(loc)
        dist, kind = lane_departure(self._map, self._track.geom, s, loc)
        outside = dist > E['lane_margin']

        if self._open is None:
            if not outside:
                self._out_since = None
            else:
                self._out_since = self._out_since if self._out_since is not None else (now, kind)
                if now - self._out_since[0] >= E['lane_debounce']:
                    self._open = dict(t=self._out_since[0], kind=self._out_since[1], s=round(s, 1), max_m=dist,
                                      last=now)
                    self.count += 1
                    events.log('lane_departure', lane=kind, s=round(s, 1), outside_m=round(dist, 2),
                               x=round(loc.x, 1), y=round(loc.y, 1))
        else:
            self._open['max_m'] = max(self._open['max_m'], dist)
            if outside:
                self._in_since = None
                if now - self._open['last'] >= E['lane_repeat']:     # still outside: one more count
                    self._open['last'] = now
                    self.count += 1
                    events.log('lane_departure', lane=self._open['kind'], s=round(s, 1), outside_m=round(dist, 2),
                               x=round(loc.x, 1), y=round(loc.y, 1), repeat=True)
            else:
                self._in_since = self._in_since if self._in_since is not None else now
                if now - self._in_since >= E['lane_release']:
                    events.log('lane_departure_end', lane=self._open['kind'], max_outside_m=round(self._open['max_m'], 2),
                               duration=round(self._in_since - self._open['t'], 2))
                    self._open, self._in_since, self._out_since = None, None, None
        self.actual_value = self.count
        return status


class ProgressStallTest(Criterion):

    def __init__(self, actor, name="ProgressStallTest", terminate_on_failure=True):
        super().__init__(name, actor, optional=False, terminate_on_failure=terminate_on_failure)
        self._track = _RouteTracker()
        self._anchor = None

    def update(self):
        status = py_trees.common.Status.RUNNING
        loc = CarlaDataProvider.get_location(self.actor)
        if loc is None:
            return status
        now = GameTime.get_time()
        s = self._track.s(loc)
        if self._anchor is None or s > self._anchor[0] + E['stall_min_progress']:
            self._anchor = (s, now)
        if now - self._anchor[1] >= E['stall_seconds'] and self.test_status != "FAILURE":
            self.test_status = "FAILURE"
            events.log('stalled', s=round(s, 1))
            ev = TrafficEvent(event_type=TrafficEventType.VEHICLE_BLOCKED, frame=GameTime.get_frame())
            ev.set_message(f"Agent made less than {E['stall_min_progress']:.0f} m of route progress in "
                           f"{E['stall_seconds']:.0f} s at (x={loc.x:.1f}, y={loc.y:.1f})")
            ev.set_dict({'location': loc})
            self.events.append(ev)
        if self._terminate_on_failure and self.test_status == "FAILURE":
            status = py_trees.common.Status.FAILURE
        return status


class FixedRouteTimeout(RouteTimeoutBehavior):
    """Route timeout with a fixed limit (the leaderboard one grows with the route progress)."""

    def update(self):
        if self._start_time is None:
            self._start_time = GameTime.get_time()
        if GameTime.get_time() - self._start_time > E['time_limit']:
            if not self.timeout:
                events.log('time_limit', limit=E['time_limit'])
            self.timeout = True
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


class CourseCollisionTest(CollisionTest):
    """Leaderboard CollisionTest that ignores contact with the road surface (a bump / kerb landing). Without
    this, such a contact counts as a static collision and also moves the 5 m de-duplication point, so a real
    collision right after it could be missed."""

    def _count_collisions(self, event):
        if event.other_actor.type_id.startswith(C.IGNORED_COLLISIONS):
            return
        super()._count_collisions(event)
