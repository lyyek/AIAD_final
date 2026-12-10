"""Route geometry helpers: arc length along the route, projection, lane lookup."""
import math

import carla
import numpy as np


class RouteGeometry:
    """Dense route (list of (carla.Transform, RoadOption)) with arc-length queries."""

    def __init__(self, route, carla_map):
        self.map = carla_map
        self.transforms = [t for t, _ in route]
        xy = np.array([[t.location.x, t.location.y] for t in self.transforms], dtype=np.float64)
        self.xy = xy
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.s[-1])

    # ---- queries ---------------------------------------------------------------------
    def project(self, location, hint=None, window=200):
        """Return (s, index, lateral offset [+ = right of route]) of the closest route point."""
        p = np.array([location.x, location.y])
        if hint is None:
            lo, hi = 0, len(self.xy)
        else:
            lo, hi = max(0, hint - window), min(len(self.xy), hint + window)
        d = np.linalg.norm(self.xy[lo:hi] - p, axis=1)
        i = lo + int(np.argmin(d))
        t = self.transforms[i]
        fwd = t.get_forward_vector()
        dx, dy = p[0] - t.location.x, p[1] - t.location.y
        along = dx * fwd.x + dy * fwd.y
        lateral = -dx * fwd.y + dy * fwd.x  # CARLA is left-handed: +lateral = right
        s = float(np.clip(self.s[i] + along, 0.0, self.length))
        return s, i, lateral

    def index_at(self, s):
        return int(np.clip(np.searchsorted(self.s, s), 0, len(self.s) - 1))

    def transform_at(self, s):
        return self.transforms[self.index_at(s)]

    def waypoint_at(self, s):
        return self.map.get_waypoint(self.transform_at(s).location)

    def lane_waypoint_at(self, s, lane_index):
        """Waypoint of the `lane_index`-th same-direction lane (1 = leftmost) at route s."""
        lanes = same_direction_lanes(self.waypoint_at(s))
        if not 1 <= lane_index <= len(lanes):
            raise ValueError(f"lane {lane_index} does not exist at s={s:.1f} ({len(lanes)} lanes)")
        return lanes[lane_index - 1]

    def lane_index_of(self, location):
        """Lane index (1 = leftmost) of the lane closest to `location`, or None if off-road."""
        wp = self.map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None:
            return None
        lanes = same_direction_lanes(wp)
        for k, lane in enumerate(lanes, start=1):
            if lane.lane_id == wp.lane_id and lane.road_id == wp.road_id:
                return k
        return None


_FULL_ROUTE_CACHE = {}


def full_route_geometry(carla_map):
    """Geometry of the complete course route (cached).

    Scenarios place their actors with this, not with the (possibly shortened) route of the current
    episode, so every actor is always at the same world position.
    """
    key = carla_map.name
    if key not in _FULL_ROUTE_CACHE:
        _FULL_ROUTE_CACHE[key] = RouteGeometry(build_route(carla_map), carla_map)
    return _FULL_ROUTE_CACHE[key]


def build_route(carla_map):
    """The course route, interpolated like the leaderboard does (GlobalRoutePlanner, 1 m hops)."""
    from agents.navigation.global_route_planner import GlobalRoutePlanner   # CARLA PythonAPI
    from gym_carla.course import config as C
    grp = GlobalRoutePlanner(carla_map, 1.0)
    pts = [carla_map.get_waypoint(carla.Location(x, y, 0.0)).transform.location for x, y in C.ROUTE_KEYPOINTS]
    route = []
    for a, b in zip(pts[:-1], pts[1:]):
        for wp, opt in grp.trace_route(a, b):
            route.append((wp.transform, opt))
    return route


def same_direction_lanes(wp):
    """All same-direction driving lanes at `wp`, ordered from left (median) to right."""
    left = wp
    for _ in range(8):
        nxt = left.get_left_lane()
        if nxt is None or nxt.lane_type != carla.LaneType.Driving or nxt.lane_id * wp.lane_id <= 0:
            break
        left = nxt
    lanes = [left]
    for _ in range(8):
        nxt = lanes[-1].get_right_lane()
        if nxt is None or nxt.lane_type != carla.LaneType.Driving or nxt.lane_id * wp.lane_id <= 0:
            break
        lanes.append(nxt)
    return lanes


def lane_departure(carla_map, geom, s, location):
    """How far [m] the vehicle centre at `location` is outside the legal lanes at route position s.

    Legal lanes: the same-direction driving lanes of the route (lane changes between them are legal)
    and every driving lane inside a junction. Returns (distance, kind) with distance 0.0 inside the
    legal lanes and kind 'opposite' (opposite-direction lanes) or 'non_driving' (shoulder, sidewalk,
    median, off the road).
      * outside junctions: distance to the outer edge of the band of legal lanes, measured across the road;
      * everywhere (also in junctions): distance beyond the edge of the nearest driving lane, so
        sidewalks and other non-driving areas next to a junction are caught too.
    """
    out, kind = 0.0, None
    here = carla_map.get_waypoint(location, project_to_road=False, lane_type=carla.LaneType.Any)
    on_driving = here is not None and here.lane_type == carla.LaneType.Driving
    if not on_driving:
        drv = carla_map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if drv is None:
            return 99.0, 'non_driving'
        dl = drv.transform.location
        out, kind = max(0.0, math.hypot(location.x - dl.x, location.y - dl.y) - drv.lane_width / 2), 'non_driving'

    ref = geom.waypoint_at(s)
    if not ref.is_junction and not (on_driving and here.is_junction):
        r = ref.transform.get_right_vector()
        o = ref.transform.location
        lat = lambda p: (p.x - o.x) * r.x + (p.y - o.y) * r.y  # noqa: E731
        lanes = same_direction_lanes(ref)
        left = min(lat(l.transform.location) - l.lane_width / 2 for l in lanes)
        right = max(lat(l.transform.location) + l.lane_width / 2 for l in lanes)
        x = lat(location)
        band = max(left - x, x - right, 0.0)
        if band > out:
            out = band
            kind = 'opposite' if on_driving else 'non_driving'   # a driving lane outside the band runs the other way
    return out, (kind if out > 0.0 else None)


def untrack_static_actor(actor):
    """Stop CarlaDataProvider from polling a static actor every tick (it stays registered for cleanup).

    CarlaDataProvider.on_carla_tick() asks the server for location, transform and velocity of every
    registered actor on every tick; for ~80 static props that is the main per-tick cost.
    """
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    with CarlaDataProvider._lock:
        for m in (CarlaDataProvider._actor_velocity_map, CarlaDataProvider._actor_location_map,
                  CarlaDataProvider._actor_transform_map):
            m.pop(actor, None)


def speed_of(actor):
    v = actor.get_velocity()
    return math.hypot(v.x, v.y)


def front_offset(actor):
    """Distance from the actor origin to its front bumper [m]."""
    return actor.bounding_box.extent.x + actor.bounding_box.location.x
