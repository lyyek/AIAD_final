"""Official course score of one full-route run (computed from the route's criteria).

    Driving Score = RC x IP                                                   (0 .. 100)
    RC = sections passed / 3 x 100      section 1 ends at route s = 240 m (past S1), section 2 at
                                        s = 965 m (past S2), section 3 at the arrival
    IP = 1 / (1 + 1.0 N_pedestrian + 0.7 N_vehicle + 0.6 N_static + 0.05 N_lane_departure)

Collisions are counted by the leaderboard CollisionTest (repeated contact with the same object within
5 s, or within 5 m of the previous collision, counts once; contacts while the ego stands still are not
counted). The broken-down car of S3 counts as a static obstacle. Lane departures are counted by
LaneDepartureTest (vehicle centre outside the legal lanes for more than 1 s).
"""
from srunner.scenariomanager.traffic_events import TrafficEventType

from gym_carla.course import config as C

E = C.EVAL


def _criterion(scenario, name):
    for c in scenario.get_criteria():
        if c.name == name:
            return c
    return None


def score_run(scenario, end_reason, duration):
    """Score dict of a finished full-route run (scenario = the route scenario of the episode)."""
    return dict(current_score(scenario), end_reason=end_reason, duration_s=round(duration, 1))


def current_score(scenario):
    """Score of the run so far (what the run would get if it ended now). Also used for live display."""
    route = _criterion(scenario, 'RouteCompletionTest')
    collisions = _criterion(scenario, 'CollisionTest')
    lane = _criterion(scenario, 'LaneDepartureTest')

    counts = dict(pedestrian=0, vehicle=0, static=0, lane=lane.count if lane else 0)
    hits = []
    for ev in (collisions.events if collisions else []):
        other = ev.get_dict().get('other_actor')
        type_id = other.type_id if other is not None else '?'
        t = ev.get_type()
        if t == TrafficEventType.COLLISION_PEDESTRIAN:
            kind = 'pedestrian'
        elif t == TrafficEventType.COLLISION_VEHICLE and type_id not in E['static_vehicles']:
            kind = 'vehicle'
        else:
            kind = 'static'
        counts[kind] += 1
        hits.append(f"{kind}: {type_id}")

    from gym_carla.course.geometry import full_route_geometry
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    route_length = full_route_geometry(CarlaDataProvider.get_map()).length
    progress_pct = route.actual_value if route else 0.0
    progress_m = progress_pct / 100.0 * route_length
    passed = [progress_m >= cp for cp in E['checkpoints']] + [progress_pct >= 99.0]
    sections = sum(1 for k in range(3) if all(passed[:k + 1]))
    rc = 100.0 * sections / 3
    w = E['weights']
    ip = 1.0 / (1.0 + sum(w[k] * counts[k] for k in counts))
    return dict(driving_score=round(rc * ip, 2), route_completion=round(rc, 2), sections=sections,
                progress_m=round(progress_m, 1), infraction_penalty=round(ip, 4), counts=counts,
                collisions=hits)
