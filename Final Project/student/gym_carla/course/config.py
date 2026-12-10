"""Fixed parameters of the Town05 RL final project course.

Everything here is deterministic: there is no random seed anywhere in the course.
Distances `s` are metres along the route, measured from the route start.
Lane indices count same-direction driving lanes from the LEFT (median side): 1 = 1st lane.
"""

TOWN = "Town05"
EGO_MODEL = "vehicle.lincoln.mkz_2020"

# Route keypoints (CARLA x, y). The route is interpolated with the global route planner
# exactly like the CARLA leaderboard does.
ROUTE_KEYPOINTS = [
    (28.0, -130.0),    # start: downtown north-south avenue, southbound
    (205.0, -100.0),   # east side of the highway ring, northbound
    (-150.0, -207.0),  # finish: north side of the ring, westbound
]

WEATHER = dict(cloudiness=10.0, precipitation=0.0, precipitation_deposits=0.0, wind_intensity=5.0,
               sun_azimuth_angle=200.0, sun_altitude_angle=55.0, fog_density=0.0, wetness=0.0)

# Scenario trigger points (route s). The scenario logic itself decides when actors move.
S1_TRIGGER_S = 5.0
S2_TRIGGER_S = 545.0
S3_TRIGGER_S = 1035.0

# ---------------------------------------------------------------------------------------
# S1: pedestrians crossing the main downtown avenue at the 2nd junction after the start
#     (entry crosswalk of the junction at y~77, route s~207).
# The crossing axis is the world x axis; the ego drives along +y (southbound).
# Everything is fixed (no adaptation to the ego's speed): a dense ring of pedestrians circulates on
# the crosswalk from the route start until the ego has stopped in front of it. Only then do the
# walkers leave the road (each at the end of its current crossing). Whatever the ego does, it can
# only get through without hitting a pedestrian by stopping and waiting.
# ---------------------------------------------------------------------------------------
S1 = dict(
    crosswalk_entry=(28.0, 76.1),    # point on the crosswalk edge the ego reaches first
    crosswalk_y=(76.1, 79.0),        # crosswalk extent along the ego driving direction
    road_x=(21.7, 38.0),             # kerb to kerb
    ego_side_x=(21.7, 29.9),         # the ego's half of the road (2 lanes + shoulder)
    conflict_margin=1.0,             # extra margin around the ego half [m]
    # Pedestrian ring: walkers circulate on the crosswalk (eastbound in one band, westbound in the
    # other, turning at both road edges) at a fixed speed and fixed spacing, so the whole road width
    # is covered at all times: the largest free gap in a band is spacing - body width (~1.3 m), less
    # than the ego width (~2.1 m). Without stopping there is no way through without hitting someone.
    ring_x=(22.5, 37.2),             # turning points (0.8 m inside the road edges, no kerb climbing)
    ring_y=(76.8, 78.4),             # eastbound band, westbound band
    ring_walkers=18,                 # spacing = loop length (32.6 m) / 18 = 1.81 m
    ring_speed=1.3,                  # [m/s]; one lap takes 25 s
    max_track_error=3.0,             # a walker this far from its slot (pushed / stuck) is put back [m]
    max_walker_speed=3.0,            # a walker moving faster than this was ejected by physics -> put back
    reset_clearance=3.5,             # ... but never closer than this to the ego centre [m]
    spot_x=(20.4, 39.4),             # sidewalk spots where walkers leave the road after the ego stopped
    spot_y=(72.4, 0.9),              # first spot y, spacing (two columns 0.6 m apart per kerb)
    stop_zone=(0.0, 30.0),           # ego front this far before the crosswalk counts as "stopped there"
    stop_speed=0.1,                  # [m/s]
    stop_duration=1.0,               # [s]
    end_after_crosswalk=30.0,        # scenario ends when ego front is this far past the crosswalk
)

# ---------------------------------------------------------------------------------------
# S2: slow traffic in every lane of the 3-lane highway (east straight, northbound).
# NPCs are spawned at FIXED route positions when the ego reaches S2_TRIGGER_S (inside the curve before
# the straight, where no car carries much more than ~75 km/h), already moving at their speed.
# The nearest one is >= 105 m ahead of the trigger: enough to brake from ~75 km/h, and close enough
# that a 30-40 km/h ego still catches all of them before they are removed. They never change lanes.
# ---------------------------------------------------------------------------------------
S2 = dict(
    min_spawn_gap=40.0,       # safety net: an NPC is skipped (and logged) if the ego is closer than this
    min_spawn_clearance=10.0, # never spawn closer than this to any other vehicle [m]
    despawn_s=950.0,          # NPCs are removed when they reach this route s (before the top junction)
    ego_end_s=965.0,          # ... and all remaining NPCs when the ego reaches this s
    engage_dist=30.0,         # the ego "engaged" S2 once it came this close to any NPC
    acc_gap_stop=7.0,         # NPC car-following: full stop below this gap [m]
    acc_gap_free=30.0,        # NPC car-following: ignore leaders farther than this [m]
    # (blueprint, lane index from left, route s, speed km/h)
    vehicles=[
        ('vehicle.toyota.prius',        2, 650.0, 22.0),
        ('vehicle.audi.a2',             3, 655.0, 15.0),
        ('vehicle.citroen.c3',          1, 670.0, 20.0),
        ('vehicle.mercedes.coupe_2020', 2, 695.0, 20.0),
    ],
)

# ---------------------------------------------------------------------------------------
# S3 static obstacles: one lane closure per lane at different positions (north straight, westbound).
# Order of closures along the route: lane 2 (nearest) -> lane 3 (middle) -> lane 1 (farthest).
# Each closure starts at `s` and is `length` metres long. Adjacent shoulders are closed too.
# ---------------------------------------------------------------------------------------
S3 = dict(
    length=12.0,
    end_s=1170.0,
    closures=[
        dict(name='O1', lane=2, s=1050.0, kind='broken_car'),
        dict(name='O2', lane=3, s=1095.0, kind='barrier', close_shoulder='right'),
        dict(name='O3', lane=1, s=1140.0, kind='barrier', close_shoulder='left'),
    ],
)

# ---------------------------------------------------------------------------------------
# Evaluation (criteria.py, scoring.py)
#   DS = RC x 1 / (1 + 1.0 N_ped + 0.7 N_veh + 0.6 N_static + 0.05 N_lane)
#   RC = sections passed / 3 x 100   (sections end at the checkpoints below)
# ---------------------------------------------------------------------------------------
EVAL = dict(
    checkpoints=(240.0, 965.0),  # route s at the end of section 1 (past S1) and 2 (past S2); 3 = arrival
    time_limit=600.0,            # [s] whole route
    stall_seconds=60.0,          # end the run when the route progress is < stall_min_progress for this long
    stall_min_progress=5.0,      # [m]
    lane_margin=0.0,             # [m] a lane departure: vehicle centre outside the legal lanes (= at least half
    lane_debounce=1.0,           # [s]   the body out) for longer than this; brief crossings are not counted
    lane_release=1.0,            # [s] back inside this long ends the departure
    lane_repeat=3.0,             # [s] still outside: +1 lane departure every this many seconds
    route_deviation=30.0,        # [m] farther than this from the route ends the run (leaderboard InRouteTest)
    weights=dict(pedestrian=1.0, vehicle=0.7, static=0.6, lane=0.05),
    # the broken-down car of S3 is part of the static obstacle, not traffic
    static_vehicles=('vehicle.nissan.patrol',),
)
# contact with the road surface is not a collision (training env and evaluation alike)
IGNORED_COLLISIONS = ('static.road', 'static.roadline', 'static.ground')
