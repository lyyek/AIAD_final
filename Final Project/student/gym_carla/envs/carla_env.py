#!/usr/bin/env python
# Gym wrapper for the Town05 urban course with three scenarios (CARLA 0.9.16, Python 3.12, gym 0.25).
#   S1 pedestrians crossing / S2 slow traffic on the highway / S3 static obstacles (broken-down car, cones)
# Originally based on gym-carla by Jianyu Chen (MIT license).
#
# The course (route, scenarios, judging, scoring) lives in gym_carla/course/.
# The reward and the training termination are in gym_carla/envs/training.py (training only: change it freely,
# the evaluation never uses it).
#
# For TRAINING you may also change anything else in gym_carla/ (e.g. a curriculum with easier scenarios): you do
# not submit it. The official evaluation / TA grading always uses the ORIGINAL gym_carla/ and evaluate.py, so
# check your score with an unmodified copy (make_submission.py warns if this copy differs, except training.py).
#
# What the policy sees: every step the env builds self.sensors() = the ego's own state, the reference
# route and the ego's sensors. This dict is everything the policy may use.
# The sensors are chosen by the agent: SENSORS in agent/agent.py (see gym_carla/envs/sensors.py), passed as
# params['sensors'] (None = the default front camera).
#   params['obs_fn'] = None      -> reset() / step() return the sensors dict itself (official evaluation)
#   params['obs_fn'] = make_obs  -> reset() / step() return make_obs(sensors)        (training)
# The observation design (make_obs) lives in agent/agent.py, so training and evaluation always use the same one.

import os
import copy
import math
import datetime

import numpy as np
import gym
from gym import spaces
import carla
import py_trees

from leaderboard.utils.route_parser import RouteParser
from leaderboard.utils.route_manipulation import interpolate_trajectory
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.timer import GameTime

from gym_carla.course import config as C
from gym_carla.course import events, scoring
from gym_carla.course.geometry import full_route_geometry
from gym_carla.course.route_scenario import CourseRouteScenario, freeze_traffic_lights_green
from gym_carla.envs.sensors import SensorRig, validate_specs, needs_rendering
from gym_carla.envs import actions

norm = np.linalg.norm

# ---- Course constants (the official evaluation uses the original values) ----
TICK = 0.05                 # simulator time step [s]
TICKS_PER_STEP = 2          # one env step = 0.1 s
ROUTE_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'course', 'routes', 'town05_route.xml')
# segment: (start s [m], end s [m] or None = route end, time limit [s]); 'full' is the evaluation course
SEGMENTS = {
  'full': (0.0, None, C.EVAL['time_limit']),
  'S1': (0.0, 270.0, 120.0),      # route start .. through the S1 crosswalk
  'S2': (470.0, 965.0, 120.0),    # before the highway curve .. through S2
  'S3': (970.0, None, 60.0),      # ~80 m before the first obstacle .. route end
}
# keys of the sensors dict that are always there (sensor names in SENSORS must differ from these)
BASE_KEYS = ('speed', 'v_lat', 'a_long', 'a_lat', 'yaw_rate', 'steer', 'throttle', 'brake', 'x', 'y', 'yaw',
             'route_heading_error', 'route_distance', 'route_offset', 'route_preview', 'route_ahead', 'route_s', 'time')


class RenderObject(object):
  def __init__(self, width, height):
    import pygame
    init_image = np.random.randint(0, 255, (height, width, 3), dtype='uint8')
    self.surface = pygame.surfarray.make_surface(init_image.swapaxes(0, 1))


def pygame_callback(data, obj):
  import pygame
  img = np.reshape(np.copy(data.raw_data), (data.height, data.width, 4))
  img = img[:, :, :3]
  img = img[:, :, ::-1]
  obj.surface = pygame.surfarray.make_surface(img.swapaxes(0, 1))


class HUD(object):
  """Class for HUD text"""

  def __init__(self, width, height):
    import pygame
    self.dim = (width, height)
    mono = pygame.font.match_font('ubuntumono') or pygame.font.match_font('consolas')
    self._font_mono = pygame.font.Font(mono, 14)
    self._font_panel = pygame.font.Font(mono, 16)
    self._info_text = []
    self._panel = []

  def tick(self, env):
    ego = env.ego
    vel = ego.get_velocity()
    control = ego.get_control()
    self._info_text = [
      'Simulation time: % 12s' % datetime.timedelta(seconds=int(env.time_step * env.dt)),
      'Segment:         % 12s' % env.current_segment,
      'Route:     % 7.0f / %.0f m' % (env.s, env.route_length),
      'Speed:   % 15.0f km/h' % (3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)),
      '',
      ('Throttle:', control.throttle, 0.0, 1.0),
      ('Steer:', control.steer, -1.0, 1.0),
      ('Brake:', control.brake, 0.0, 1.0),
    ]
    self._panel = list(env.hud_panel)

  def render(self, display):
    import pygame
    info_surface = pygame.Surface((240, self.dim[1]))
    info_surface.set_alpha(100)
    display.blit(info_surface, (0, 0))
    v_offset = 4
    bar_h_offset = 100
    bar_width = 106
    for item in self._info_text:
      if isinstance(item, tuple):
        rect_border = pygame.Rect((bar_h_offset, v_offset + 8), (bar_width, 6))
        pygame.draw.rect(display, (255, 255, 255), rect_border, 1)
        fig = (item[1] - item[2]) / (item[3] - item[2])
        if item[2] < 0.0:
          rect = pygame.Rect((bar_h_offset + fig * (bar_width - 6), v_offset + 8), (6, 6))
        else:
          rect = pygame.Rect((bar_h_offset, v_offset + 8), (fig * bar_width, 6))
        pygame.draw.rect(display, (255, 255, 255), rect)
        item = item[0]
      if item:
        surface = self._font_mono.render(item, True, (255, 255, 255))
        display.blit(surface, (8, v_offset))
      v_offset += 18
    if self._panel:   # extra panel on the right (env.hud_panel: list of text or (text, (r, g, b)))
      width = 380
      panel = pygame.Surface((width, self.dim[1]))
      panel.set_alpha(130)
      display.blit(panel, (self.dim[0] - width, 0))
      v_offset = 8
      for item in self._panel:
        text, color = item if isinstance(item, tuple) else (item, (255, 255, 255))
        if text:
          display.blit(self._font_panel.render(text, True, color), (self.dim[0] - width + 10, v_offset))
        v_offset += 22


class _CachedRouteScenario(CourseRouteScenario):
  """Route scenario that reuses the interpolated route of the segment (route planning is slow)."""
  _cache = {}

  def _get_route(self, config):
    key = tuple((round(p.x, 2), round(p.y, 2)) for p in config.keypoints)
    if key not in self._cache:
      self._cache[key] = interpolate_trajectory(config.keypoints)
    gps_route, route = self._cache[key]
    self.gps_route = list(gps_route)
    # copies: RouteScenario moves route[0] up by 0.5 m when it spawns the ego
    self.route = [(carla.Transform(carla.Location(t.location.x, t.location.y, t.location.z),
                                   carla.Rotation(t.rotation.pitch, t.rotation.yaw, t.rotation.roll)), opt)
                  for t, opt in route]
    return self.route


class CarlaEnv(gym.Env):
  """An OpenAI gym wrapper for the CARLA Town05 urban course."""

  IGNORED_COLLISIONS = C.IGNORED_COLLISIONS   # contact with the road surface (same rule as the evaluation)

  def __init__(self, params):
    # parameters
    self.dt = TICK * TICKS_PER_STEP
    self.real_time = params.get('real_time', False)
    self.render_display = params.get('render', True)
    self.display_size = params.get('display_size', (1280, 720))
    self.sensor_specs = validate_specs(params.get('sensors'), reserved=BASE_KEYS)   # SENSORS of the agent
    self.mode = params.get('mode', 'train')                # 'train' or 'eval' (official evaluation)
    if self.mode != 'eval':
      from gym_carla.envs import training                    # reward / training termination (not used in eval)
      self.training = training
    self.segment = 'full' if self.mode == 'eval' else params.get('segment', 'full')
    self.mix = params.get('mix', {'S1': 0.3, 'S2': 0.3, 'S3': 0.2, 'full': 0.2})
    assert self.segment in SEGMENTS or self.segment == 'mix', 'segment: full | S1 | S2 | S3 | mix'
    self.rng = np.random.default_rng(params.get('seed', None))
    self.obs_fn = params.get('obs_fn', None)               # sensors dict -> observation (see the top of this file)

    self.scenario = self.ego = None
    self.collision_sensor = self.chase_sensor = self.rig = None
    self.frame = -1
    self.hud_panel = []          # extra text shown on the right of the pygame window (e.g. evaluate.py --render 1)
    self.time_step = 0
    self.end_reason = ''
    self.score = None

    self.action_space = spaces.Box(-1, 1, shape=(2,), dtype=np.float32)   # default form; a control dict also works
    self.observation_space = None   # set at the first reset() from the shape of obs_fn(sensors)
                                    # (libraries that read it when they are created, e.g. SB3: reset() once first)
    self.last_sensors = None

    # Connect to carla server and get world object
    print('connecting to Carla server...')
    self.client = carla.Client(params.get('host', 'localhost'), params.get('port', 2000))
    self.client.set_timeout(120.0)
    self.world = self.client.get_world()
    if not self.world.get_map().name.endswith(C.TOWN):
      print('loading %s ... (this takes a while)' % C.TOWN)
      self.world = self.client.load_world(C.TOWN, reset_settings=False)
    print('Carla server connected! (server %s)' % self.client.get_server_version())
    self.rig = SensorRig(self.world, self.sensor_specs)   # checks the blueprints / attributes of SENSORS now

    # synchronous mode, fixed time step (rendering only when a camera is used)
    self.use_camera = needs_rendering(self.sensor_specs)
    self.settings = self.world.get_settings()
    self.settings.synchronous_mode = True
    self.settings.fixed_delta_seconds = TICK
    self.settings.no_rendering_mode = not (self.render_display or self.use_camera)
    self.world.apply_settings(self.settings)
    self.tm_port = params.get('port', 2000) + 6000
    self.client.get_trafficmanager(self.tm_port).set_synchronous_mode(True)
    self.world.tick()
    # a previous run that crashed (or was killed) can leave its actors alive
    self._clear_all_actors(['sensor.*', 'vehicle.*', 'walker.*', 'controller.*', 'static.prop.*'])
    freeze_traffic_lights_green(self.world)
    self.map = self.world.get_map()
    self.geom = full_route_geometry(self.map)
    self.route_length = self.geom.length

    # one route configuration per segment
    full_config = RouteParser.parse_routes_file(ROUTE_XML)[0]
    self.segment_cfg = {}
    for name, (start_s, end_s, limit) in SEGMENTS.items():
      cfg = copy.copy(full_config)
      if start_s > 0:
        start_loc = self.geom.transform_at(start_s).location
        rest = [p for p in full_config.keypoints if self.geom.project(p)[0] > start_s + 5.0]
        cfg.keypoints = [start_loc] + rest
      cfg.repetition_index = 0
      self.segment_cfg[name] = (cfg, end_s if end_s is not None else self.geom.length - 2.0, limit)

    # pygame window (only if render=True)
    if self.render_display:
      import pygame
      pygame.init()
      pygame.font.init()
      self.clock = pygame.time.Clock()
      self.image_w, self.image_h = self.display_size
      self.renderObject = RenderObject(self.image_w, self.image_h)
      self.hud = HUD(self.image_w, self.image_h)
      self.gameDisplay = pygame.display.set_mode((self.image_w, self.image_h), pygame.HWSURFACE | pygame.DOUBLEBUF)
      pygame.display.set_caption('CARLA final project')
      self.gameDisplay.fill((0, 0, 0))
      pygame.display.flip()

  # ------------------------------------------------------------------------------------------------
  # episode handling
  # ------------------------------------------------------------------------------------------------
  def _destroy_episode(self):
    for sensor in (self.collision_sensor, self.chase_sensor):
      if sensor is not None:
        try:
          sensor.stop()
          sensor.destroy()
        except RuntimeError:
          pass
    self.collision_sensor = self.chase_sensor = None
    if self.rig is not None:
      self.rig.destroy()
    if self.scenario is not None:
      try:
        self.scenario.terminate()
      except Exception:  # pylint: disable=broad-except
        pass
      self.scenario.remove_all_actors()
      self.scenario = None
    CarlaDataProvider.cleanup()
    self.world.tick()

  def reset(self, seed=None, options=None):
    self._destroy_episode()
    events.clear()
    bb = py_trees.blackboard.Blackboard()
    for k in list(getattr(bb, '__dict__', {}).keys()):
      delattr(bb, k)
    CarlaDataProvider.set_client(self.client)
    CarlaDataProvider.set_world(self.world)
    CarlaDataProvider.set_traffic_manager_port(self.tm_port)
    GameTime.restart()

    seg = self.segment
    if seg == 'mix':
      names = list(self.mix)
      p = np.array([self.mix[n] for n in names], dtype=np.float64)
      seg = names[int(self.rng.choice(len(names), p=p / p.sum()))]
    self.current_segment = seg
    config, self.end_s, self.time_limit = self.segment_cfg[seg]

    # the ego vehicle and the scenario actors are spawned by the route scenario
    self.scenario = _CachedRouteScenario(world=self.world, config=config, debug_mode=0)
    self.ego = self.scenario.ego_vehicles[0]

    self.collision_hist = []
    bl = self.world.get_blueprint_library()
    self.collision_sensor = self.world.spawn_actor(bl.find('sensor.other.collision'), carla.Transform(), attach_to=self.ego)
    def get_collision_hist(event):
      if not event.other_actor.type_id.startswith(self.IGNORED_COLLISIONS):
        self.collision_hist.append(event.other_actor.type_id)
    self.collision_sensor.listen(get_collision_hist)
    self.rig.spawn(self.ego)
    if self.render_display:
      import pygame
      cam_bp = bl.find('sensor.camera.rgb')
      cam_bp.set_attribute('image_size_x', str(self.image_w))
      cam_bp.set_attribute('image_size_y', str(self.image_h))
      self.chase_sensor = self.world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=-9.0, z=4.5), carla.Rotation(pitch=-12)),
                                                 attach_to=self.ego)
      self.chase_sensor.listen(lambda image: pygame_callback(image, self.renderObject))

    # reference route of this episode (world x, y) and its arc length
    self.route_xy = np.array([[t.location.x, t.location.y] for t, _ in self.scenario.route], dtype=np.float64)
    self.route_arclen = np.concatenate([[0.0], np.cumsum(norm(np.diff(self.route_xy, axis=0), axis=1))])
    self.route_idx = 0

    self.time_step = 0
    self.end_reason = ''
    self.score = None
    self.hint = None
    self._tick()
    self._wait_sensors(first=True)
    self.s = self.prev_s = self._route_s()
    self.stall_anchor = (self.s, 0.0)
    self.new_events = []
    return self._observe()

  def _wait_sensors(self, first=False):
    """Sensor callbacks run in another thread: wait until the data of the last tick arrived, so every
    observation holds the data of the current frame (deterministic, also on slow machines)."""
    for _ in range(10 if first else 1):
      if self.rig.wait(self.frame, 1.0 if first else 2.0) or not first:
        return
      self._tick()
    raise RuntimeError('no data from the sensor(s) %s (restart the CARLA server)' % self.rig.missing(self.frame))

  def _tick(self):
    self.frame = self.world.tick()
    GameTime.on_carla_tick(self.world.get_snapshot().timestamp)
    CarlaDataProvider.on_carla_tick()
    self.scenario.scenario_tree.tick_once()

  def _route_s(self):
    """Progress along the full course [m] (used for the reward / termination, not an observation)."""
    s, self.hint, _ = self.geom.project(self.ego.get_location(), self.hint)
    return s

  def step(self, action):
    # action: [pedal, steering rate] or a direct control dict (see gym_carla/envs/actions.py)
    throttle, steer, brake, reverse, hand_brake, steer_rate = actions.to_control(action, self.ego.get_control().steer)
    control = carla.VehicleControl(throttle=throttle, steer=steer, brake=brake, reverse=reverse, hand_brake=hand_brake)

    n_events = len(events.EVENTS)
    for _ in range(TICKS_PER_STEP):
      self.ego.apply_control(control)
      self._tick()
    self._wait_sensors()
    self.time_step += 1
    self.prev_s, self.s = self.s, self._route_s()
    self.new_events = [e['kind'] for e in events.EVENTS[n_events:]]
    obs = self._observe()

    if self.render_display:
      self._render_frame()

    self.step_reward = 0.0
    if self.mode != 'eval':
      self.step_reward = float(self.training.get_reward(self, steer_rate))   # gym_carla/envs/training.py
    done = self._terminal()

    info = {'time_step': self.time_step, 'end_reason': self.end_reason, 'segment': self.current_segment,
            's': self.s, 'events': self.new_events, 'score': self.score}
    return (obs, self.step_reward, done, copy.deepcopy(info))

  def _render_frame(self):
    import pygame
    pygame.event.pump()
    self.hud.tick(self)
    if self.real_time:
      self.clock.tick_busy_loop(1.0 / self.dt)
    self.gameDisplay.blit(self.renderObject.surface, (0, 0))
    self.hud.render(self.gameDisplay)
    pygame.display.flip()

  def render(self, mode='human'):
    pass

  # ------------------------------------------------------------------------------------------------
  # route helpers
  # ------------------------------------------------------------------------------------------------
  def compared_to_ref_path(self, location, yaw):
    """Returns (heading error to the path [deg], distance to the path [m], closest route index)."""
    lo, hi = max(self.route_idx - 20, 0), min(self.route_idx + 200, len(self.route_xy) - 1)
    d2 = (self.route_xy[lo:hi, 0] - location[0])**2 + (self.route_xy[lo:hi, 1] - location[1])**2
    closest = lo + int(np.argmin(d2))
    self.route_idx = closest
    p1 = self.route_xy[closest]
    ahead = int(np.searchsorted(self.route_arclen, self.route_arclen[closest] + 3.0))
    p2 = self.route_xy[min(max(ahead, closest + 1), len(self.route_xy) - 1)]
    direction = np.degrees(np.arctan2((p2[1] - p1[1]), (p2[0] - p1[0]))) - yaw  # Direction where the path is heading.
    direction = (direction + 180.0) % 360.0 - 180.0
    v = p2 - p1
    w = p1 - np.array([location[0], location[1]])
    d = abs(v[0] * w[1] - v[1] * w[0]) / max(norm(v), 1e-6)   # Distance between line (p1, p2) and the vehicle.
    return direction, d, closest

  def route_preview(self, distances=(10, 20, 30, 40, 50)):
    """Heading change of the route [deg] at the given distances ahead of the closest route point."""
    i0 = self.route_idx
    yaw0 = self._route_heading(i0)
    out = []
    for dist in distances:
      i = int(np.searchsorted(self.route_arclen, self.route_arclen[i0] + dist))
      out.append((self._route_heading(min(i, len(self.route_xy) - 2)) - yaw0 + 180.0) % 360.0 - 180.0)
    return np.array(out, dtype=np.float32)

  def _route_heading(self, i):
    i = min(i, len(self.route_xy) - 2)
    d = self.route_xy[i + 1] - self.route_xy[i]
    return math.degrees(math.atan2(d[1], d[0]))

  def _vehicle_kinematics(self):
    transform = self.ego.get_transform()
    yaw = transform.rotation.yaw
    velocity = self.ego.get_velocity()
    acceleration = self.ego.get_acceleration()
    theta = math.radians(yaw)
    # longitudinal velocity & acceleration (parallel to vehicle heading)
    v_long = velocity.x * math.cos(theta) + velocity.y * math.sin(theta)
    a_long = acceleration.x * math.cos(theta) + acceleration.y * math.sin(theta)
    # lateral velocity & acceleration (perpendicular to vehicle heading)
    v_lat = velocity.x * math.sin(theta) - velocity.y * math.cos(theta)
    a_lat = acceleration.x * math.sin(theta) - acceleration.y * math.cos(theta)
    return transform, yaw, v_long, v_lat, a_long, a_lat

  # ------------------------------------------------------------------------------------------------
  # sensors / reward / termination
  # ------------------------------------------------------------------------------------------------
  def sensors(self):
    """Everything the policy may use: the ego's own state, the reference route and the ego's sensors.
    Other actors (pedestrians, vehicles, cones, ...) are only visible through the sensors of SENSORS."""
    transform, yaw, v_long, v_lat, a_long, a_lat = self._vehicle_kinematics()
    loc = transform.location
    heading_error, distance, closest = self.compared_to_ref_path([loc.x, loc.y], yaw)
    control = self.ego.get_control()
    out = {
      # ego state
      'speed': v_long,                       # [m/s] along the heading
      'v_lat': v_lat,                        # [m/s]
      'a_long': a_long, 'a_lat': a_lat,      # [m/s^2]
      'yaw_rate': self.ego.get_angular_velocity().z,   # [deg/s]
      'steer': control.steer, 'throttle': control.throttle, 'brake': control.brake,   # current command
      'x': loc.x, 'y': loc.y, 'yaw': yaw,    # pose [m, m, deg] (CARLA world frame)
      # reference route
      'route_heading_error': heading_error,  # [deg] route direction - ego heading
      'route_distance': distance,            # [m] distance to the route (unsigned)
      'route_offset': self._route_offset(loc, closest),   # [m] signed distance to the route (+ = ego right of it)
      'route_preview': self.route_preview(), # (5,) heading change of the route [deg] 10..50 m ahead
      'route_ahead': self.route_ahead(),     # (10, 2) route points 5..50 m ahead in the ego frame [m] (x fwd, y right)
      'route_s': self.s,                     # [m] progress along the course (0 .. route_length)
      'time': self.time_step * self.dt,      # [s] since the episode start
    }
    out.update(self.rig.read())              # the sensors of SENSORS: sensors[name] (see gym_carla/envs/sensors.py)
    return out

  def _observe(self):
    """Sensors of the current step -> what reset() / step() return."""
    self.last_sensors = self.sensors()
    if self.obs_fn is None:
      return self.last_sensors
    obs = np.asarray(self.obs_fn(self.last_sensors), dtype=np.float32)
    if self.observation_space is None:
      self.observation_space = spaces.Box(-np.inf, np.inf, shape=obs.shape, dtype=np.float32)
    return obs

  def _route_offset(self, loc, closest):
    i = min(closest, len(self.route_xy) - 2)
    d = self.route_xy[i + 1] - self.route_xy[i]
    w = np.array([loc.x, loc.y]) - self.route_xy[i]
    return float((d[0] * w[1] - d[1] * w[0]) / max(norm(d), 1e-6))   # CARLA is left-handed: + = right

  def route_ahead(self, distances=(5, 10, 15, 20, 25, 30, 35, 40, 45, 50)):
    """Route points at the given distances ahead of the closest route point, in the ego frame [m]."""
    tf = self.ego.get_transform()
    th = math.radians(tf.rotation.yaw)
    c, s = math.cos(th), math.sin(th)
    out = []
    for dist in distances:
      i = min(int(np.searchsorted(self.route_arclen, self.route_arclen[self.route_idx] + dist)), len(self.route_xy) - 1)
      dx, dy = self.route_xy[i, 0] - tf.location.x, self.route_xy[i, 1] - tf.location.y
      out.append((dx * c + dy * s, -dx * s + dy * c))
    return np.array(out, dtype=np.float32)

  def _terminal(self):
    """Calculate whether to terminate the current episode."""
    now = self.time_step * self.dt
    if self.s > self.stall_anchor[0] + C.EVAL['stall_min_progress']:
      self.stall_anchor = (self.s, now)
    status = self.scenario.scenario_tree.status

    # ===================== Official evaluation (graded with the original code) =====================
    # Collisions are counted but do not end the run; the run ends at the goal, after 600 s, after 60 s
    # without route progress, or 30 m away from the route.
    if self.mode == 'eval':
      reason = None
      if self.s >= self.end_s:
        reason = 'goal'
      elif now >= C.EVAL['time_limit']:
        reason = 'time_limit'
      elif status == py_trees.common.Status.FAILURE:
        reason = 'no_progress' if 'stalled' in [e['kind'] for e in events.EVENTS] else 'route_deviation'
      if reason is None:
        return False
      self.end_reason = reason
      self.score = scoring.score_run(self.scenario, reason, now)
      return True
    # ================================================================================

    # training: gym_carla/envs/training.py (free to change)
    return self.training.is_terminal(self, now, status == py_trees.common.Status.FAILURE)

  # ------------------------------------------------------------------------------------------------
  def quit(self):
    self._destroy_episode()
    # Return the server to asynchronous mode; otherwise CARLA freezes waiting for ticks.
    self.settings.synchronous_mode = False
    self.settings.fixed_delta_seconds = None
    self.settings.no_rendering_mode = False
    self.world.apply_settings(self.settings)
    self.client.get_trafficmanager(self.tm_port).set_synchronous_mode(False)
    if self.render_display:
      import pygame
      pygame.quit()

  def close(self):
    self.quit()

  def _clear_all_actors(self, actor_filters):
    """Clear specific actors."""
    actors = [a for f in actor_filters for a in self.world.get_actors().filter(f)]
    if actors:
      self.client.apply_batch_sync([carla.command.DestroyActor(a) for a in actors])
      self.world.tick()

  def get_score(self):
    """Official score of the last run (mode='eval' only), see gym_carla/course/scoring.py."""
    return self.score
