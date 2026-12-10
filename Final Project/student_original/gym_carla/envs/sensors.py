#!/usr/bin/env python
# Sensors mounted on the ego vehicle, declared by the agent (SENSORS in agent/agent.py).
#
# The sensor set is free: any CARLA sensor (cameras, LiDARs, radar, GNSS, IMU, ...), any number, position
# and setting. Each entry of SENSORS is a dict:
#
#   {'name': 'front_cam',                 # key in the sensors dict (sensors['front_cam'])
#    'type': 'sensor.camera.rgb',         # CARLA blueprint id, or 'lidar_2d' (the course's 2D LiDAR)
#    'x': 1.3, 'y': 0.0, 'z': 2.3,        # mounting position on the ego [m] (x forward, y right, z up), default 0
#    'roll': 0, 'pitch': -5, 'yaw': 0,    # mounting rotation [deg], default 0
#    'attributes': {'image_size_x': 320, 'image_size_y': 240, 'fov': 90}}   # blueprint attributes (optional)
#
# Blueprints and attributes: https://carla.readthedocs.io/en/0.9.16/ref_sensors/
# What sensors[name] holds every step (numpy arrays, data of the current step):
#   lidar_2d                              (90,) float32 ranges [m], front -45..+45 deg (1 deg bins), 200 = nothing
#   sensor.camera.rgb (and other cameras) (H, W, 3) uint8 RGB
#   sensor.camera.depth                   (H, W) float32 depth [m]
#   sensor.camera.semantic_segmentation   (H, W) uint8 semantic tag
#   sensor.camera.optical_flow            (H, W, 2) float32
#   sensor.camera.dvs                     (N, 4) float64 events (x, y, t, polarity)
#   sensor.lidar.ray_cast                 (N, 4) float32 points (x, y, z, intensity) in the sensor frame
#   sensor.lidar.ray_cast_semantic        (N, 6) float32 (x, y, z, cos angle, object index, object tag)
#   sensor.other.radar                    (N, 4) float32 detections (velocity, azimuth, altitude, depth)
#   sensor.other.gnss                     (3,) float64 (latitude, longitude, altitude)
#   sensor.other.imu                      (7,) float32 (accelerometer xyz, gyroscope xyz, compass)
#   sensor.other.collision / lane_invasion / obstacle
#                                         list of the events of this step (dicts), [] if none
# LiDARs tick at the simulator rate, so by default they get rotation_frequency = 20 Hz (one full scan per
# simulator tick) unless you set it. Every other attribute keeps the CARLA default.
# More / larger sensors make training and evaluation slower (cameras also need rendering).

import math
import time
import threading

import numpy as np
import carla

TICK = 0.05

DEFAULT_SENSORS = [{'name': 'camera', 'type': 'sensor.camera.rgb', 'x': 1.3, 'z': 2.3, 'pitch': -5,
                    'attributes': {'image_size_x': 160, 'image_size_y': 120, 'fov': 90}}]   # = agent/agent.py
LIDAR_2D_MOUNT = {'x': 2.0, 'z': 0.5}
POSE_KEYS = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')
SPEC_KEYS = ('name', 'type', 'attributes') + POSE_KEYS
EVENT_TYPES = ('sensor.other.collision', 'sensor.other.lane_invasion', 'sensor.other.obstacle')


class SensorSpecError(ValueError):
  pass


def agent_sensor_specs(module):
  """SENSORS of an agent module (None if it has none -> DEFAULT_SENSORS)."""
  return getattr(module, 'SENSORS', None)


def validate_specs(specs, reserved=()):
  """Checks the structure of SENSORS (not the blueprints, see SensorRig) and returns a plain copy."""
  if specs is None:
    specs = DEFAULT_SENSORS
  if not isinstance(specs, (list, tuple)):
    raise SensorSpecError('SENSORS must be a list of dicts, got %s' % type(specs).__name__)
  out, names = [], set()
  for i, spec in enumerate(specs):
    if not isinstance(spec, dict):
      raise SensorSpecError('SENSORS[%d] must be a dict, got %s' % (i, type(spec).__name__))
    unknown = [k for k in spec if k not in SPEC_KEYS]
    if unknown:
      raise SensorSpecError('SENSORS[%d]: unknown key(s) %s (allowed: %s)' % (i, unknown, ', '.join(SPEC_KEYS)))
    name, typ = spec.get('name'), spec.get('type')
    if not isinstance(name, str) or not name:
      raise SensorSpecError('SENSORS[%d]: "name" must be a non-empty string' % i)
    if name in names:
      raise SensorSpecError('SENSORS: the name "%s" is used twice' % name)
    if name in reserved:
      raise SensorSpecError('SENSORS: the name "%s" is already a key of the sensors dict, choose another' % name)
    if not isinstance(typ, str) or not (typ == 'lidar_2d' or typ.startswith('sensor.')):
      raise SensorSpecError('SENSORS["%s"]: "type" must be "lidar_2d" or a CARLA sensor blueprint id '
                            '(e.g. "sensor.camera.rgb"), got %r' % (name, typ))
    clean = {'name': name, 'type': typ}
    for k in POSE_KEYS:
      if k in spec:
        try:
          clean[k] = float(spec[k])
        except (TypeError, ValueError):
          raise SensorSpecError('SENSORS["%s"]: "%s" must be a number, got %r' % (name, k, spec[k]))
        if not math.isfinite(clean[k]):
          raise SensorSpecError('SENSORS["%s"]: "%s" must be finite' % (name, k))
    attrs = spec.get('attributes', {}) or {}
    if not isinstance(attrs, dict):
      raise SensorSpecError('SENSORS["%s"]: "attributes" must be a dict' % name)
    if typ == 'lidar_2d' and attrs:
      raise SensorSpecError('SENSORS["%s"]: lidar_2d has fixed settings (no "attributes"); use '
                            '"sensor.lidar.ray_cast" for your own LiDAR' % name)
    clean['attributes'] = {str(k): str(v).lower() if isinstance(v, bool) else str(v) for k, v in attrs.items()}
    names.add(name)
    out.append(clean)
  return out


def needs_rendering(specs):
  return any(s['type'].startswith('sensor.camera.') for s in specs)


# ---- raw CARLA measurement -> numpy -------------------------------------------------------------
def _bgra(image):
  return np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)


def convert(typ, data):
  if typ == 'sensor.camera.depth':
    bgra = _bgra(data).astype(np.float32)
    return (bgra[:, :, 2] + bgra[:, :, 1] * 256.0 + bgra[:, :, 0] * 65536.0) / (256.0 ** 3 - 1) * 1000.0
  if typ == 'sensor.camera.semantic_segmentation':
    return _bgra(data)[:, :, 2].copy()
  if typ == 'sensor.camera.optical_flow':
    return np.frombuffer(data.raw_data, dtype=np.float32).reshape(data.height, data.width, 2).copy()
  if typ == 'sensor.camera.dvs':
    ev = np.frombuffer(data.raw_data, dtype=np.dtype([('x', np.uint16), ('y', np.uint16), ('t', np.int64),
                                                      ('pol', np.bool_)]))
    return np.stack([ev['x'], ev['y'], ev['t'], ev['pol']], axis=1).astype(np.float64)
  if typ.startswith('sensor.camera.'):
    return _bgra(data)[:, :, 2::-1].copy()                     # RGB (also instance segmentation, normals)
  if typ == 'sensor.lidar.ray_cast':
    return np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4).copy()
  if typ == 'sensor.lidar.ray_cast_semantic':
    p = np.frombuffer(data.raw_data, dtype=np.dtype([('x', np.float32), ('y', np.float32), ('z', np.float32),
                                                     ('cos', np.float32), ('idx', np.uint32), ('tag', np.uint32)]))
    return np.stack([p['x'], p['y'], p['z'], p['cos'], p['idx'], p['tag']], axis=1).astype(np.float32)
  if typ == 'sensor.other.radar':
    return np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4).copy()
  if typ == 'sensor.other.gnss':
    return np.array([data.latitude, data.longitude, data.altitude], dtype=np.float64)
  if typ == 'sensor.other.imu':
    a, g = data.accelerometer, data.gyroscope
    return np.array([a.x, a.y, a.z, g.x, g.y, g.z, data.compass], dtype=np.float32)
  if typ == 'sensor.other.collision':
    i = data.normal_impulse
    return {'other_actor': data.other_actor.type_id, 'normal_impulse': [i.x, i.y, i.z]}
  if typ == 'sensor.other.lane_invasion':
    return {'crossed_lane_markings': [str(m.type) for m in data.crossed_lane_markings]}
  if typ == 'sensor.other.obstacle':
    return {'other_actor': data.other_actor.type_id, 'distance': float(data.distance)}
  if hasattr(data, 'raw_data'):
    return np.frombuffer(data.raw_data, dtype=np.uint8).copy()
  return None


def lidar_2d_ranges(data):
  points = np.frombuffer(data.raw_data, dtype=np.dtype('f4')).reshape(-1, 4)
  distances = np.sqrt(points[:, 0]**2 + points[:, 1]**2)
  angles = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
  mask = (-45 <= angles) & (angles < 45)
  closest = np.full(90, 200.0, dtype=np.float32)
  idx = np.clip((angles[mask] + 45).astype(np.int64), 0, 89)   # float32 rounding can give 90
  np.minimum.at(closest, idx, distances[mask])
  return closest


def _check_value(name, key, value, typ):
  try:
    if typ == carla.ActorAttributeType.Int:
      ok = float(value) == int(float(value))
      if ok and key in ('image_size_x', 'image_size_y'):
        ok = int(float(value)) >= 1
    elif typ == carla.ActorAttributeType.Float:
      ok = math.isfinite(float(value))
    elif typ == carla.ActorAttributeType.Bool:
      ok = value in ('true', 'false', '1', '0')
    else:
      ok = True
  except ValueError:
    ok = False
  if not ok:
    raise SensorSpecError('SENSORS["%s"]: invalid value %r for "%s" (%s)' % (name, value, key, str(typ).split('.')[-1]))


# ---- the sensors of one episode -----------------------------------------------------------------
class SensorRig(object):
  """Spawns the declared sensors on the ego and keeps the latest data of each (callbacks run in another thread)."""

  def __init__(self, world, specs):
    self.world, self.specs = world, specs
    self.actors, self.data, self.frames, self.events = {}, {}, {}, {}
    self.lock = threading.Lock()     # event lists are appended in the callback thread
    self.wait_for = []               # sensors that deliver data every simulator tick (waited for each step)
    bl = world.get_blueprint_library()
    self.blueprints = {}
    for s in specs:
      typ = 'sensor.lidar.ray_cast' if s['type'] == 'lidar_2d' else s['type']
      found = bl.filter(typ)
      bp = next((b for b in found if b.id == typ), None)
      if bp is None:
        ids = sorted(b.id for b in bl.filter('sensor.*'))
        raise SensorSpecError('SENSORS["%s"]: unknown sensor type "%s". Available: %s' % (s['name'], typ, ', '.join(ids)))
      if s['type'] == 'lidar_2d':
        for k, v in (('points_per_second', '65536'), ('channels', '1'), ('range', '200'),
                     ('rotation_frequency', str(1.0 / TICK)), ('horizontal_fov', '360'),
                     ('dropoff_general_rate', '0'), ('upper_fov', '0.1'), ('lower_fov', '-0.1')):
          bp.set_attribute(k, v)
      else:
        if typ.startswith('sensor.lidar.') and 'rotation_frequency' not in s['attributes']:
          bp.set_attribute('rotation_frequency', str(1.0 / TICK))
        for k, v in s['attributes'].items():
          if not bp.has_attribute(k):
            names = sorted(a.id for a in bp if a.is_modifiable)
            raise SensorSpecError('SENSORS["%s"]: %s has no attribute "%s". Settable: %s'
                                  % (s['name'], typ, k, ', '.join(names)))
          _check_value(s['name'], k, v, bp.get_attribute(k).type)   # CARLA silently turns bad numbers into 0
          try:
            bp.set_attribute(k, v)
          except Exception as e:  # pylint: disable=broad-except
            raise SensorSpecError('SENSORS["%s"]: cannot set %s = %s (%s)' % (s['name'], k, v, e))
      self.blueprints[s['name']] = bp
      if typ not in EVENT_TYPES:
        tick = float(bp.get_attribute('sensor_tick').as_float()) if bp.has_attribute('sensor_tick') else 0.0
        if tick <= 0.0:
          self.wait_for.append(s['name'])

  def spawn(self, ego):
    for s in self.specs:
      pose = dict(LIDAR_2D_MOUNT) if s['type'] == 'lidar_2d' else {}
      pose.update({k: s[k] for k in POSE_KEYS if k in s})
      tf = carla.Transform(carla.Location(x=pose.get('x', 0.0), y=pose.get('y', 0.0), z=pose.get('z', 0.0)),
                           carla.Rotation(roll=pose.get('roll', 0.0), pitch=pose.get('pitch', 0.0), yaw=pose.get('yaw', 0.0)))
      name, typ = s['name'], s['type']
      self.frames[name] = -1
      if typ == 'lidar_2d':
        self.data[name] = np.full(90, 200.0, dtype=np.float32)
      elif typ in EVENT_TYPES:
        self.events[name] = []
      else:
        self.data[name] = None
      actor = self.world.spawn_actor(self.blueprints[name], tf, attach_to=ego)
      self.actors[name] = actor
      actor.listen(self._callback(name, typ))

  def _callback(self, name, typ):
    def cb(data):
      try:
        if typ == 'lidar_2d':
          self.data[name] = lidar_2d_ranges(data)
        elif typ in EVENT_TYPES:
          event = convert(typ, data)
          with self.lock:
            self.events[name].append(event)
        else:
          self.data[name] = convert(typ, data)
        self.frames[name] = data.frame
      except Exception as e:  # pylint: disable=broad-except
        print('sensor %s: could not read the data (%s)' % (name, e))
    return cb

  def ready(self, frame):
    return all(self.frames.get(n, -1) >= frame for n in self.wait_for)

  def wait(self, frame, timeout):
    t_end = time.time() + timeout
    while not self.ready(frame) and time.time() < t_end:
      time.sleep(0.001)
    return self.ready(frame)

  def missing(self, frame):
    return [n for n in self.wait_for if self.frames.get(n, -1) < frame]

  def read(self):
    """name -> data of the current step (event sensors: the events since the last read)."""
    out = {}
    for s in self.specs:
      n = s['name']
      if s['type'] in EVENT_TYPES:
        with self.lock:
          out[n], self.events[n] = self.events[n], []
      else:
        v = self.data.get(n)
        out[n] = None if v is None else np.array(v, copy=True)
    return out

  def destroy(self):
    for actor in self.actors.values():
      try:
        actor.stop()
        actor.destroy()
      except RuntimeError:
        pass
    self.actors = {}
