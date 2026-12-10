#!/usr/bin/env python
# What act() / env.step() may return (the action space is free; the env applies it every 0.1 s):
#
#   [pedal, steering rate]        2 numbers in [-1, 1] (default, the PPO skeleton uses this)
#                                 pedal: + throttle / - brake, steering rate: change of the steering angle
#                                 (rate 1 adds 1.555 to the steering angle, which is in [-1, 1], per step)
#   {'throttle': 0..1, 'steer': -1..1, 'brake': 0..1, 'reverse': bool, 'hand_brake': bool}
#                                 direct vehicle control (any subset of the keys, missing = 0 / False);
#                                 e.g. a network that outputs a target steering angle uses 'steer'
#
# Values outside the range are clipped. A NaN / inf value becomes 0 (dict form: 0 / False) and unknown dict keys
# are ignored (make_submission.py warns about both). A wrong number of values or a non-number is an error. Any other action design (discrete actions, target steering angle, ...) is
# converted to one of these two forms inside act() directly (no PID / pure pursuit / Stanley / MPC controller).

import math

STEER_RATE_GAIN = 1.555
CONTROL_KEYS = ('throttle', 'steer', 'brake', 'reverse', 'hand_brake')


def _clip(v, lo, hi):
  return min(max(v, lo), hi)


def _number(v, what, notes):
  try:
    f = float(v)
  except (TypeError, ValueError):
    raise ValueError('action: %s must be a number, got %r' % (what, v))
  if not math.isfinite(f):
    if notes is not None:
      notes['nonfinite'] = True
    return 0.0
  return f


def normalize(action, notes=None):
  """act() output -> plain [pedal, steering rate] list or control dict (raises ValueError if invalid).
  notes (optional dict) gets 'nonfinite': True if a NaN / inf value was replaced by 0 and 'unknown': [keys ignored]."""
  if isinstance(action, dict):
    unknown = [str(k) for k in action if k not in CONTROL_KEYS]
    if unknown and notes is not None:
      notes['unknown'] = unknown
    out = {}
    for k, v in action.items():
      if k not in CONTROL_KEYS:
        continue
      v = v.item() if hasattr(v, 'size') and getattr(v, 'size', 1) == 1 and hasattr(v, 'item') else v
      if k in ('reverse', 'hand_brake'):
        if isinstance(v, float) and not math.isfinite(v):
          if notes is not None:
            notes['nonfinite'] = True
          v = False
        out[k] = bool(v)
      else:
        out[k] = _number(v, k, notes)
    return out
  if hasattr(action, 'detach'):                      # torch tensor
    action = action.detach().cpu().numpy()
  if hasattr(action, 'tolist'):                      # numpy array
    action = action.tolist()
  flat = []

  def walk(v):
    if isinstance(v, (list, tuple)):
      for x in v:
        walk(x)
    else:
      flat.append(v)
  walk(action)
  if len(flat) != 2:
    raise ValueError('action: expected [pedal, steering rate] (2 numbers) or a control dict, got %d values' % len(flat))
  return [_number(flat[0], 'pedal', notes), _number(flat[1], 'steering rate', notes)]


def to_control(action, current_steer):
  """-> (throttle, steer, brake, reverse, hand_brake, steer change of this step)."""
  a = normalize(action)
  if isinstance(a, dict):
    throttle = _clip(a.get('throttle', 0.0), 0.0, 1.0)
    brake = _clip(a.get('brake', 0.0), 0.0, 1.0)
    steer = _clip(a.get('steer', 0.0), -1.0, 1.0)
    return throttle, steer, brake, a.get('reverse', False), a.get('hand_brake', False), steer - current_steer
  pedal, rate = _clip(a[0], -1.0, 1.0), _clip(a[1], -1.0, 1.0)
  throttle, brake = (pedal, 0.0) if pedal >= 0 else (0.0, -pedal)
  steer = _clip(current_steer + rate * STEER_RATE_GAIN, -1.0, 1.0)
  return throttle, steer, brake, False, False, rate * STEER_RATE_GAIN
