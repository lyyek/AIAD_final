"""Event log shared by the scenarios and criteria (stop detected, lane departure, spawns, ...).

The env clears it at every reset; info['events'] gives the events of each step.
Set VERBOSE = True to print every event.
"""
from srunner.scenariomanager.timer import GameTime

EVENTS = []
VERBOSE = False


def log(kind, **data):
    entry = dict(t=round(GameTime.get_time(), 2), kind=kind, **data)
    EVENTS.append(entry)
    if VERBOSE:
        print(f"[event] {entry}", flush=True)


def clear():
    EVENTS.clear()

