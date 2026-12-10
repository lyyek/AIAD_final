#!/usr/bin/env python
# Runs ONE agent in its own process (started by grading/runner.py with the agent's Python).
# The simulator lives in the other process: this process only receives the sensors dict of every step and
# sends back the action, exactly as in the TA grading. Files the agent opens with a path that does not exist
# here are looked up in the agent folder and files outside it cannot be read (grading/paths.py); models saved
# on a GPU load on a machine without CUDA (grading/torch_cpu.py). After an error in reset() / act() this process ends; the runner starts a new one.
#
# usage (internal): python worker.py <agent_dir> <host> <port> <authkey_hex> <actions.py> [<monitor.py>]

import os
import sys
import json
import importlib.util
import traceback
from multiprocessing.connection import Client


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def loaded_modules(agent_dir):
    """Top-level modules loaded from outside agent/ and the standard library (-> requirements.txt)."""
    own = os.path.realpath(agent_dir) + os.sep
    out = []
    for name, mod in list(sys.modules.items()):
        if '.' in name or name.startswith('_') or name in sys.stdlib_module_names or name in sys.builtin_module_names:
            continue
        f = getattr(mod, '__file__', None)
        if f and not os.path.realpath(f).startswith(own):
            out.append(name)
    return sorted(out)


def cpu_files(torch_cpu, agent_dir):
    """Model files loaded with map_location='cpu' (relative to the agent folder when inside it)."""
    own = os.path.realpath(agent_dir) + os.sep
    return [os.path.relpath(f, agent_dir).replace(os.sep, '/') if os.path.realpath(f).startswith(own) else f
            for f in torch_cpu.fixes()]


def load_agent_module(folder):
    # same as evaluate.load_agent_module
    if folder not in sys.path:
        sys.path.insert(0, folder)
    spec = importlib.util.spec_from_file_location('agent', os.path.join(folder, 'agent.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules['agent'] = module
    spec.loader.exec_module(module)
    return module


def main():
    agent_dir, host, port, key = sys.argv[1], sys.argv[2], int(sys.argv[3]), bytes.fromhex(sys.argv[4])
    here = os.path.dirname(os.path.abspath(__file__))
    if sys.path and os.path.abspath(sys.path[0] or '.') == here:
        sys.path.pop(0)                  # the agent must not import the grading files by accident
    to_action = load_file('_course_actions', sys.argv[5]).normalize   # same action check as the env
    paths = load_file('_grading_paths', os.path.join(here, 'paths.py'))
    torch_cpu = load_file('_grading_torch_cpu', os.path.join(here, 'torch_cpu.py'))
    torch_cpu.install()                  # torch.load of a GPU model without CUDA -> map_location='cpu'
    # optional hook of the TA grader (nothing in the agent is changed or restricted)
    monitor = load_file('_grading_monitor', sys.argv[6]).Monitor() if len(sys.argv) > 6 else None
    # files opened with a path that only worked on the student's PC are found in agent/; files outside agent/
    # cannot be read (they are not on the grading machine either)
    paths.install(agent_dir, block_outside=True,
                  allow=[here, os.path.dirname(sys.argv[5])] + ([sys.argv[6]] if len(sys.argv) > 6 else []))
    conn = Client((host, port), authkey=key)
    try:
        module = load_agent_module(agent_dir)
        # SENSORS as plain JSON, read before Agent() like evaluate.py (checked by the env in the other process)
        sensors = json.dumps(getattr(module, 'SENSORS', None),
                             default=lambda o: o.item() if hasattr(o, 'item') else str(o))
        agent = module.Agent(agent_dir)
        if monitor:
            monitor.after_load()
        conn.send(('ready', sensors))
    except BaseException:
        conn.send(('error', 'loading the agent failed:\n' + traceback.format_exc(),
                   {'loaded_modules': loaded_modules(agent_dir), 'path_fixes': paths.fixes(),
                    'cpu_fallback': cpu_files(torch_cpu, agent_dir), 'outside_reads': paths.blocked(),
                    'outside_imports': paths.blocked_imports()}))
        return
    stats = lambda: dict(monitor.stats() if monitor else {}, loaded_modules=loaded_modules(agent_dir),
                         path_fixes=paths.fixes(), cpu_fallback=cpu_files(torch_cpu, agent_dir),
                         outside_reads=paths.blocked(), outside_imports=paths.blocked_imports())
    while True:
        try:
            cmd, payload = conn.recv()
        except EOFError:
            return
        try:
            if cmd == 'reset':
                agent.reset()
                conn.send(('ok', None))
            elif cmd == 'act':
                token = monitor.before_act() if monitor else None
                notes = {}
                action = to_action(agent.act(payload), notes)   # NaN -> 0, unknown keys ignored (noted)
                conn.send(('ok', action, monitor.after_act(token) if monitor else None, notes))
            elif cmd == 'stats':
                conn.send(('ok', stats()))
            elif cmd == 'close':
                return
        except BaseException:
            conn.send(('error', '%s() failed:\n%s' % (cmd, traceback.format_exc()), stats()))
            return


if __name__ == '__main__':
    main()
