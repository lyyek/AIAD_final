#!/usr/bin/env python
# Runs the official evaluation of ONE submission exactly as the TAs grade it (shared by make_submission.py
# and the TA grader):
#   - only the agent/ folder is used: it is copied to an empty temporary folder first
#   - the agent runs in its own process (grading/worker.py) and only receives the sensors dict of every step
#   - time limits: Agent(folder) loading 600 s; reset() and the first act() of every run 60 s (warm-up);
#     every later act() 10 s
#   - an error / time limit in reset() or act() ends that run with the score reached so far (RC x IP at that
#     moment, end_reason 'agent_error'); the agent process is restarted (new Agent(folder)) for the next run
#   - if the agent process dies without a Python error (segfault, killed), loading / that run is repeated once
#   - loading errors (agent.py, Agent(folder), SENSORS) give 0 points
#   - the course and scoring are this release's evaluate.py / gym_carla (the TAs use the original release)

import os
import sys
import json
import time
import shutil
import zipfile
import tempfile
import threading
import subprocess
from multiprocessing.connection import Listener

COURSE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(COURSE, 'grading', 'worker.py')
ACTIONS = os.path.join(COURSE, 'gym_carla', 'envs', 'actions.py')

RUNS = 3
LOAD_TIMEOUT = 600.0
WARMUP_TIMEOUT = 60.0            # reset() and the first act() of every run (CUDA init, lazy loading)
ACT_TIMEOUT = 10.0
STUDENT_TIMEOUT = 3 * 3600.0     # the whole grading of one submission (TA side)
PYTHON = (3, 12)                 # Python of the grading environment (with CARLA 0.9.16)
RECEIPT = 'check_result.json'    # written into agent/ by make_submission.py


class AgentError(Exception):
    def __init__(self, msg, stats=None):
        super().__init__(msg)
        self.stats = stats or {}


class AgentCrash(AgentError):
    """The agent process ended without a Python error (segfault, killed, out of memory)."""


# ---- submission files ---------------------------------------------------------------------------
def locate_agent(path):
    """<path>/agent/agent.py, <path>/agent.py, or one wrapper folder deeper (e.g. a zip of a folder)."""
    for cand in (os.path.join(path, 'agent'), path):
        if os.path.isfile(os.path.join(cand, 'agent.py')):
            return cand
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in ('__pycache__', '__MACOSX'))
        if 'agent.py' in files:
            return root
    return None


def extract(zip_path, dest):
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    return dest


def agent_files(agent_dir):
    """{relative path: sha256} of the submitted files (without __pycache__ and the check receipt)."""
    import hashlib
    out = {}
    for root, dirs, files in os.walk(agent_dir):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__')
        for f in sorted(files):
            rel = os.path.relpath(os.path.join(root, f), agent_dir).replace(os.sep, '/')
            if rel == RECEIPT or f.endswith('.pyc'):
                continue
            with open(os.path.join(root, f), 'rb') as fh:
                out[rel] = hashlib.sha256(fh.read()).hexdigest()
    return out


def read_receipt(agent_dir):
    """The make_submission.py receipt in agent/: None if missing, else the receipt + 'changed' (files that
    differ from the checked ones)."""
    path = os.path.join(agent_dir, RECEIPT)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding='utf-8') as f:
            rec = json.load(f)
        checked = rec.get('files', {})
    except (ValueError, OSError, AttributeError):
        return {'status': 'unreadable', 'changed': []}
    now = agent_files(agent_dir)
    rec['changed'] = sorted(k for k in set(now) | set(checked) if now.get(k) != checked.get(k))
    return rec


# ---- the agent process --------------------------------------------------------------------------
def _exit_text(proc):
    try:
        code = proc.wait(3)
    except Exception:  # pylint: disable=broad-except
        code = None
    return 'the agent process ended without a Python error (exit code %s%s)' % (
        code, ', killed by signal %d' % -code if isinstance(code, int) and code < 0 else '')


class ProxyAgent:
    """Looks like an Agent to evaluate.run_once, forwards every call to the worker process."""

    def __init__(self, act_timeout, warmup_timeout=WARMUP_TIMEOUT):
        self.conn = self.proc = None
        self.act_timeout, self.warmup_timeout = act_timeout, warmup_timeout
        self.max_act_s = 0.0
        self.actions = []           # per run: list of actions
        self.steps = self.nn_steps = 0
        self.worker_stats = None
        self.first_act = True
        self._grading_notes = None  # action notes of the last act() (NaN replaced, unknown keys), see run_once

    def attach(self, conn, proc):
        self.conn, self.proc, self.worker_stats = conn, proc, None

    def _call(self, cmd, payload, timeout):
        t0 = time.time()
        try:
            self.conn.send((cmd, payload))
            if not self.conn.poll(timeout):
                raise AgentError('%s() did not answer within %.0f s' % (cmd, timeout))
            msg = self.conn.recv()
        except (EOFError, OSError):
            raise AgentCrash('%s(): %s' % (cmd, _exit_text(self.proc)))
        status, value = msg[0], msg[1]
        if status != 'ok':
            if len(msg) > 2:
                self.worker_stats = msg[2]
            raise AgentError(value)
        if cmd == 'act':
            if timeout == self.act_timeout:          # not the warm-up call (first act() of a run)
                self.max_act_s = max(self.max_act_s, time.time() - t0)
            self.steps += 1
            self.nn_steps += bool(msg[2])
            self._grading_notes = msg[3] if len(msg) > 3 else None
        return value

    def mark(self):
        """Counters at the start of a run (to drop a run that is repeated)."""
        return self.steps, self.nn_steps, self.max_act_s, len(self.actions)

    def undo(self, mark):
        self.steps, self.nn_steps, self.max_act_s, n = mark
        del self.actions[n:]

    def reset(self):
        self.actions.append([])
        self.first_act = True
        return self._call('reset', None, self.warmup_timeout)

    def act(self, sensors):
        timeout = self.warmup_timeout if self.first_act else self.act_timeout
        self.first_act = False
        a = self._call('act', sensors, timeout)
        self.actions[-1].append(a)
        return a

    def stats(self, ask=True):
        if ask:
            try:
                self.worker_stats = self._call('stats', None, self.act_timeout)
            except Exception:  # pylint: disable=broad-except
                pass                # the worker is gone / busy
        return dict(self.worker_stats or {})


def merge_stats(total, new):
    """Stats of several agent processes (restarts): lists are joined without duplicates."""
    for k, v in (new or {}).items():
        if isinstance(v, list) and isinstance(total.get(k), list):
            total[k] = total[k] + [x for x in v if x not in total[k]]
        else:
            total[k] = v
    return total


def start_worker(python, agent_dir, cwd, log, monitor=None, load_timeout=LOAD_TIMEOUT):
    key = os.urandom(16)
    listener = Listener(('127.0.0.1', 0), authkey=key)
    cmd = [python, WORKER, agent_dir, '127.0.0.1', str(listener.address[1]), key.hex(), ACTIONS]
    if monitor:
        cmd.append(monitor)
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}   # nothing outside agent/ on the path
    env['PYTHONIOENCODING'] = 'utf-8'          # prints of any character work (Windows consoles use e.g. cp949)
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    box = {}
    th = threading.Thread(target=lambda: box.setdefault('conn', listener.accept()), daemon=True)
    th.start()
    t_end = time.time() + load_timeout
    while th.is_alive() and time.time() < t_end and proc.poll() is None:
        th.join(0.2)
    listener.close()
    if 'conn' not in box:
        if proc.poll() is not None:
            raise AgentCrash('the agent process ended before it started (exit code %s): see the log' % proc.returncode)
        _kill(proc)
        raise AgentError('the agent process did not start within %.0f s' % load_timeout)
    conn = box['conn']
    try:
        if not conn.poll(max(t_end - time.time(), 1.0)):
            _kill(proc)
            raise AgentError('Agent(folder) did not finish loading within %.0f s' % load_timeout)
        msg = conn.recv()
    except (EOFError, OSError):
        raise AgentCrash('loading the agent failed: ' + _exit_text(proc))
    if msg[0] != 'ready':
        _kill(proc)
        raise AgentError(msg[1], msg[2] if len(msg) > 2 else None)
    value = msg[1]
    return conn, proc, value


def _kill(proc):
    proc.kill()
    try:
        proc.wait(10)                    # (Windows: the temporary copy can only be deleted after it ended)
    except subprocess.TimeoutExpired:
        pass


def stop_worker(conn, proc):
    try:
        conn.send(('close', None))
    except Exception:  # pylint: disable=broad-except
        pass
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        _kill(proc)


# ---- one submission -----------------------------------------------------------------------------
def _log(log, text):
    if hasattr(log, 'write'):
        log.write('\n[grading] %s\n' % text.rstrip())
        log.flush()


def run_submission(agent_dir, python=sys.executable, port=2000, host='localhost', runs=RUNS,
                   act_timeout=ACT_TIMEOUT, load_timeout=LOAD_TIMEOUT, log=None, monitor=None, verbose=True,
                   warmup_timeout=WARMUP_TIMEOUT):
    """Official evaluation of the agent folder `agent_dir` -> result dict (status, runs, mean_driving_score ...).
    status: 'ok' | 'load_error' (agent / SENSORS could not be loaded: 0 points) | 'agent_error' (an error / time
    limit in reset() / act(): that run ended early with its score so far; the details are in 'errors')."""
    if COURSE not in sys.path:
        sys.path.insert(0, COURSE)
    import numpy as np
    import evaluate as E
    from gym_carla.course import scoring
    from gym_carla.envs.sensors import SensorSpecError

    out = {'agent': os.path.abspath(agent_dir), 'runs': [], 'status': 'ok', 'error': None, 'errors': [],
           'restarts': 0}
    log = log or subprocess.DEVNULL
    tmp = tempfile.mkdtemp(prefix='submission_')
    stats = {}
    try:
        # only agent/ exists for the agent: an empty folder with a copy of it
        iso_agent = os.path.join(tmp, 'agent')
        shutil.copytree(agent_dir, iso_agent, ignore=shutil.ignore_patterns('__pycache__'))
        try:
            try:
                conn, proc, sensors_json = start_worker(python, iso_agent, tmp, log, monitor, load_timeout)
            except AgentCrash as e:         # died without a Python error while loading: one more try
                _log(log, 'loading: %s - trying again' % e)
                conn, proc, sensors_json = start_worker(python, iso_agent, tmp, log, monitor, load_timeout)
        except AgentError as e:
            _log(log, str(e))
            out.update(status='load_error', error=str(e), mean_driving_score=0.0, dynamic=e.stats)
            return out
        sensors = json.loads(sensors_json)
        out['sensors'] = sensors
        proxy = ProxyAgent(act_timeout, warmup_timeout)
        proxy.attach(conn, proc)
        try:
            env = E.make_eval_env(sensors, port=port, host=host)   # checks SENSORS like evaluate.py
        except SensorSpecError as e:
            stop_worker(conn, proc)
            out.update(status='load_error', error='SENSORS rejected: %s' % e, mean_driving_score=0.0)
            return out
        except Exception:                   # the simulator side failed: do not leave the agent process running
            stop_worker(conn, proc)
            raise
        alive = True
        try:
            n, repeated = 0, False
            while n < runs:
                if not alive:                      # a new agent process after an error in the last run
                    try:
                        try:
                            conn, proc, _ = start_worker(python, iso_agent, tmp, log, monitor, load_timeout)
                        except AgentCrash as e:     # died while loading again: one more try
                            _log(log, 'restart before run %d: %s - trying again' % (n + 1, e))
                            conn, proc, _ = start_worker(python, iso_agent, tmp, log, monitor, load_timeout)
                    except AgentError as e:
                        _log(log, 'restart before run %d: %s' % (n + 1, e))
                        out['errors'].append('run %d: restarting the agent failed: %s' % (n + 1, e))
                        out['status'] = 'agent_error'
                        merge_stats(stats, e.stats)
                        break                       # the remaining runs get 0 points
                    proxy.attach(conn, proc)
                    out['restarts'] += 1
                    alive = True
                t0 = time.time()
                fix = {}
                mark = proxy.mark()
                try:
                    sc = E.run_once(env, proxy, False, fix)
                except AgentError as e:
                    merge_stats(stats, proxy.worker_stats)
                    stop_worker(conn, proc)
                    alive = False
                    _log(log, 'run %d: %s' % (n + 1, e))
                    if isinstance(e, AgentCrash) and not repeated:
                        repeated = True
                        proxy.undo(mark)            # the repeated run replaces this one in the statistics
                        out['errors'].append('run %d: %s - the run is repeated once' % (n + 1, e))
                        if verbose:
                            print('Run %d | the agent process died (%s): repeating the run' % (n + 1, e), flush=True)
                        continue
                    core = env.unwrapped
                    sc = scoring.score_run(core.scenario, 'agent_error', core.time_step * core.dt)
                    last = str(e).strip().splitlines()
                    sc['agent_error'] = last[-1] if last else str(e)
                    out['status'] = 'agent_error'
                    out['errors'].append('run %d: %s' % (n + 1, str(e).strip()))
                sc.update(fix)
                sc['wall_s'] = round(time.time() - t0, 1)
                out['runs'].append(sc)
                if verbose:
                    E.print_run(n + 1, sc)
                n, repeated = n + 1, False
            if alive:
                merge_stats(stats, proxy.stats())
        finally:
            if alive:
                stop_worker(conn, proc)
            env.unwrapped.quit()
        out['dynamic'] = dict(stats, steps=proxy.steps, nn_steps=proxy.nn_steps)
        out['max_act_s'] = round(proxy.max_act_s, 3)
        out['_actions'] = proxy.actions
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if out['errors']:
        out['error'] = '\n'.join(out['errors'])
    # runs that could not be started (the agent could not be loaded again) count as 0 points
    scores = [r['driving_score'] for r in out['runs']] + [0.0] * (runs - len(out['runs']))
    out['mean_driving_score'] = float(np.mean(scores))
    return out
