#!/usr/bin/env python
# Final check of your submission: run it ONCE right before you submit (use evaluate.py while developing).
#
#   python make_submission.py --name 20241234_GildongHong   # checks agent/ and writes the submission zip
#   python make_submission.py --runs 1        # quicker, but the grading uses 3 runs
#
# (start the CARLA server first, like for evaluate.py)
#
# What it does (grading/runner.py, the same code as the TA grading):
#   1. takes ONLY the agent/ folder (copied to an empty temporary folder): anything outside agent/ (train_rl.py,
#      your modified gym_carla/, model files elsewhere ...) is not there, as in the grading
#   2. runs your agent in its own process: Agent(folder) must load within 600 s, reset() and the first act() of
#      a run must answer within 60 s, every later act() within 10 s, act() must return a valid action
#      (gym_carla/envs/actions.py). An error there ends that run with the score so far (the next run starts
#      with a new Agent(folder)); a loading error gives 0 points
#   3. drives the full course 3 times with your SENSORS and prints the Driving Score
#   4. writes agent/requirements.txt: the packages your agent used, with the versions on this PC
#      (the TAs install exactly these for your agent; lines you add yourself are kept)
#   5. writes agent/check_result.json: the result, the scores and a fingerprint of your agent/ files
#   6. writes the submission zip submission/<name>.zip (the agent/ folder exactly as checked): upload this file
# Before driving it warns about common problems: imports from outside agent/, another Python version, a modified
# course. Files your agent opens with a path that only works on your PC (e.g. 'model.pth' relative to another
# folder, an absolute path, '\', other upper / lower case) are found in agent/ by the evaluation; it tells you which.
# Files and modules OUTSIDE agent/ cannot be used at all (as on the grading machine), even if they exist on your
# PC (installed packages are fine).
# agent/training/: put the code you trained with there (train_rl.py, your reward in training.py, your own scripts).
# It is submitted for the TAs to review but not run: the checks above skip it (it may import gym_carla, ...).
#
# Then upload submission/<student id>_<name>.zip. If you change anything in agent/ afterwards, run this check again
# (it writes the zip again).

import os
import re
import ast
import sys
import json
import time
import hashlib
import argparse
import tempfile
import warnings as pywarnings
import subprocess
import traceback
import platform
import importlib.util
import importlib.metadata

from grading import runner

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, 'grading', 'MANIFEST.json')
REQ_HEADER = '# Written by make_submission.py'
REQ_OWN = '# added by you'
NOT_REQUIRED = {'carla', 'pip', 'setuptools', 'wheel'}   # part of the grading environment itself
DEFAULT_NAME = 'studentid_name'
ZIP_DIR = os.path.join(HERE, 'submission')


def warn(msg):
    print('  [WARNING] ' + msg)


def norm(name):
    return re.sub(r'[-_.]+', '-', name).lower()


# ---- checks before driving ----------------------------------------------------------------------
TRAINING_DIR = 'training'      # agent/training/: the code you trained with (submitted for review, not run when grading)
TRAINING_DATA_EXT = ('.pth', '.pt', '.ckpt', '.onnx', '.h5', '.pkl', '.pickle', '.npz', '.npy', '.zip', '.tar',
                     '.gz', '.mp4', '.avi', '.png', '.jpg', '.jpeg')
TRAINING_MAX_MB = 20


def python_files(agent_dir):
    """.py files of the agent, without agent/training/ (training code: it imports the release, gym_carla, ...)"""
    for root, dirs, files in os.walk(agent_dir):
        dirs[:] = [d for d in dirs if d != '__pycache__' and not (root == agent_dir and d == TRAINING_DIR)]
        for f in files:
            if f.endswith('.py'):
                yield os.path.join(root, f)


def parse(path):
    try:
        with open(path, encoding='utf-8') as f, pywarnings.catch_warnings():
            pywarnings.simplefilter('ignore')          # e.g. SyntaxWarning: invalid escape sequence (Python prints it on import)
            return ast.parse(f.read(), path)
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return None


def local_names(agent_dir):
    return {os.path.splitext(f)[0] for f in os.listdir(agent_dir)
            if f.endswith('.py') or os.path.isdir(os.path.join(agent_dir, f))}


def imported_modules(agent_dir):
    """{top-level module: file} imported by the code in agent/ (without agent/'s own modules)."""
    local = local_names(agent_dir)
    imported = {}
    for path in python_files(agent_dir):
        tree = parse(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for n in names:
                top = n.split('.')[0]
                if top not in local and top not in sys.stdlib_module_names:
                    imported.setdefault(top, os.path.relpath(path, agent_dir))
    return imported


def check_python():
    if sys.version_info[:2] != runner.PYTHON:
        warn('this is Python %d.%d, the grading uses Python %d.%d: use %d.%d so that your packages install the same '
             'way' % (sys.version_info[:2] + runner.PYTHON + runner.PYTHON))
        return 1
    return 0


def findable(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):            # e.g. __main__ (no spec)
        return True


def check_imports(agent_dir):
    n = 0
    for mod, where in sorted(imported_modules(agent_dir).items()):
        if os.path.exists(os.path.join(HERE, mod + '.py')) or os.path.isdir(os.path.join(HERE, mod)):
            warn('%s imports "%s" from outside agent/: it is not there when grading (copy what you need into agent/)'
                 % (where, mod))
            n += 1
        elif not findable(mod):
            warn('%s imports "%s", which is not installed here' % (where, mod))
            n += 1
    return n


# /Game/... and /Engine/... are Unreal asset names (CARLA blueprints, meshes), not files
ABS_PATH = re.compile(r'^(~[\\/]|[A-Za-z]:[\\/]|/(?!dev/|proc/|sys/|Game/|Engine/|tmp/?$)[^/\s]+/)')
ABS_PATH_SHOWN = 3                                # per file: the rest is one summary line


def check_abs_paths(agent_dir):
    """Absolute paths written in the agent's code: a file outside agent/ is not there when grading, and a loader
    written in C/C++ (cv2.imread, onnxruntime, torch.jit.load) is not redirected to agent/."""
    n = 0
    for path in python_files(agent_dir):
        tree = parse(path)
        if tree is None:
            continue
        hits = sorted((node.lineno, node.value) for node in ast.walk(tree)
                      if isinstance(node, ast.Constant) and isinstance(node.value, str) and '\n' not in node.value
                      and len(node.value) < 300 and ABS_PATH.match(node.value))
        rel = os.path.relpath(path, agent_dir)
        for lineno, value in hits[:ABS_PATH_SHOWN]:
            warn('%s line %d uses the absolute path "%s": it only exists on your PC. Put the file in agent/ and '
                 'use os.path.join(folder, ...)' % (rel, lineno, value))
            n += 1
        if len(hits) > ABS_PATH_SHOWN:
            warn('... and %d more absolute paths in %s' % (len(hits) - ABS_PATH_SHOWN, rel))
            n += 1
    return n


def check_training_code(agent_dir):
    """agent/training/ should hold the code you trained with (and only code)."""
    folder = os.path.join(agent_dir, TRAINING_DIR)
    py, data, size = 0, [], 0
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for f in files:
            full = os.path.join(root, f)
            size += os.path.getsize(full)
            if f.endswith('.py') or f.endswith('.ipynb'):
                py += 1
            elif f.lower().endswith(TRAINING_DATA_EXT):
                data.append(os.path.relpath(full, agent_dir))
    n = 0
    if not py:
        warn('agent/%s/ has no code: put the code you trained with there (e.g. your train_rl.py, '
             'gym_carla/envs/training.py, collect_data.py and your own scripts)' % TRAINING_DIR)
        n += 1
    if data:
        warn('agent/%s/ should hold code only, not models, data or logs: %s%s'
             % (TRAINING_DIR, ', '.join(data[:3]), ' ...' if len(data) > 3 else ''))
        n += 1
    elif size > TRAINING_MAX_MB * 1e6:
        warn('agent/%s/ is %.0f MB: it should hold code only (no data, logs or checkpoints)' % (TRAINING_DIR, size / 1e6))
        n += 1
    return n


def check_syntax(agent_dir):
    n = 0
    for path in python_files(agent_dir):
        if parse(path) is None:
            warn('%s cannot be parsed (syntax error?)' % os.path.relpath(path, agent_dir))
            n += 1
    return n


def report_path_fixes(fixes):
    """Files the agent opened with a path that does not exist in the grading folder; the evaluation found them
    in agent/ (grading/paths.py). Fine for the grading, but a path relative to `folder` is safer."""
    for used, found in fixes:
        warn('your agent opened "%s": not there when grading, found as agent/%s instead (this works, but '
             'os.path.join(folder, ...) is safer)' % (used, found))
    return len(fixes)


def report_outside(paths_read, imports):
    """Files / modules outside agent/ the agent tried to use: they are not there when grading, so they were blocked."""
    for p in paths_read:
        warn('your agent tried to read "%s", which is outside agent/: files outside agent/ are not available when '
             'grading, so it was treated as missing. Put it in agent/ and load it with os.path.join(folder, ...)' % p)
    for mod, where in imports:
        warn('your agent imported "%s" from %s, outside agent/ and the installed packages: it is not available when '
             'grading, so the import failed. Copy it into agent/' % (mod, where))
    return len(paths_read) + len(imports)


def report_action_fixes(res):
    """act() outputs the evaluation repaired, and models loaded on the CPU because they hold CUDA tensors."""
    n = 0
    nan = sum(r.get('nan_steps', 0) for r in res.get('runs', []))
    if nan:
        warn('act() returned NaN / inf in %d steps: those values were used as 0 (check your network / '
             'normalization)' % nan)
        n += 1
    keys = sorted({k for r in res.get('runs', []) for k in r.get('ignored_keys', [])})
    if keys:
        warn('act() returned unknown key(s) %s: ignored (allowed: %s)' % (', '.join(keys), ', '.join(
            ('throttle', 'steer', 'brake', 'reverse', 'hand_brake'))))
        n += 1
    if res.get('status') == 'ok':
        for e in res.get('errors', []):        # a run repeated after the agent process died
            warn(e.strip().splitlines()[0])
            n += 1
    for f in res.get('dynamic', {}).get('cpu_fallback', []):
        warn("%s holds CUDA tensors and was loaded with map_location='cpu' because CUDA is not available here. The "
             "grading machine has a GPU: without map_location it loads on the GPU there. Load it with "
             "torch.load(..., map_location='cpu') (or move the model and its inputs to one device yourself)" % f)
        n += 1
    return n


def file_hash(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_course():
    """Files used by the evaluation that differ from the original release."""
    if not os.path.isfile(MANIFEST):
        warn('grading/MANIFEST.json is missing: cannot tell whether this release copy is unmodified')
        return ['grading/MANIFEST.json']
    with open(MANIFEST) as f:
        manifest = json.load(f)
    changed = [p for p, h in sorted(manifest.items())
               if not os.path.isfile(os.path.join(HERE, p)) or file_hash(os.path.join(HERE, p)) != h]
    if changed:
        warn('this copy of the release differs from the original in files used by the evaluation:\n'
             '      %s\n      The TAs grade with the original files, so the score below may differ from theirs. '
             'Run this check in an unmodified copy of the release.' % '\n      '.join(changed))
    return changed


def size_mb(agent_dir):
    total = 0
    for root, _, files in os.walk(agent_dir):
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return total / 1e6


# ---- requirements.txt ---------------------------------------------------------------------------
def module_distributions():
    """{top-level module: [pip packages]} (like importlib.metadata.packages_distributions of Python >= 3.11, which
    also looks at the installed files when a package has no top_level.txt)."""
    out = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata['Name']
        if not name:
            continue
        tops = set((dist.read_text('top_level.txt') or '').split())
        for f in dist.files or []:
            parts = f.parts
            if len(parts) > 1 and not parts[0].endswith(('.dist-info', '.egg-info', '.data')) and parts[0] != '..':
                tops.add(parts[0])
            elif len(parts) == 1 and f.suffix in ('.py', '.so', '.pyd'):
                tops.add(parts[0].split('.')[0])
        tops.add(name.replace('-', '_'))
        for t in tops:
            out.setdefault(t, [])
            if name not in out[t]:
                out[t].append(name)
    return out


def import_side_effects(mods):
    """Top-level modules that importing `mods` loads by itself in a fresh Python (e.g. `import torch` also loads
    optional helpers such as tqdm when they are installed): those are not needed by the agent."""
    code = ('import sys, json\nfor m in %r:\n    try:\n        __import__(m)\n    except BaseException:\n'
            '        pass\nprint(json.dumps(sorted(k for k in sys.modules if "." not in k)))' % sorted(mods))
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([sys.executable, '-c', code], cwd=tmp, env=env, capture_output=True, text=True,
                               timeout=600)
        return set(json.loads(r.stdout.strip().splitlines()[-1]))
    except Exception:  # pylint: disable=broad-except
        return set()


def used_packages(agent_dir, loaded):
    """{pip package: version} for the modules the agent imports in its code, plus modules it loaded only while
    running (e.g. a library needed to unpickle a model), without the packages that are only dependencies of
    another one (pip installs those)."""
    dists = module_distributions()
    direct = set(imported_modules(agent_dir))
    extra = set(loaded) - import_side_effects(direct)
    found, direct_d = {}, set()
    for mod in direct | extra:
        for d in dists.get(mod, []):
            if norm(d) in NOT_REQUIRED:
                continue
            try:
                found[d] = re.sub(r'\+.*$', '', importlib.metadata.version(d))   # 2.5.1+cu121 -> 2.5.1
            except importlib.metadata.PackageNotFoundError:
                continue
            if mod in direct:
                direct_d.add(norm(d))
    required = set()
    for d in found:
        for r in importlib.metadata.requires(d) or []:
            m = re.match(r'^\s*([A-Za-z0-9_.\-]+)', r)
            if m and 'extra ==' not in r.replace('"', '').replace("'", ''):
                required.add(norm(m.group(1)))
    return {d: v for d, v in sorted(found.items(), key=lambda x: norm(x[0]))
            if norm(d) in direct_d or norm(d) not in required}


def read_text(path):
    """A text file written by any editor / shell (UTF-8, UTF-16 of Windows PowerShell 'pip freeze > ...')."""
    data = open(path, 'rb').read()
    if data[:2] in (b'\xff\xfe', b'\xfe\xff'):
        return data.decode('utf-16', errors='replace')
    return data.decode('utf-8-sig', errors='replace').replace('\x00', '')


def valid_requirement(body):
    """None if pip can install `body` from PyPI on the grading machine, else the reason."""
    if body.startswith('-'):
        return 'pip options are not used'
    if '@' in body or '://' in body:
        return 'a local file / URL is not on the grading machine'
    try:
        from packaging.requirements import Requirement
        Requirement(body)
    except ImportError:
        if not re.match(r'^[A-Za-z0-9][A-Za-z0-9_.\-]*(\[[^\]]*\])?\s*([<>=!~]=?[^,;\s]+(\s*,\s*[<>=!~]=?[^,;\s]+)*)?'
                        r'\s*(;.*)?$', body):
            return 'not a package requirement'
    except Exception:  # pylint: disable=broad-except
        return 'not a package requirement'
    return None


def check_package_sources(packages):
    """Warn about used packages installed from git: that version may not exist on PyPI. (Not for local folders:
    conda packages are recorded as installed from one.)"""
    n = 0
    for d, v in packages.items():
        try:
            info = json.loads(importlib.metadata.distribution(d).read_text('direct_url.json') or '{}')
        except Exception:  # pylint: disable=broad-except
            continue
        url = info.get('url', '')
        if 'vcs_info' in info:
            warn('%s %s is installed from %s, not from PyPI: the TAs install %s==%s from PyPI, which may not exist. '
                 'Install a released version (pip install %s==<version>) and check again' % (d, v, url, d, v, d))
            n += 1
    return n


def write_requirements(agent_dir, packages):
    """-> (path, number of warnings)"""
    path = os.path.join(agent_dir, 'requirements.txt')
    own, n = [], 0                                # lines the student wrote that are not recorded here
    if os.path.isfile(path):
        lines = read_text(path).splitlines()
        if lines and lines[0].startswith(REQ_HEADER):    # written by an earlier check: keep only the own lines
            lines = lines[lines.index(REQ_OWN) + 1:] if REQ_OWN in lines else []
        for line in lines:
            body = line.split('#', 1)[0].strip()
            if not body:
                continue
            m = re.match(r'^([A-Za-z0-9_.\-]+)', body)
            if m and not body.startswith('-') and any(norm(m.group(1)) == norm(d) for d in packages):
                continue
            why = valid_requirement(body)
            if why:
                warn('agent/requirements.txt: removed the line "%s" (%s). Write a package as name==version, '
                     'e.g. opencv-python==4.10.0.84' % (body, why))
                n += 1
                continue
            own.append(line)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(REQ_HEADER + ': the packages your agent used, with the versions on your PC.\n'
                '# The TAs install exactly these for your agent (on top of Python %d.%d + CARLA 0.9.16).\n'
                '# To add a package yourself, write it below the last line (it is kept).\n' % runner.PYTHON)
        for d, v in packages.items():
            f.write('%s==%s\n' % (d, v))
        f.write(REQ_OWN + '\n' + ''.join(line + '\n' for line in own))
    return path, n


# ---- submission zip -----------------------------------------------------------------------------
def zip_name(name):
    """(file name of the submission zip, warning or None): warns if it does not look like <student id>_<name>."""
    name = os.path.basename(name.strip())
    if name.lower().endswith('.zip'):
        name = name[:-4]
    name, msg = re.sub(r'[<>:"/\\|?*\s]+', '_', name).strip('._') or DEFAULT_NAME, None
    if name == DEFAULT_NAME:
        msg = ('no --name given: the zip is called %s.zip. Use --name <student id>_<name> (e.g. --name '
               '20241234_GildongHong) or rename the zip before you upload it' % DEFAULT_NAME)
    elif not re.match(r'^\d+_[^\W\d_][\w]*$', name, re.UNICODE):
        msg = '--name "%s" does not look like <student id>_<name> (e.g. 20241234_GildongHong)' % name
    return name + '.zip', msg


def write_zip(agent_dir, path):
    """agent/ (the files of the check record, with requirements.txt and check_result.json) -> path."""
    import zipfile
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    try:
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, strict_timestamps=False) as z:
            for rel in sorted(runner.agent_files(agent_dir)) + [runner.RECEIPT]:
                z.write(os.path.join(agent_dir, *rel.split('/')), 'agent/' + rel)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def shown(path):
    try:
        rel = os.path.relpath(path)
    except ValueError:                            # another drive (Windows)
        return path
    return rel if not rel.startswith('..') else path


# ---- main ---------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description='Final check of the agent/ folder, exactly as the TAs grade it.')
    p.add_argument('agent', nargs='?', default='agent', help='your agent folder (default: agent)')
    p.add_argument('--runs', type=int, default=runner.RUNS, help='full course runs (the grading uses %d)' % runner.RUNS)
    p.add_argument('--port', type=int, default=2000)
    p.add_argument('--host', default='localhost')
    p.add_argument('--log', default='make_submission.log', help='output of your agent (prints, errors)')
    p.add_argument('--name', default=DEFAULT_NAME,
                   help='<student id>_<name>: the submission zip is written as submission/<name>.zip')
    a = p.parse_args()
    for stream in (sys.stdout, sys.stderr):      # a traceback may hold characters the console cannot show
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(errors='replace')
    if a.runs < 1:
        p.error('--runs must be at least 1')
    zip_file, name_msg = zip_name(a.name)
    zip_path = os.path.join(ZIP_DIR, zip_file)
    if os.path.exists(zip_path):                  # an old zip must not stay if this check does not finish
        try:
            os.remove(zip_path)
        except OSError as e:
            print('Cannot replace %s (%s): close the program that has it open and run this again' % (zip_path, e))
            return 1

    agent_dir = os.path.abspath(a.agent)
    if agent_dir.endswith('.zip'):
        print('Give the agent/ folder, not a zip: python make_submission.py agent')
        return 1
    if not os.path.isfile(os.path.join(agent_dir, 'agent.py')):
        if os.path.isfile(os.path.join(agent_dir, 'agent', 'agent.py')):
            agent_dir = os.path.join(agent_dir, 'agent')
        else:
            print('\nRESULT: PROBLEM - no agent.py in %s' % agent_dir)
            if os.path.exists(zip_path):
                os.remove(zip_path)
            return 1
    print('== Agent folder: %s' % agent_dir)
    files = sorted(runner.agent_files(agent_dir))
    print('   %d files, %.1f MB' % (len(files), size_mb(agent_dir)))
    for f in files[:30]:
        print('     ' + f)
    if len(files) > 30:
        print('     ... (%d more)' % (len(files) - 30))

    print('\n== Checks before driving')
    if name_msg:
        warn(name_msg)
    changed = check_course()
    warnings = bool(name_msg) + len(changed) + check_python() + check_imports(agent_dir) + check_syntax(agent_dir) + \
        check_abs_paths(agent_dir) + check_training_code(agent_dir)
    if not warnings:
        print('  no problems found')

    print('\n== Official evaluation (%d run%s, agent output -> %s)' % (a.runs, 's' if a.runs > 1 else '', a.log))
    def checked_files():                          # (requirements.txt is written below)
        return {k: v for k, v in runner.agent_files(agent_dir).items() if k != 'requirements.txt'}
    before = checked_files()
    t0 = time.time()
    with open(a.log, 'w', encoding='utf-8', errors='replace') as log:
        try:
            res = runner.run_submission(agent_dir, sys.executable, a.port, a.host, a.runs, log=log)
        except Exception:  # pylint: disable=broad-except
            # the simulator side failed (server not running / stuck, a sensor that never sends data ...)
            res = {'status': 'env_error', 'runs': [], 'mean_driving_score': 0.0,
                   'error': 'the evaluation itself failed (is the CARLA server running? restart it and try '
                            'again; if it repeats, check your SENSORS):\n' + traceback.format_exc()}
    minutes = (time.time() - t0) / 60
    res.pop('_actions', None)
    after = checked_files()
    moved = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    if moved and res['status'] in ('ok', 'agent_error'):
        res.update(status='changed', error='these files in agent/ changed while the check was running (e.g. '
                   'train_rl.py still saving agent/model.pth): %s%s\nStop everything that writes to agent/ and run '
                   'the check again.' % (', '.join(moved[:5]), ' ...' if len(moved) > 5 else ''))

    # requirements.txt from what the agent really used
    loaded = res.get('dynamic', {}).get('loaded_modules', [])
    path_fixes = res.get('dynamic', {}).get('path_fixes', [])
    packages = used_packages(agent_dir, loaded)
    req, n_req = write_requirements(agent_dir, packages)
    warnings += n_req + check_package_sources(packages)

    print()
    full = minutes * runner.RUNS / max(a.runs, 1)
    if res['status'] in ('ok', 'agent_error'):
        print('Mean Driving Score (%d runs): %.2f' % (a.runs, res['mean_driving_score']))
        print('Slowest act() call: %.3f s (limit %.0f s)' % (res.get('max_act_s', 0), runner.ACT_TIMEOUT))
        print('Evaluation time: %.0f min (the grading allows %.0f min for %d runs)'
              % (minutes, runner.STUDENT_TIMEOUT / 60, runner.RUNS))
        if full > 0.75 * runner.STUDENT_TIMEOUT / 60:
            warn('%d runs take about %.0f min here: make act() faster (the grading machine may be slower)'
                 % (runner.RUNS, full))
            warnings += 1
    warnings += report_path_fixes(path_fixes)
    warnings += report_outside(res.get('dynamic', {}).get('outside_reads', []),
                               res.get('dynamic', {}).get('outside_imports', []))
    warnings += report_action_fixes(res)
    print('Packages used (-> agent/requirements.txt): %s' % (
        ', '.join('%s==%s' % kv for kv in packages.items()) or 'none'))

    receipt = {
        'result': 'READY' if res['status'] == 'ok' else 'PROBLEM',
        'status': res['status'], 'error': res.get('error'),
        'mean_driving_score': res.get('mean_driving_score'), 'runs_requested': a.runs,
        'driving_scores': [r.get('driving_score') for r in res.get('runs', [])],
        'runs': res.get('runs', []), 'max_act_s': res.get('max_act_s'), 'minutes': round(minutes, 1),
        'warnings': warnings, 'release_modified': changed, 'path_fixes': path_fixes,
        'errors': res.get('errors', []), 'restarts': res.get('restarts', 0),
        'cpu_fallback': res.get('dynamic', {}).get('cpu_fallback', []),
        'outside_reads': res.get('dynamic', {}).get('outside_reads', []),
        'outside_imports': res.get('dynamic', {}).get('outside_imports', []),
        'python': platform.python_version(), 'platform': platform.platform(), 'packages': packages,
        'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'files': runner.agent_files(agent_dir),
    }
    with open(os.path.join(agent_dir, runner.RECEIPT), 'w', encoding='utf-8') as f:
        json.dump(receipt, f, indent=1, default=str)
    print('Check record -> %s' % os.path.join(agent_dir, runner.RECEIPT))
    if res['status'] in ('ok', 'agent_error'):
        try:
            write_zip(agent_dir, zip_path)
        except Exception as e:  # pylint: disable=broad-except
            print('\nRESULT: PROBLEM - the zip could not be written: %s: %s' % (type(e).__name__, e))
            print('Fix it (e.g. close the program that has the zip open, use another --name) and run this again.')
            return 1

    if res['status'] == 'ok':
        note = '' if not warnings else ' (but read the %d warning(s) above)' % warnings
        if a.runs < runner.RUNS:
            note += ' - the grading uses %d runs' % runner.RUNS
        print('\nRESULT: READY TO SUBMIT%s' % note)
        print('Submit this file: %s' % shown(zip_path))
        print('If you change anything in agent/ now, run this check again (it writes the zip again).')
        return 0
    if res['status'] == 'env_error':
        print('\nRESULT: PROBLEM (env_error) - the check could not be finished')
    elif res['status'] == 'changed':
        print('\nRESULT: PROBLEM (changed) - agent/ changed during the check')
    elif res['status'] == 'agent_error':
        print('\nRESULT: PROBLEM (agent_error) - reset() / act() failed: such a run ends at that moment and only the '
              'score reached until then counts (shown above). Fix the error:')
    else:
        print('\nRESULT: PROBLEM (%s) - the grading would give 0 points for this submission' % res['status'])
    print(res['error'].rstrip())
    print('(the output of your agent is in %s)' % a.log)
    if res['status'] == 'agent_error':
        print('\nThe zip was written anyway: %s' % shown(zip_path))
        print('Submitted like this, the run(s) above only get the score reached until the error. Better fix it and '
              'run this check again.')
    else:
        print('\nNo zip was written (this submission cannot be graded).')
    return 1


if __name__ == '__main__':
    sys.exit(main())
