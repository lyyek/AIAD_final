#!/usr/bin/env python
# Finds the agent's files for it: when the agent opens a file for READING that does not exist (a path that only
# worked on the student's PC), the file is looked up inside the agent folder instead:
#   'model.pth'                          relative to the agent folder instead of the working folder
#   'models\\model.pth'                   Windows separators
#   'C:\\Users\\me\\final\\agent\\model.pth'  an absolute path of the student's PC -> the same file in agent/
#   'Model.pth'                          upper / lower case differs from the real file name
# In the grading process (grading/worker.py: make_submission.py and the TA grading) files OUTSIDE the agent folder
# are not available either (block_outside=True): reading one, even if it exists on this PC (e.g. a model loaded
# with an absolute path to another folder, a download cache in the home folder), raises FileNotFoundError, exactly
# as on the grading machine. Python itself, installed packages, system files and files written while the agent
# runs (its own temp / cache files) stay readable. evaluate.py only finds files (the simulator runs in its process).
# Modules are treated the same way: importing a module from outside agent/ and the installed packages (e.g. a
# folder added with sys.path.append, a project installed with pip install -e) raises ModuleNotFoundError.
# It covers everything that opens files through Python (open, io.open, os.path.exists / isfile, pathlib, so
# torch.load, np.load, pickle, PIL, zipfile, Stable-Baselines3 ...). Files opened by C/C++ code with the raw path
# (e.g. torch.jit.load, onnxruntime, cv2.imread) are not covered: use os.path.join(folder, ...) for those.

import io
import os
import sys
import site
import time
import errno
import pathlib
import builtins
import threading
import importlib.abc

_state = {'agent_dir': None, 'index': None, 'fixes': [], 'block': False, 'allowed': (), 'written': set(),
          'blocked': [], 'blocked_imports': [], 'start': 0.0}
_orig = {}
_tls = threading.local()           # .off: True while the import guard lets another finder search (this thread only)


def _index(agent_dir):
    """{relative path in lower case: [real paths]} and {file name in lower case: [real paths]}"""
    rel, base = {}, {}
    for root, dirs, files in os.walk(agent_dir):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for f in files:
            full = os.path.join(root, f)
            r = os.path.relpath(full, agent_dir).replace(os.sep, '/').lower()
            rel.setdefault(r, []).append(full)
            base.setdefault(f.lower(), []).append(full)
    return rel, base


def _key(p):
    return os.path.normcase(os.path.realpath(p))


def _under(p, roots):
    k = _key(p)
    return any(k == r or k.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def _allowed_roots(agent_dir, extra=()):
    """Folders the agent may read / import from outside agent/: Python and its installed packages, system files.
    (Not other folders on sys.path, such as a project installed with pip install -e: they are not on the grading
    machine.)"""
    roots = {agent_dir, *extra, sys.prefix, sys.base_prefix, sys.exec_prefix,
             getattr(sys, 'base_exec_prefix', sys.prefix)}
    try:
        roots.update(site.getsitepackages())
        roots.add(site.getusersitepackages())
    except AttributeError:
        pass
    # package folders added by .pth files (e.g. a venv on top of another venv / conda env, like the TA's grading
    # venvs); other sys.path folders (pip install -e projects, sys.path.append) stay outside
    roots.update(p for p in sys.path if p and os.path.basename(os.path.normpath(p)).lower()
                 in ('site-packages', 'dist-packages'))
    if os.name == 'nt':
        roots.update(os.environ.get(k) for k in ('SystemRoot', 'windir') if os.environ.get(k))
    else:
        roots.update(('/dev', '/proc', '/sys', '/etc', '/usr', '/lib', '/lib64', '/run'))
    cwd = _key(os.getcwd())
    return tuple(sorted({_key(r) for r in roots if r} - {cwd} | {_key(agent_dir)}))


def _text(path):
    try:
        p = os.fspath(path)
    except TypeError:
        return None
    return os.fsdecode(p) if isinstance(p, bytes) else p


def _outside(p):
    """True if `p` exists but may not be read by the agent (block_outside)."""
    if not _state['block'] or getattr(_tls, 'off', False) or not _orig['exists'](p):
        return False
    if _under(p, _state['allowed']) or _key(p) in _state['written']:
        return False
    try:                                         # written while the agent runs (cache, temp file, download)
        return os.stat(p).st_mtime < _state['start']
    except OSError:
        return True


def _find(p):
    """The file in the agent folder that the path `p` means, or None."""
    agent_dir = _state['agent_dir']
    q = p.replace('\\', '/')
    if q != p and _orig['isfile'](q) and not _outside(q):
        return q
    if not q.startswith('/') and not (len(q) > 1 and q[1] == ':'):
        cand = os.path.join(agent_dir, q)
        if _orig['isfile'](cand) and _under(cand, (_key(agent_dir),)):      # not '../' out of agent/
            return cand
    if _state['index'] is None:
        _state['index'] = _index(agent_dir)
    rel, base = _state['index']
    parts = [x for x in q.split('/') if x and x != '.']
    for k in range(len(parts), 0, -1):              # longest tail that is a path inside agent/ (any case)
        hit = rel.get('/'.join(parts[-k:]).lower())
        if hit and len(hit) == 1:
            return hit[0]
    if parts:
        hit = base.get(parts[-1].lower())          # the only file with this name anywhere in agent/
        if hit and len(hit) == 1:
            return hit[0]
    return None


def resolve(path):
    """The real file in the agent folder for a path that does not exist (or is outside the agent folder when that
    is blocked), or None."""
    if _state['agent_dir'] is None or isinstance(path, int):
        return None
    p = _text(path)
    if not p or (_orig['exists'](p) and not _outside(p)):
        return None
    return _find(p)


def _note(path, found):
    used = _text(path)
    agent_dir = _state['agent_dir']
    if os.path.abspath(used).startswith(agent_dir + os.sep):       # os.path.join(folder, <wrong name>)
        used = '<folder>/' + os.path.relpath(os.path.abspath(used), agent_dir).replace(os.sep, '/')
    entry = (used, os.path.relpath(found, agent_dir).replace(os.sep, '/'))
    if entry not in _state['fixes']:
        _state['fixes'].append(entry)


def _block(path):
    p = _text(path)
    if p not in _state['blocked']:
        _state['blocked'].append(p)
    return p


def _reading(mode):
    return 'r' in mode or not any(c in mode for c in 'wax')          # 'r', 'rb', 'r+' (reads the existing file)


def _refuse(file):
    p = _block(file)
    raise FileNotFoundError(errno.ENOENT, 'outside the agent folder: files outside agent/ are not available '
                            'in the grading (put it in agent/ and load it with os.path.join(folder, ...))', p)


def _open(file, mode='r', *args, **kwargs):
    if isinstance(file, int):
        return _orig['open'](file, mode, *args, **kwargs)
    if _reading(mode):
        found = resolve(file)
        if found:
            _note(file, found)
            file = found
        elif _outside(_text(file) or ''):
            _refuse(file)
    if _state['block'] and any(c in mode for c in 'wax+'):
        p = _text(file)
        if p:
            _state['written'].add(_key(p))
    return _orig['open'](file, mode, *args, **kwargs)


def _open_code(path):
    """io.open_code: Python code read by the import system, importlib.util.spec_from_file_location, runpy."""
    if _outside(_text(path) or ''):
        _refuse(path)
    return _orig['open_code'](path)


def _exists(path):
    if _orig['exists'](path) and (not _outside(_text(path) or '') or os.path.isdir(path)):
        return True                              # (folders outside agent/ exist: only their files are blocked)
    found = resolve(path)
    if found:
        _note(path, found)
    elif _orig['exists'](path):
        _block(path)
    return bool(found)


def _isfile(path):
    if _orig['isfile'](path) and not _outside(_text(path) or ''):
        return True
    found = resolve(path)
    if found:
        _note(path, found)
    elif _orig['isfile'](path):
        _block(path)
    return bool(found)


def _path_method(name, check):
    orig = getattr(pathlib.Path, name)

    def method(self, *args, **kwargs):
        if _state['block']:
            return check(self)
        return orig(self, *args, **kwargs) or check(self)
    setattr(pathlib.Path, name, method)


class _ImportGuard(importlib.abc.MetaPathFinder):
    """Refuses modules found outside the agent folder and the installed packages (block_outside)."""

    def find_spec(self, name, path=None, target=None):
        if not _state['block']:
            return None
        for finder in list(sys.meta_path):        # (a finder may remove itself while searching)
            if finder is self or not hasattr(finder, 'find_spec'):
                continue
            prev = getattr(_tls, 'off', False)
            _tls.off = True                          # let the finder see every file (this thread); decided below
            try:
                spec = finder.find_spec(name, path, target)
            finally:
                _tls.off = prev
            if spec is None:
                continue
            places = [spec.origin] if spec.has_location and spec.origin else list(spec.submodule_search_locations or [])
            bad = [p for p in places if os.path.isabs(p) and not _under(p, _state['allowed'])]
            if bad:
                if (name, bad[0]) not in _state['blocked_imports']:
                    _state['blocked_imports'].append((name, bad[0]))
                raise ModuleNotFoundError(
                    "module '%s' is outside the agent folder (%s): modules outside agent/ and the installed packages "
                    "are not available in the grading (copy it into agent/)" % (name, bad[0]), name=name)
            return spec
        return None


def install(agent_dir, block_outside=False, allow=()):
    """Start finding files in `agent_dir` (call before importing the agent). block_outside: files outside it
    (other than Python, packages, system files, files written from now on and the folders in `allow`) cannot be
    read, as on the grading machine."""
    if not _orig:
        import _io
        _orig.update(open=builtins.open, exists=os.path.exists, isfile=os.path.isfile, open_code=io.open_code)
        builtins.open = io.open = _open             # pathlib.Path.open uses io.open (Python 3.12)
        io.open_code = _io.open_code = _open_code   # the import system calls _io.open_code
        os.path.exists, os.path.isfile = _exists, _isfile
        _path_method('exists', _exists)
        _path_method('is_file', _isfile)
        sys.meta_path.insert(0, _ImportGuard())
    agent_dir = os.path.abspath(agent_dir)
    _state.update(agent_dir=agent_dir, index=None, block=block_outside, start=time.time() - 1.0,
                  allowed=_allowed_roots(agent_dir, allow) if block_outside else ())


def fixes():
    """[(path the agent used, file found in agent/)]"""
    return list(_state['fixes'])


def blocked():
    """[paths outside the agent folder the agent tried to read (block_outside)]"""
    return list(_state['blocked'])


def blocked_imports():
    """[[module, file] imported from outside the agent folder and the installed packages (block_outside)]"""
    return [list(x) for x in _state['blocked_imports']]
