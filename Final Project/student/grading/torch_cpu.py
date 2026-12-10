#!/usr/bin/env python
# Models saved on a GPU load on a machine without CUDA: when torch.load(file) (no map_location) fails because the
# file holds CUDA tensors and CUDA is not available here, it is loaded again with map_location='cpu'.
# torch itself is not imported by this file: the patch is applied when the agent imports torch.
# Used by the evaluation (evaluate.py, grading/worker.py: so make_submission.py and the TA grading too).

import sys
import importlib.abc
import importlib.util

_state = {'fixes': [], 'patched': False}


def _name(f):
    return f if isinstance(f, (str, bytes)) else getattr(f, 'name', type(f).__name__)


def _patch(torch):
    if _state['patched']:
        return
    _state['patched'] = True
    orig = torch.load

    def load(f, *args, **kwargs):
        given = bool(args) or kwargs.get('map_location') is not None
        pos = f.tell() if hasattr(f, 'tell') and hasattr(f, 'seek') else None
        try:
            return orig(f, *args, **kwargs)
        except RuntimeError as e:
            if given or 'CUDA' not in str(e) or torch.cuda.is_available():
                raise
            if pos is not None:
                f.seek(pos)
            kwargs['map_location'] = 'cpu'
            out = orig(f, *args, **kwargs)
            entry = str(_name(f))
            if entry not in _state['fixes']:
                _state['fixes'].append(entry)
            return out
    load.__wrapped__ = orig
    load.__doc__ = orig.__doc__
    torch.load = load


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != 'torch' or _state['patched']:
            return None
        sys.meta_path.remove(self)                 # find the real torch without this finder
        spec = importlib.util.find_spec('torch')
        if spec is None or spec.loader is None or not hasattr(spec.loader, 'exec_module'):
            return spec
        exec_module = spec.loader.exec_module

        def run(module):
            exec_module(module)
            _patch(module)
        spec.loader.exec_module = run
        return spec


def install():
    if 'torch' in sys.modules:
        _patch(sys.modules['torch'])
    elif not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


def fixes():
    """[model files that were loaded with map_location='cpu']"""
    return list(_state['fixes'])
