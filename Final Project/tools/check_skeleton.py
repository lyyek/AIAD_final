#!/usr/bin/env python
"""Compare student/ with the untouched student_original/ and check the protected (no-change) files.

Run from anywhere (stdlib only, any Python 3.8+):
    python "Final Project/tools/check_skeleton.py"            # full report
    python "Final Project/tools/check_skeleton.py" --quiet    # only problems + summary

What it checks
  1. student_original/ is intact (every file still matches grading/MANIFEST.json and, if committed, git HEAD).
  2. Files in student/ that differ from student_original/, grouped by how much we may change them:
       STRICT   evaluate.py, make_submission.py, grading/**        -> must never change (README: "Change it? No")
       RELEASE  other files listed in grading/MANIFEST.json        -> grading uses the originals; change only
                                                                      with the user's approval (training-only)
       DOCS     README.md, requirements.txt                       -> release docs, keep as given
       FREE     agent/**, train_rl.py, train_il.py, collect_data.py, gym_carla/envs/training.py
       NEW      files that do not exist in the original
  3. Static scan of agent/ (excluding agent/training/) for things the grading rejects
     (import carla / gym_carla, sys.path, absolute paths, torch.load without map_location, missing names).
     Rule-based driving logic cannot be detected reliably here: review agent/ by reading it.

Exit code 1 if a STRICT file changed, student_original/ was altered, or a hard agent/ problem was found.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)                      # Final Project/
STUDENT = os.path.join(PROJECT, 'student')
ORIGINAL = os.path.join(PROJECT, 'student_original')

# Generated / bulky paths that are not part of the release (relative to student/, '/' separators)
SKIP_DIRS = {'__pycache__', 'models', 'data', 'experiments', 'submission', 'wandb', 'runs', '.ipynb_checkpoints'}
SKIP_FILES = {'make_submission.log'}
SKIP_EXT = {'.pth', '.pt', '.npz', '.pyc', '.zip', '.log'}

STRICT_PREFIXES = ('evaluate.py', 'make_submission.py', 'grading/')
DOCS = {'README.md', 'requirements.txt'}
FREE_PREFIXES = ('agent/', 'agent_', 'promote_model.py', 'train_rl.py', 'train_il.py', 'collect_data.py', 'gym_carla/envs/training.py')
# make_submission.py writes these into agent/ itself
GENERATED_IN_AGENT = {'agent/requirements.txt', 'agent/check_result.json'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def list_files(root):
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, '/')
        rel_dir = '' if rel_dir == '.' else rel_dir + '/'
        # skip generated dirs at any depth (but keep agent/ contents such as agent/training/)
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if fn in SKIP_FILES or os.path.splitext(fn)[1] in SKIP_EXT:
                continue
            out[rel_dir + fn] = os.path.join(dirpath, fn)
    return out


def classify(rel, manifest):
    if rel.startswith(STRICT_PREFIXES):
        return 'STRICT'
    if rel in manifest:
        return 'RELEASE'
    if rel in DOCS:
        return 'DOCS'
    if rel.startswith(FREE_PREFIXES):
        return 'FREE'
    return 'OTHER'


def load_manifest(root):
    p = os.path.join(root, 'grading', 'MANIFEST.json')
    if not os.path.isfile(p):
        return None
    with open(p) as f:
        return json.load(f)


def manifest_mismatches(root, manifest):
    return [rel for rel, h in manifest.items()
            if not os.path.isfile(os.path.join(root, rel)) or sha256(os.path.join(root, rel)) != h]


def git(*args):
    try:
        r = subprocess.run(['git', *args], cwd=PROJECT, capture_output=True, text=True, encoding='utf-8')
        return r.returncode, r.stdout.strip()
    except FileNotFoundError:
        return 127, ''


def check_original(problems):
    """student_original/ must be byte-identical to what was committed / to the MANIFEST."""
    if not os.path.isdir(ORIGINAL):
        problems.append('student_original/ is missing')
        return
    manifest = load_manifest(ORIGINAL)
    if manifest is None:
        problems.append('student_original/grading/MANIFEST.json is missing')
    else:
        bad = manifest_mismatches(ORIGINAL, manifest)
        if bad:
            problems.append('student_original/ differs from MANIFEST: ' + ', '.join(bad))
    code, out = git('status', '--porcelain', '--', 'student_original')
    if code == 0 and out:
        tracked = git('ls-files', '--', 'student_original')[1]
        if tracked:   # committed already -> any change is an alteration
            problems.append('student_original/ has uncommitted changes vs git:\n      ' + out.replace('\n', '\n      '))


AGENT_PATTERNS = [
    ('hard', re.compile(r'^\s*(import\s+carla\b|from\s+carla\b)', re.M), '`import carla` in the agent (simulator info is not allowed)'),
    ('hard', re.compile(r'^\s*(import|from)\s+gym_carla\b', re.M), 'imports gym_carla (outside agent/, fails in grading)'),
    ('hard', re.compile(r'^\s*(import|from)\s+(train_rl|train_il|evaluate|grading|collect_data|make_submission)\b', re.M),
     'imports a module from outside agent/'),
    ('hard', re.compile(r'sys\.path\.(append|insert)'), 'sys.path manipulation (outside modules are not available in grading)'),
    ('warn', re.compile(r'[\'"][A-Za-z]:[\\/]|[\'"]/(home|Users|mnt)/'), 'absolute path in a string'),
    ('warn', re.compile(r'^(?!.*map_location).*torch\.load\(', re.M), 'torch.load without map_location (use map_location="cpu")'),
]


def agent_dirs():
    """agent/ and every other submission candidate folder (agent_*/) that has an agent.py."""
    return sorted(d for d in os.listdir(STUDENT)
                  if d.startswith('agent') and os.path.isfile(os.path.join(STUDENT, d, 'agent.py')))


def scan_agent(problems, warnings, name='agent'):
    agent_dir = os.path.join(STUDENT, name)
    agent_py = os.path.join(agent_dir, 'agent.py')
    if not os.path.isfile(agent_py):
        problems.append(f'student/{name}/agent.py is missing')
        return
    for dirpath, dirnames, filenames in os.walk(agent_dir):
        dirnames[:] = [d for d in dirnames if d not in ('training', '__pycache__')]
        for fn in filenames:
            if not fn.endswith('.py'):
                continue
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, STUDENT).replace(os.sep, '/')
            with open(p, encoding='utf-8', errors='replace') as f:
                text = f.read()
            for level, pat, msg in AGENT_PATTERNS:
                for m in pat.finditer(text):
                    line = text.count('\n', 0, m.start()) + 1
                    (problems if level == 'hard' else warnings).append(f'{rel}:{line}: {msg}')
    with open(agent_py, encoding='utf-8', errors='replace') as f:
        src = f.read()
    for what, pat in [('class Agent', r'^class\s+Agent\b'), ('def reset', r'^\s+def\s+reset\s*\('),
                      ('def act', r'^\s+def\s+act\s*\(')]:
        if not re.search(pat, src, re.M):
            problems.append(f'{name}/agent.py: `{what}` not found (required by the grading)')
    if not re.search(r'^SENSORS\s*=', src, re.M):
        warnings.append(f'{name}/agent.py: no SENSORS (the default front camera will be used)')
    training = os.path.join(agent_dir, 'training')
    if not os.path.isdir(training) or not os.listdir(training):
        warnings.append(f'{name}/training/ is empty or missing (copy your training code there before submitting)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quiet', action='store_true', help='print only problems, warnings and the summary')
    args = ap.parse_args()

    problems, warnings = [], []
    check_original(problems)

    manifest = load_manifest(ORIGINAL) or {}
    cur_manifest_bad = manifest_mismatches(STUDENT, manifest) if manifest else []

    orig, cur = list_files(ORIGINAL), list_files(STUDENT)
    groups = {}
    for rel in sorted(set(orig) | set(cur)):
        if rel not in orig:
            state = 'added'
        elif rel not in cur:
            state = 'deleted'
        elif sha256(orig[rel]) != sha256(cur[rel]):
            state = 'modified'
        else:
            continue
        cls = 'NEW' if state == 'added' and classify(rel, manifest) in ('OTHER', 'FREE') else classify(rel, manifest)
        if rel in GENERATED_IN_AGENT:
            cls = 'FREE'
        groups.setdefault(cls, []).append((state, rel))

    for state, rel in groups.get('STRICT', []):
        problems.append(f'STRICT file {state}: student/{rel} (must never change)')
    for state, rel in groups.get('RELEASE', []):
        warnings.append(f'release file {state}: student/{rel} (grading uses the original; needs user approval)')
    for state, rel in groups.get('DOCS', []):
        warnings.append(f'release doc {state}: student/{rel}')

    names = agent_dirs()
    if 'agent' not in names:
        problems.append('student/agent/agent.py is missing')
    for name in names:
        scan_agent(problems, warnings, name)

    if not args.quiet:
        print('== student/ vs student_original/')
        if not groups:
            print('   no differences')
        for cls in ('STRICT', 'RELEASE', 'DOCS', 'FREE', 'NEW', 'OTHER'):
            for state, rel in groups.get(cls, []):
                print(f'   [{cls:7s}] {state:8s} {rel}')
        print(f'== MANIFEST check of student/: {len(manifest) - len(cur_manifest_bad)}/{len(manifest)} files match'
              + ('' if not cur_manifest_bad else ' (make_submission.py will warn: modified release files)'))
    for w in warnings:
        print('WARN   ', w)
    for p in problems:
        print('PROBLEM', p)
    print('RESULT:', 'OK' if not problems else f'{len(problems)} PROBLEM(S)', f'/ {len(warnings)} warning(s)')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
