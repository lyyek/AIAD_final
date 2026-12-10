#!/usr/bin/env python
"""Session start / end check: which PC, is the code in sync with GitHub, is the skeleton intact.

    python "Final Project/tools/preflight.py"              # start of a session (fetches from origin)
    python "Final Project/tools/preflight.py" --no-fetch   # offline
    python "Final Project/tools/preflight.py" --env        # also check the training Python (carla, torch, CUDA)

stdlib only: run it with any Python. It never changes files, never pulls or pushes.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)                       # Final Project/
MACHINE_FILE = os.path.join(PROJECT, '.machine.json')


def run(cmd, cwd=PROJECT, timeout=60):
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding='utf-8', timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        return 127, str(e)


def section(title):
    print(f'\n== {title}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-fetch', action='store_true', help='do not contact origin')
    ap.add_argument('--env', action='store_true', help='check the training Python of .machine.json')
    args = ap.parse_args()
    issues = []

    section('Machine')
    machine = {}
    if os.path.isfile(MACHINE_FILE):
        with open(MACHINE_FILE, encoding='utf-8') as f:
            machine = json.load(f)
        print(f"   machine_id : {machine.get('machine_id')}   ({machine.get('description', '')})")
        print(f"   python     : {machine.get('python')}")
        print(f"   carla_root : {machine.get('carla_root')}   port {machine.get('carla_port')}")
    else:
        issues.append('no Final Project/.machine.json: copy machine.example.json and set machine_id (local / lab)')
        print('   (missing)')

    section('Git')
    _, branch = run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'])
    _, head = run(['git', 'log', '-1', '--format=%h %ad %s', '--date=format:%Y-%m-%d %H:%M'])
    print(f'   branch     : {branch}')
    print(f'   HEAD       : {head}')
    if not args.no_fetch:
        code, out = run(['git', 'fetch', '--quiet', 'origin'], timeout=60)
        if code != 0:
            issues.append(f'git fetch failed (offline?): {out[:200]}')
    code, counts = run(['git', 'rev-list', '--left-right', '--count', 'HEAD...@{u}'])
    if code == 0:
        ahead, behind = (int(x) for x in counts.split())
        print(f'   vs upstream: ahead {ahead}, behind {behind}' + ('' if not args.no_fetch else ' (not fetched)'))
        if behind:
            issues.append(f'{behind} commit(s) on GitHub not pulled yet: `git pull --ff-only` before editing')
        if ahead:
            issues.append(f'{ahead} local commit(s) not pushed: push before switching PCs')
    else:
        issues.append('no upstream branch configured (git push -u origin <branch>)')
    _, status = run(['git', 'status', '--porcelain'])
    if status:
        lines = status.splitlines()
        print(f'   uncommitted: {len(lines)} file(s)')
        for line in lines[:15]:
            print('      ' + line)
        if len(lines) > 15:
            print(f'      ... {len(lines) - 15} more')
    else:
        print('   uncommitted: none')

    section('Skeleton (tools/check_skeleton.py --quiet)')
    code, out = run([sys.executable, os.path.join(HERE, 'check_skeleton.py'), '--quiet'])
    print('   ' + out.replace('\n', '\n   '))
    if code != 0:
        issues.append('skeleton check reported PROBLEM(s): see above')

    if args.env:
        section('Training Python')
        py = machine.get('python')
        if not py or not os.path.isfile(py):
            issues.append('training Python of .machine.json not found')
            print('   (not found)')
        else:
            probe = ('import sys; from importlib import metadata; print("python", sys.version.split()[0])\n'
                     'for m in ("carla", "torch", "numpy", "gym", "pygame"):\n'
                     '    try:\n'
                     '        __import__(m); print(m, metadata.version(m))\n'
                     '    except Exception as e: print(m, "MISSING", type(e).__name__)\n'
                     'try:\n'
                     '    import torch; print("cuda", torch.cuda.is_available(),'
                     ' torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")\n'
                     'except Exception: pass\n')
            code, out = run([py, '-c', probe], timeout=120)
            print('   ' + out.replace('\n', '\n   '))
            if 'python 3.12' not in out:
                issues.append('training Python is not 3.12 (the grading uses Python 3.12)')
            if 'MISSING' in out:
                issues.append('some training packages are missing')

    section('Summary')
    if issues:
        for i in issues:
            print('   - ' + i)
    else:
        print('   all clear')
    return 0


if __name__ == '__main__':
    sys.exit(main())
