#!/usr/bin/env python
# Copy a training checkpoint to <agent folder>/model.pth (the model evaluate.py / the submission uses).
# train_rl.py no longer overwrites agent/model.pth: choose the model explicitly (after evaluating it).
#
#   python promote_model.py experiments/<ID>                          # checkpoints/best.pth -> agent/model.pth
#   python promote_model.py experiments/<ID> last                     # or update_<n>, or a .pth path
#   python promote_model.py experiments/<ID> best --agent agent_camlidar   # variant C folder
#
# Only 'model' and 'obs_rms' are written (the keys Agent loads): no optimizer, no training state, so the
# submitted file stays small. The previous model.pth is kept as models/<agent>_backup_<time>.pth
# (outside the agent folder: no old checkpoints in the submission). Every promotion is logged in
# models/promote_log.txt.

import os
import json
import time
import hashlib
import shutil
import argparse

import torch

from evaluate import load_agent_module


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('src', help='experiments/<ID> or a .pth file')
    p.add_argument('which', nargs='?', default='best', help='best | last | update_<n> (with an experiment folder)')
    p.add_argument('--agent', default=None, help='target agent folder (default: the one the experiment used)')
    args = p.parse_args()

    src = args.src
    agent_dir = args.agent
    if not src.endswith('.pth'):
        if agent_dir is None and os.path.isfile(os.path.join(src, 'config.json')):
            with open(os.path.join(src, 'config.json')) as f:
                agent_dir = json.load(f).get('agent')
        src = os.path.join(src, 'checkpoints', args.which + '.pth')
    agent_dir = agent_dir or 'agent'
    A = load_agent_module(agent_dir)
    ckpt = torch.load(src, map_location='cpu', weights_only=False)

    # check it loads into this agent's network before touching the agent folder
    net = A.ActorCritic()
    net.load_state_dict(ckpt['model'])

    dst = os.path.join(agent_dir, A.MODEL_FILE)
    os.makedirs('models', exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    if os.path.exists(dst):
        backup = os.path.join('models', '%s_backup_%s.pth' % (os.path.basename(os.path.normpath(agent_dir)), stamp))
        shutil.copy2(dst, backup)
        print('previous model kept as', backup)
    torch.save({'model': net.state_dict(), 'obs_rms': ckpt['obs_rms']}, dst)
    meta = ckpt.get('meta', {})
    line = '{} | {} -> {} | exp {} update {} steps {} | sha256 {}'.format(
        stamp, src, dst, meta.get('exp_id'), meta.get('n_update'), meta.get('total_steps'), sha256(dst))
    with open(os.path.join('models', 'promote_log.txt'), 'a') as f:
        f.write(line + '\n')
    print(line)
    print('now: python evaluate.py' + ('' if agent_dir == 'agent' else ' --agent ' + agent_dir))


if __name__ == '__main__':
    main()
