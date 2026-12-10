#!/usr/bin/env python
# Copy a training checkpoint to agent/model.pth (the model evaluate.py / the submission uses).
# train_rl.py no longer overwrites agent/model.pth: choose the model explicitly (after evaluating it).
#
#   python promote_model.py experiments/<ID>              # checkpoints/best.pth
#   python promote_model.py experiments/<ID> last         # or update_<n>, or a .pth path
#
# Only 'model' and 'obs_rms' are written (the keys Agent loads): no optimizer, no training state, so the
# submitted file stays small. The previous agent/model.pth is kept as models/agent_backup_<time>.pth
# (outside agent/: no old checkpoints in the submission). Every promotion is logged in models/promote_log.txt.

import os
import sys
import time
import hashlib
import shutil

import torch

from evaluate import load_agent_module

A = load_agent_module('agent')


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__ or 'usage: python promote_model.py experiments/<ID> [best|last|update_<n>]')
    src = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else 'best'
    if not src.endswith('.pth'):
        src = os.path.join(src, 'checkpoints', which + '.pth')
    ckpt = torch.load(src, map_location='cpu', weights_only=False)

    # check it loads into the current network before touching agent/
    net = A.ActorCritic()
    net.load_state_dict(ckpt['model'])

    dst = os.path.join('agent', A.MODEL_FILE)
    os.makedirs('models', exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    if os.path.exists(dst):
        backup = os.path.join('models', 'agent_backup_%s.pth' % stamp)
        shutil.copy2(dst, backup)
        print('previous agent model kept as', backup)
    torch.save({'model': net.state_dict(), 'obs_rms': ckpt['obs_rms']}, dst)
    meta = ckpt.get('meta', {})
    line = '{} | {} -> {} | exp {} update {} steps {} | sha256 {}'.format(
        stamp, src, dst, meta.get('exp_id'), meta.get('n_update'), meta.get('total_steps'), sha256(dst))
    with open(os.path.join('models', 'promote_log.txt'), 'a') as f:
        f.write(line + '\n')
    print(line)
    print('now: python evaluate.py')


if __name__ == '__main__':
    main()
