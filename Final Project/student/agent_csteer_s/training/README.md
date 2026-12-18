# Training code of this agent

The submitted `model.pth` is checkpoint `update_80` of the PPO fine-tuning run
`20261212-1805_local_csteer-s-il-ppo-safe3-bc10` (163,840 environment steps, seed 42).
During development the agent folder was called `agent_csteer_s/`; the commands below use that name.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `collect_expert.py` | A rule-based expert (pure pursuit + gap rules, reads simulator state) drives the course and records `sensors -> expert action`. **Used only to collect training data**; the agent never imports it. |
| 2 | `train_il.py` | Behaviour cloning of the expert actions (MSE on the mean action, steering error weighted by 10). |
| 3 | `collect_expert.py --policy` | DAgger: the cloned policy drives with exploration noise, the expert labels every state. Then `train_il.py` again on all data. |
| 4 | `train_rl.py` | **PPO fine-tuning** of the imitation model, with an auxiliary behaviour-cloning loss on the expert data (`--bc-coef`), a critic warm-up, a KL limit and the reward `safe3` of `training.py`. |
| 5 | `promote_model.py`, `margin_probe.py` | Copy a checkpoint to `model.pth`; measure the stopping margin at the crosswalk (with and without action noise) to choose the checkpoint. |

`training.py` is our `gym_carla/envs/training.py` (reward variants `base`, `stall`, `safe`, `safe2`, `safe3`, `safe4`
and the training termination). The submitted model was trained with `safe3`.

## Commands (run from the release folder, CARLA server running)

```bash
# 1. expert demonstrations (30 episodes, 70 % with injected action noise and clean labels)
python collect_expert.py --agent agent_csteer_s --episodes 30 --mix "full:0.4,S1:0.25,S2:0.15,S3:0.2" --noise 0.7 --out data/expert
# 2. behaviour cloning
python train_il.py --agent agent_csteer_s --data data/expert --steer-weight 10 --name il-expert
# 3. DAgger (4 probe episodes, then 18 episodes with 20 % expert control), behaviour cloning on all data
python collect_expert.py --agent agent_csteer_s --policy experiments/<il-expert>/model.pth --beta 0 --learner-std 0.2,0.05 --episodes 4 --mix "full:1" --out data/dagger_probe
python collect_expert.py --agent agent_csteer_s --policy experiments/<il-expert>/model.pth --beta 0.2 --learner-std 0.25,0.06 --episodes 18 --out data/dagger1
python train_il.py --agent agent_csteer_s --data data/expert,data/dagger_probe,data/dagger1 --steer-weight 10 --epochs 35 --name il-dagger1
# 4. PPO fine-tuning (the submitted run)
python train_rl.py --agent agent_csteer_s --pretrained experiments/<il-dagger1>/model.pth --name csteer-s-il-ppo-safe3-bc10 \
    --reward safe3 --segment mix --mix full:0.7,S1:0.3 --lr 3e-5 --critic-lr 3e-4 --target-kl 0.01 \
    --critic-warmup 10 --critic-detach 1 --freeze-obs-norm 1 \
    --bc-data data/expert,data/dagger_probe,data/dagger1 --bc-coef 10.0 --total-updates 100 --render 0 --seed 42
# 5. checkpoint selection
python promote_model.py experiments/<run> update_80 --agent agent_csteer_s
python evaluate.py --agent agent_csteer_s --runs 30
python ../tools/margin_probe.py --std 0.3,0.06 --mix "S1:1" --episodes 30 --ckpts u80=experiments/<run>/checkpoints/update_80.pth
```

`margin_probe.py` was kept in a `tools/` folder next to the release folder and run from the release folder (it imports `collect_expert.py` and `evaluate.py`).

## Files

- `configs/1_il-expert.json`, `configs/2_il-dagger1.json`: settings and result of the two imitation runs.
- `configs/3_ppo-finetune-bc10.json`: `config.json` of the submitted PPO run (hyperparameters, command line, sensors).

## Where the reinforcement learning is

`train_rl.py`: PPO (clipped surrogate, GAE, value loss) on rollouts of 2,048 steps collected by the policy itself in
CARLA. The first 10 updates train only the critic head; updates 11 to 80 train actor and critic
(70 actor updates, 143,360 steps). The imitation term is an auxiliary loss added to the PPO loss, not a replacement.
