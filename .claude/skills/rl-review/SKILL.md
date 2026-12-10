---
name: rl-review
description: Review reinforcement-learning code of the CARLA final project (agent/agent.py ActorCritic and make_obs, train_rl.py PPO update, gym_carla/envs/training.py reward/termination, train_il.py, checkpoint/resume code) for bugs that silently ruin training. Use after implementing or changing any of these, before launching a long training run, or when training does not learn.
argument-hint: "[file or topic, e.g. train_rl.py | reward | obs]"
---

# rl-review

Read the code under review together with the code it talks to (agent.py ↔ train_rl.py ↔ gym_carla/envs/carla_env.py ↔
training.py). Report findings ranked by impact on training: each with file:line, what goes wrong, and a minimal fix.
Do not rewrite working code for style. Explain the reasoning so the user can follow it.

## Checklist

**Train / eval consistency (the evaluation only sees agent/)**
- `make_obs()` length == `OBS_DIM`; same `SENSORS`, preprocessing and action format in training and `Agent.act()`.
- `Agent.__init__` rebuilds exactly the trained network (same constructor args) and loads `obs_rms`; `act()` uses
  the deterministic action (mean) and the same squashing/clipping as training; no `obs_rms.update()` at eval.
- Frame stacks / RNN state reset in `Agent.reset()` and at env reset in training.

**Policy distribution and actions**
- Gaussian `log_prob` summed over action dims, consistently in rollout and update (shape (batch, 1) vs (batch,)).
- If the mean is squashed (tanh) but samples are clipped by the env: the stored action must be the sampled one,
  and the logp must be of that same action. With tanh-squashed sampling, apply the tanh log-det correction.
- std strictly positive (softplus / exp of a clamped log_std); entropy term sign.

**PPO update**
- GAE: δ = r + γ·V(s')·term_mask − V(s); recursion uses done_mask so advantages do not cross episodes; time_over
  is not terminal (V(s') kept) — matches the skeleton's `done` vs `terminal` split.
- Value targets = advantages + V_old (computed once, before the epochs, with no_grad).
- Ratio = exp(logp_new − logp_old) with logp_old detached; clipped surrogate takes the min; loss sign.
- Advantage normalization per batch/minibatch; minibatch shuffling each epoch; `max_grad_norm` applied.
- Rollout buffer crosses episode boundaries correctly; the last step of the horizon bootstraps V(s').
- Device / dtype mismatches; `.item()` / numpy conversions inside the update loop (speed).

**Reward and termination (training.py)**
- Units and scale: per-step progress is ~0.0–1.5 m at 0.1 s steps; terminal bonuses/penalties vs `reward_scale`.
- Reward hacking: standing still, weaving, reversing for progress, exploiting the stall timer.
- Signals the policy can actually perceive: penalties for things not visible in the observation are hard to learn.
- Terminal reasons set `env.end_reason`; collision ends training episodes (evaluation continues after collisions).

**Observation normalization**
- `RunningMeanStd` updated consistently; saved with the model; normalization of images (huge dims) is sensible.

**Rules (quick pass; full check: compliance-check)**
- No hand-written driving rules or controllers in `act()`; no simulator info in the observation.

**Checkpoint / resume (once implemented)**
- Saves model, obs_rms, optimizer, counters, best_avg, RNG; atomic write; resume restores all of them;
  does not overwrite another experiment's folder or agent/model.pth implicitly.

**Cheap verification to propose (ask before running anything with CARLA)**
- Shape / NaN test of `ActorCritic` with random input; one `train_net()` call on a fake batch; a few env steps.
