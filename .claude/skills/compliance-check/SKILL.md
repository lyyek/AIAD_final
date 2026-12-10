---
name: compliance-check
description: Verify the CARLA final project against the assignment rules and the original skeleton - student/ vs student_original/ diff, protected (no-change) files, end-to-end/RL rules, sensors-only input, agent/ self-containment and submission structure. Use after modifying skeleton code, before committing significant changes, before evaluation runs meant for the report, and before submission.
argument-hint: "[quick | full | submit]"
---

# compliance-check

Levels: `quick` (step 1), `full` (steps 1–3, default), `submit` (all steps).

## 1. Skeleton integrity (automatic)

```bash
python "Final Project/tools/check_skeleton.py"
```
- `PROBLEM STRICT ...` or student_original/ altered → stop, report, restore only with the user's approval
  (the original is in student_original/ and git).
- `RELEASE` changes → each must be approved and listed in handoff.md; remind that the grading uses the originals,
  so scores must be confirmed with unmodified release files (make_submission.py warns otherwise).
- For each modified FREE file, show `git diff --no-index "Final Project/student_original/<f>" "Final Project/student/<f>"`
  summary and check no line marked `Do not change` / `Do not modify` was touched.

## 2. Rules review (read the code; the script cannot judge this)

Read all of `agent/` (except `training/`) and the training entry points. Flag, with file:line:
- Hand-written driving rules: conditions on sensor values that choose, override, or clamp actions
  (e.g. `if lidar.min() < x: brake`), emergency-stop logic, speed limiters based on sensors.
- Any controller (PID, pure pursuit, Stanley, MPC) in `act()`, or the policy outputting a trajectory/waypoints that
  code then tracks. Allowed: scaling, clipping, discrete index → value table, target angle → steer conversion.
- Controller outputs (e.g. from `third_party/carla_agents`) fed into the observation or mixed into the action.
  Rule-based controllers are allowed only in data-collection scripts.
- Simulator info in the observation: `import carla`, `gym_carla.course` values, other actors' positions. Only the
  `sensors` dict keys (README §5) and declared sensors are allowed. (Reward/termination may use simulator info.)
- RL is part of the final model: the submitted weights come from an RL run (IL-only weights are not enough).

## 3. Agent self-containment

- `SENSORS` entries mounted on the car (reasonable x/y/z), names unique and not clashing with base keys.
- Every file opened via `os.path.join(folder, ...)`; `torch.load(..., map_location='cpu')`; no imports from
  outside `agent/`; extra packages noted (they go into agent/requirements.txt at submission).
- `act()` speed: estimate per-call time on CPU (network size, preprocessing); must stay well under 0.5 s average.

## 4. Submission (`submit` level)

- `agent/training/` contains copies of everything used to train (train_rl.py, training.py, IL scripts if used,
  changed gym_carla files, configs) and no data, logs or checkpoints. `agent/` has no stale models.
- Remind the user to run (needs CARLA, takes 3 full runs; ask first, do not train or edit agent/ meanwhile):
  `python make_submission.py --name <studentid_name>` → must print `RESULT: READY TO SUBMIT`; read every warning.
- Report PDF name `<studentid_name>_report.pdf`, outside agent/. Deadline 2026-12-20 23:59.

## Output

Korean report: PASS / WARN / FAIL per section, each finding with file:line and the rule it relates to
(quote the README/Instructions line). If a rule is ambiguous for the case at hand, list it as a question for the user.
