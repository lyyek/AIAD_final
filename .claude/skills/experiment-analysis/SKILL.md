---
name: experiment-analysis
description: Analyze training logs and evaluation results of CARLA RL experiments and compare experiments against a baseline, producing tables/plots and conclusions usable in the final report's novelty section. Use when a training run finished or was stopped, when the user asks how training is going, or to compare two or more experiments.
argument-hint: "[experiment ID(s), or 'all']"
---

# experiment-analysis

Sources, per experiment (`student/experiments/<ID>/`, see `docs/multi_pc_workflow.md` §4): `config.json`,
`metrics.csv`, `episodes.csv`, `eval/`, `notes.md`; plus the console log if that is all there is (skeleton format:
`# episode ... | score | steps | route m | end_reason` and `== update ... | avg score(10 ep) ...`).
If the data lives on the other PC, say so instead of guessing.

## Single run

1. Learning progress: return (moving average), episode length, `route_s` reached, per segment if `mix` was used.
2. Episode end reasons over time (goal / collision / too_slow / route_deviation / time_over): where and why episodes end.
   Map `route_s` at failure to the course: S1 ≈ 207 m, highway entry ≈ 342 m, S2 ≈ 545–965 m, S3 ≈ 1,050/1,095/1,140 m.
3. PPO health: policy loss, value loss / explained variance, entropy or std, approx KL, clip fraction — collapse,
   divergence, NaN, std shrinking to zero.
4. Throughput: steps/s and wall time per update → time to reach N updates on local (2080 Ti) vs lab (3090).
5. Official performance only from `evaluate.py` (3-run mean DS, RC, IP, collisions by type, lane departures).
   Training return is not the score.

## Comparing runs

- Compare only like with like: same evaluation (3 runs), same segment schedule, similar step budget. State any
  difference in conditions (code commit, seed, steps) that weakens the comparison.
- Table: ID | the one change | steps | DS mean (± spread over runs) | RC | IP | main failure.
- Plots (if matplotlib is installed; otherwise CSV + text): return vs env steps with all runs on one axis;
  failure location histogram. Save under `Final Project/report_assets/` with the experiment IDs in the file name.
- With one seed per config and 3 evaluation runs, small DS differences are noise: say so.

## Output

- Korean summary for the user: what worked, what failed and the likely cause, one recommended next experiment
  (one variable at a time, fits the remaining days and the lab PC's ~5 h/day).
- Update `Final Project/EXPERIMENTS.md` (status, DS, notes) and, for confirmed improvements, the "비교 요약" table.
