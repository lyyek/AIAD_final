---
name: session-end
description: End-of-session routine for the CARLA RL final project. Rewrites handoff.md as a current-state snapshot, registers experiments in EXPERIMENTS.md, verifies the skeleton, and prepares the commit/push so another PC or a fresh session can continue. Use when the user says 작업 종료 / 마무리 / 오늘은 여기까지, before switching PCs, or when a task is finished, interrupted or failed.
---

# session-end

## Steps

1. **Collect facts** (do not write from memory alone):
   - `git status --porcelain` and `git diff --stat` — what changed this session.
   - Running or finished trainings: experiment folders touched today, last lines of their logs, checkpoint files and sizes.
   - `python "Final Project/tools/check_skeleton.py" --quiet` — must end with `RESULT: OK`. If not, report before anything else.

2. **Rewrite `Final Project/handoff.md`** section by section as the *current* state (do not append history):
   - Header: date/time (local), this PC's `machine_id`, tool used.
   - 진행 중인 학습: every training still running on any PC, with how to check it and when it should end.
   - 현재 단계, 완료된 작업 (keep it a summary; drop items no longer useful for continuing).
   - 모델·알고리즘 구조, 주요 수정 파일과 이유, 학습 설정과 실행 명령 (copy-pasteable, relative paths).
   - 결과와 체크포인트 위치: which PC / shared folder holds which file.
   - 문제: new problems with cause; mark solved ones and remove old solved ones that no longer matter.
   - 검증 완료 / 미검증: state the verification level honestly (ran a unit check, ran in CARLA, ran evaluate.py x3 ...).
   - 다음 작업: ordered, concrete, each marked [승인 필요] / [사용자 결정] where it applies.
   - 최근 작업 로그: add one line for this session, keep the latest 5.
   If the session was interrupted or something failed, record what was attempted, the error, and the suspected cause.

3. **Update `Final Project/EXPERIMENTS.md`** for every training started, stopped or evaluated this session
   (status, steps, DS, checkpoint location). If checkpoints must move to the other PC, write their SHA256 into
   `experiments/<ID>/checkpoints.sha256` and say so in handoff.md.

4. **Commit**: show the user the file list and a proposed message, then commit. Never stage `*.pth`, data, logs,
   `.machine.json` (the .gitignore should already prevent it: verify with `git status`).

5. **Push**: ask the user, then `git push`. After pushing, confirm `ahead 0`.
   If the user is switching PCs, remind them of the "떠나는 PC" checklist in `docs/multi_pc_workflow.md` §5.

6. Final message to the user (Korean): what was done, what is verified vs not, what the next session should do first.
