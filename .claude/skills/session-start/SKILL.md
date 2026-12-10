---
name: session-start
description: Start-of-session routine for the CARLA RL final project. Checks which PC this is, git sync with GitHub, integrity of student_original/ and the protected skeleton files, then summarizes handoff.md (running trainings, next tasks). Use at the beginning of every work session, after switching PCs, or when the user says 작업 시작 / 이어서 하자 / resume.
---

# session-start

Goal: within a few minutes, know where we are and whether it is safe to edit code on this PC.

## Steps

1. **Run the preflight** from the repository root (any Python 3.8+ works; it is stdlib only):
   ```bash
   python "Final Project/tools/preflight.py"
   ```
   If `python` is not on PATH, use the `python` path from `Final Project/.machine.json`, or a miniconda python.
   Add `--env` when the training environment matters for today's task.

2. **Act on the git state** (never merge, rebase or force anything automatically):
   - behind > 0 and working tree clean → `git pull --ff-only`, then report what came in (`git log --oneline HEAD@{1}..HEAD`).
   - behind > 0 with local changes, or ahead and behind (diverged) → stop and ask the user how to proceed.
   - ahead > 0 → tell the user there are unpushed commits from this PC.
   - `.machine.json` missing → ask the user for the machine id (local / lab) and help create it from `machine.example.json`.

3. **Skeleton check result**: any `PROBLEM` (STRICT file changed, student_original/ altered) blocks work: report it and
   ask before doing anything else. `WARN` lines about RELEASE files: confirm they are known and recorded in handoff.md.

4. **Read** `Final Project/handoff.md` (whole file) and skim `Final Project/EXPERIMENTS.md`. Check the
   instructions file only for the parts relevant to today's task.

5. **Report to the user in Korean**, short:
   - 이 PC / 마지막 작업 PC와 일시 / git 동기화 결과
   - 진행 중인 학습 (다른 PC에서 돌고 있는 것 포함) — 그 실험 폴더는 건드리지 않는다
   - 현재 단계, 다음 작업 1–3개, 사용자 결정 대기 항목
   - 이 PC에서 지금 할 수 있는 일과 막혀 있는 일 (환경 미구축, 체크포인트가 다른 PC에만 있음 등)
   Then ask what to work on if the user has not said so.

If handoff.md looks stale (its "마지막 작업" PC differs from git's last commit author/time pattern, or a training is
marked running but is clearly over), point it out instead of trusting it.
