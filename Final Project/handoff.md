# handoff.md — 현재 상태

> 이 파일은 **현재 상태의 스냅샷**이다. 이력을 덧붙이지 말고 각 섹션을 최신 내용으로 고쳐 쓴다.
> 과거 경과는 맨 아래 "최근 작업 로그"(최근 5개까지)와 git log, `EXPERIMENTS.md`에 남긴다.

**마지막 작업:** 2026-12-10 15:50 · 로컬 PC (`local`) · Claude Code (VS Code)
**마감까지:** 10일 (2026-12-20 23:59)

---

## 1. 진행 중인 학습

| PC | 실험 ID | 시작 | 예상 종료 | 상태 확인 방법 |
|---|---|---|---|---|
| 없음 (A: 오늘 연구실에서 시작 예정, C: 로컬에서 사용자 승인 후 시작 예정) | | | | |

학습을 시작하면 이 표에 기록한다. 확인: `experiments/<ID>/metrics.csv` 마지막 줄, `episodes.csv`.

## 2. 프로젝트 목표와 현재 단계

- 목표: RL이 포함된 end-to-end 정책으로 Town05 경로 1,185 m 완주 + S1/S2/S3 무충돌 → Driving Score 최대화. 보고서에 베이스라인 대비 Novelty 제시.
- **현재 단계: 3 시작 직전.** 학습 파이프라인 + 두 에이전트 변형(A, C) 구현·검증 완료.
  - **A 베이스라인 (`agent/`)**: 오늘 연구실 PC에서 학습 (남은 사용 시간 약 3.5 h).
  - **C (`agent_camlidar/`)**: 로컬 PC에서 학습 (사용자 승인 후).
- 단계 계획: 0 환경 구성 → 1 로컬 환경 → 2 TODO 구현·체크포인트 → **3 베이스라인(A)·C 학습·평가** → 4 개선(Novelty) 실험 → 5 제출 점검·보고서.

## 3. 완료된 작업

- 작업 환경: `student_original/`(읽기 전용, MANIFEST 69/69), 규칙·문서, 점검 도구(`tools/`), 권한 가드·스킬 5개(`.claude/`), `.gitattributes`·`.gitignore`.
- 로컬 PC 환경: conda `carla`(Python 3.12.16, carla 0.9.16, torch 2.14.1+cu126, requirements), CARLA 서버 `C:\CARLA_0.9.16` + DirectX 런타임.
- 학습 파이프라인: PPO 업데이트, 실험 폴더·CSV·체크포인트·`--resume`·`--max-hours`, `promote_model.py`, 기본 보상, IL loss.
- 에이전트 두 변형 (둘 다 pedal 초기 평균 0.3, 사용자 결정):
  - A `agent/agent.py`: SENSORS = `lidar_2d`, obs 99 = ego 9 + lidar 90 (50 m에서 자르고 0..1), MLP actor/critic 256×2 (파라미터 18.4만).
  - C `agent_camlidar/agent.py`: SENSORS = 카메라 160×120 + `lidar_2d`, obs 14499 = [ego 9 + lidar 90 | 이미지 60×80×3], CNN(16-32-32, 공유) → 256 + 벡터 → actor/critic 헤드 (파라미터 59.2만).
  - `train_rl.py`, `promote_model.py`에 `--agent` 옵션. 체크포인트에 사용한 agent 폴더 기록 (다른 폴더로 재개하면 오류).
  - `tools/check_skeleton.py`: `agent*/` 폴더 모두 검사.

## 4. 현재 모델·알고리즘 구조

- 행동: `[pedal, steering rate]` ∈ [−1, 1]², Gaussian (tanh 평균, 학습되는 log_std, 초기 std 0.5), 평가 시 평균.
- 알고리즘: PPO (스켈레톤 하이퍼파라미터: lr 3e-4, γ 0.99, λ 0.95, clip 0.2, K_epoch 10, T_horizon 2048, minibatch 256, total_updates 500, reward_scale 0.1, ent_coef 0, max_grad_norm 0.5).
- 보상: 진행 1.0/m − 차선 이탈 이벤트 5.0/회 − 0.1×|조향 변화|; 종료 goal +100, collision/stall(40 s)/route_deviation −100. 학습 segment `mix` (S1 0.3, S2 0.3, S3 0.2, full 0.2).
- 센서·관측·네트워크: 위 §3 (A / C).

## 5. 주요 수정 파일과 이유

| 파일 | 변경 | 이유 |
|---|---|---|
| `agent/agent.py` | A: lidar 센서·관측, `ActorCritic` MLP, pedal 초기 bias | 베이스라인. 관측이 작아 짧은 시간에 학습 가능성이 가장 높음 |
| `agent_camlidar/agent.py` (신규) | C: 카메라+lidar, CNN | A와 비교할 변형 (카메라 정보의 효과 → Novelty 후보) |
| `train_rl.py` | PPO 업데이트 + 실험 관리·재개 + `--agent` | 과제 TODO / 두 PC 덮어쓰기 방지·재개 / 두 변형 학습 |
| `promote_model.py` (신규) | 체크포인트 → `<agent>/model.pth`, `--agent` (실험 설정에서 자동 판별) | 제출 모델은 평가로 골라 명시적으로 교체 |
| `gym_carla/envs/training.py` | 기본 보상 | 과제 TODO |
| `train_il.py` | IL loss (BC, MSE) | 과제 TODO (선택). `agent/`만 지원 (`load_agent_module('agent')` 그대로) |
| `tools/check_skeleton.py` | 모든 `agent*/` 검사 | 두 제출 후보 폴더 |

RELEASE·STRICT 파일 변경 없음 (`check_skeleton.py` OK).

## 6. 학습 설정과 실행 명령 (`Final Project/student/`에서, conda `carla`, CARLA 서버 먼저 실행)

```bash
C:\CARLA_0.9.16\CarlaUE4.exe -RenderOffScreen      # 서버 (로컬 경로). 실제 프로세스: CarlaUE4-Win64-Shipping.exe
# A 베이스라인 (연구실)
python train_rl.py --name ppo-lidar-base --segment mix --render 0 --max-hours 2.5
# C (로컬)
python train_rl.py --agent agent_camlidar --name ppo-camlidar --segment mix --render 0
# 재개 / 평가
python train_rl.py --resume experiments/<ID> [--max-hours H]     # agent 폴더는 체크포인트 설정대로 맞춰야 함
python promote_model.py experiments/<ID> best                     # agent 폴더 자동 판별
python evaluate.py [--agent agent_camlidar]                       # 공식 평가 3회
python "../tools/check_skeleton.py"
```

예상 속도 (로컬 실측, S1): A 약 48 steps/s → 2048스텝 update 약 43 s / C 약 39 steps/s → 약 53 s. PPO 업데이트 자체는 1 s 미만.
→ A를 2.5 h 돌리면 약 200 update (약 42만 steps, 연구실 CPU에 따라 다름). C 500 update ≈ 7.5 h.

## 7. 학습 결과와 체크포인트 위치

없음 (본 학습 미실시). `EXPERIMENTS.md`에 A·C를 planned로 등록함.

## 8. 환경 상태 (PC별)

| 항목 | 로컬 PC | 연구실 PC |
|---|---|---|
| `.machine.json` | 작성 완료 (`artifact_dir` 미정) | 미작성 |
| conda 환경 `carla` | Python 3.12.16, carla 0.9.16, torch 2.14.1+cu126 (sm_75 OK), requirements 전체 | 미구축 |
| CARLA 0.9.16 서버 | `C:\CARLA_0.9.16`, 실행 확인 | 미확인 (중간 프로젝트 설치본이 있을 수 있음) |
| GPU | RTX 2080 Ti 11 GB | RTX 3090 (사용자 제공) |
| OS / Claude Code | Windows 11 / VS Code 확장 v2.1.339 | 미확인 |

## 9. 발견된 문제와 해결 여부

| 문제 | 상태 |
|---|---|
| Windows `core.autocrlf=true` → clone 시 MANIFEST 해시 불일치 | 해결: `.gitattributes` `* -text` |
| 스켈레톤이 `agent/model.pth` 덮어씀, 재개 불가 | 해결: 실험 폴더 + `last.pth` + `promote_model.py` |
| `--resume` 시 RNG 상태 GPU 이동 오류 | 해결 |
| 초기 정책이 거의 움직이지 않음 (pedal 평균 0) | 해결: pedal 초기 평균 0.3 (사용자 결정) |
| **무작위 초기 정책이 S1에서 10–30 m 가다 충돌·정체**: 조향 "변화율" 노이즈가 누적되어 차선 밖으로 흐름. 조향 노이즈 σ 0.5/0.2/0.1 → 평균 19/17/10 m (각 4회), σ를 줄여도 개선 없음 | 관찰: 행동 표현(조향 각도 직접 출력 등)이 Novelty 후보. 베이스라인은 스켈레톤 형식 유지 |
| lidar_2d가 S1 출발점에서 중앙값 7.3 m (도로변 물체 감지로 추정) | 미확인 (학습에 문제가 되면 분석) |

## 10. 검증 완료 / 미검증

**검증 완료 (실제 실행)**
- 원본 보존·무결성, 로컬 환경(CUDA, CARLA 서버, Town05, `carla-v0`).
- 센서별 속도 (S1, 로컬): lidar 51.4 / 카메라 43.5 / 카메라+lidar 40.5 steps/s (학습 루프 포함: A 48, C 39).
- A·C 각각 단위 테스트: 출력 형태·범위, **pedal 초기 평균 0.297**, GAE 참조 구현 일치(오차 ≤ 2.4e-7), PPO 업데이트, `make_obs` 길이 = OBS_DIM (99 / 14499), 공식 `Agent` 로드 (`act()` CPU 0.2 / 0.8 ms).
- CARLA 스모크 테스트: A·C 각각 2 update × 512 step 학습, 이전 스모크에서 재개(같은 PC/다른 PC), `promote_model.py`(C는 agent 폴더 자동 판별), `evaluate.py --runs 1` (A, C 모두 로드·주행 정상, 미학습이라 DS 0).

**미검증**
- 실제 학습 수렴, `--max-hours` 종료, Ctrl+C 중단 후 재개, `target_kl` 조기 종료, `train_il.py` 실데이터.
- 연구실 PC 전반.

## 11. 다음 작업 (우선순위)

1. **[연구실 PC, 오늘] A 베이스라인 학습** — 남은 시간 약 3.5 h 기준:
   1. `git pull` (또는 최초면 `git clone https://github.com/lyyek/AIAD_final.git`).
   2. CARLA 0.9.16 서버 확인. 없으면 `docs/multi_pc_workflow.md` §2대로 설치 (zip 7.8 GB, 폴더를 만들고 그 안에 받기, DirectX 런타임 필요할 수 있음).
   3. conda `carla` 환경: `conda create -n carla -c conda-forge --override-channels python=3.12` → `python -m pip install carla==0.9.16` → `python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126` → `cd "Final Project/student"` → `python -m pip install -r requirements.txt`.
   4. `Final Project/machine.example.json` → `Final Project/.machine.json` (`machine_id: "lab"`, 경로 수정). `python "Final Project/tools/preflight.py" --env`.
   5. 서버 실행 → `python train_rl.py --name ppo-lidar-base --segment mix --render 0 --max-hours <H>`.
      **H = 퇴실까지 남은 시간 − 0.5 h** (평가·커밋 시간 확보).
   6. 종료 후: `python promote_model.py experiments/<ID> best` → `python evaluate.py` (3회) → 결과를 `experiments/<ID>/eval/`에 저장하고 `EXPERIMENTS.md`·`handoff.md` 갱신 → commit·push (`config.json`, `metrics.csv`, `episodes.csv`, eval 결과. 체크포인트는 git 제외라 연구실 PC에 남음).
2. **[로컬 PC, 승인 필요] C 학습**: `python train_rl.py --agent agent_camlidar --name ppo-camlidar --segment mix --render 0` (500 update ≈ 7.5 h, 재개 가능).
3. 결과 분석 (`/experiment-analysis`): A vs C를 같은 env steps에서 비교, 실패 위치(S1/S2/S3) 확인 → 보상·행동 표현 개선 계획.
4. **[사용자 결정]** PC 간 체크포인트 이동 매체 (연구실 A 체크포인트를 로컬에서 평가하려면 필요), 연구실 OS·원격 접속 규정.

## 12. 결정이 필요한 사항 / 사용자 확인 대기

- 로컬 C 학습 시작 승인과 학습 시간.
- 체크포인트 이동 매체, 연구실 Remote Control 사용 가능 여부.

---

## 최근 작업 로그 (최근 5개만 유지, 오래된 것부터 삭제)

- 2026-12-10 · local · conda `carla` + carla/torch/requirements 설치, CARLA 서버 설치. DirectX 누락으로 실행 실패.
- 2026-12-10 · local · DirectX 설치 후 서버·Town05·`carla-v0` 확인. 로컬 환경 구축 완료.
- 2026-12-10 · local · 단계 2: ActorCritic, PPO update, 기본 보상, IL loss, 실험 폴더·체크포인트·재개·promote 구현·검증.
- 2026-12-10 · local · A(`agent/`, lidar) / C(`agent_camlidar/`, 카메라+lidar CNN) 구현, pedal 초기 0.3, `--agent` 옵션. 단위·스모크·평가 경로 검증. 초기 탐색 노이즈 실험(σ 무관).
