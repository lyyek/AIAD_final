# handoff.md — 현재 상태

> 이 파일은 **현재 상태의 스냅샷**이다. 이력을 덧붙이지 말고 각 섹션을 최신 내용으로 고쳐 쓴다.
> 과거 경과는 맨 아래 "최근 작업 로그"(최근 5개까지)와 git log, `EXPERIMENTS.md`에 남긴다.

**마지막 작업:** 2026-12-10 15:25 · 로컬 PC (`local`) · Claude Code (VS Code)
**마감까지:** 10일 (2026-12-20 23:59)

---

## 1. 진행 중인 학습

| PC | 실험 ID | 시작 | 예상 종료 | 상태 확인 방법 |
|---|---|---|---|---|
| 없음 | | | | |

## 2. 프로젝트 목표와 현재 단계

- 목표: RL이 포함된 end-to-end 정책으로 Town05 경로 1,185 m 완주 + S1/S2/S3 무충돌 → Driving Score 최대화. 보고서에 베이스라인 대비 Novelty 제시.
- **현재 단계: 2 진행 중.** 학습 파이프라인(TODO 구현 + 실험 폴더·체크포인트·재개) 구현·검증 완료.
  **센서/관측 설계와 초기 탐색(pedal) 설정을 사용자에게 확인받은 뒤** 베이스라인 학습(단계 3)을 시작한다.
- 단계 계획(초안): 0 환경 구성 → 1 로컬 환경 구축 → 2 TODO 구현·체크포인트 → 3 베이스라인 학습·평가 → 4 개선(Novelty) 실험 → 5 제출 점검·보고서.

## 3. 완료된 작업

- 작업 환경: `student_original/`(읽기 전용, MANIFEST 69/69), 규칙·문서(`CLAUDE.md`, `handoff.md`, `EXPERIMENTS.md`, `docs/`), 점검 도구(`tools/`), 권한 가드·스킬 5개(`.claude/`), `.gitattributes`·`.gitignore`.
- 로컬 PC 환경: conda `carla`(Python 3.12.16, carla 0.9.16, torch 2.14.1+cu126, requirements 전체), CARLA 서버 `C:\CARLA_0.9.16` + DirectX 런타임. 서버·Town05·`carla-v0` 동작 확인.
- 학습 코드 (단계 2):
  - `agent/agent.py`: `ActorCritic` 구현 (actor/critic 분리 MLP 256-256 tanh, tanh 평균 + 학습되는 log_std, 초기 std 0.5, orthogonal init).
  - `train_rl.py`: PPO 업데이트(GAE, clipped surrogate, value MSE, entropy, grad clip, 배치 단위 advantage 정규화, 선택적 target_kl), 통계(policy/value loss, entropy, approx_kl, clip_frac, explained_var, std). 실험 폴더·CSV 로그·체크포인트·`--resume`·`--max-hours`·`--horizon`·`--total-updates` 추가. **`agent/model.pth`를 더 이상 자동으로 덮어쓰지 않음.**
  - `promote_model.py` (신규): 체크포인트 → `agent/model.pth` (model+obs_rms만, 기존 파일은 `models/`에 백업, `models/promote_log.txt` 기록).
  - `gym_carla/envs/training.py`: 기본 보상 = 진행 거리(1.0/m) − 차선 이탈 이벤트(5.0/회) − 조향 변화(0.1×|steer_rate|). 종료 보상은 스켈레톤 그대로(goal +100, collision/stall/deviation −100).
  - `train_il.py`: `compute_loss` = 정책 평균과 기록된 행동의 MSE (behaviour cloning).

## 4. 현재 모델·알고리즘 구조

- 센서: 전방 RGB 카메라 160×120 1개 (스켈레톤 기본, **변경 여부 결정 대기**).
- 관측: `make_obs()` = ego 9개 + 카메라 60×80×3 flatten → `OBS_DIM = 14409` (스켈레톤 기본). `RunningMeanStd` 정규화.
- 행동: `[pedal, steering rate]` ∈ [−1, 1]², Gaussian, 평가 시 평균.
- 네트워크: `ActorCritic` MLP (위). 알고리즘: PPO (스켈레톤 하이퍼파라미터 그대로: lr 3e-4, γ 0.99, λ 0.95, clip 0.2, K_epoch 10, T_horizon 2048, minibatch 256, total_updates 500, reward_scale 0.1, ent_coef 0).

## 5. 주요 수정 파일과 이유

| 파일 | 변경 | 이유 |
|---|---|---|
| `agent/agent.py` | `ActorCritic` 구현 (TODO) | 과제 TODO. 관측 형태와 무관한 MLP 베이스라인 |
| `train_rl.py` | PPO 업데이트(TODO) + 실험 관리·재개 | 과제 TODO / 두 PC 간 덮어쓰기 방지, 중단 학습 재개, 연구실 시간 제한 |
| `promote_model.py` | 신규 | 제출 모델은 평가로 골라 명시적으로만 교체 |
| `gym_carla/envs/training.py` | 기본 보상 (TODO) | 과제 TODO. 단순한 진행 거리 기반 베이스라인 |
| `train_il.py` | IL loss (TODO) | 선택 사항이지만 IL 사전학습을 쓸 경우 바로 사용 가능하도록 |

RELEASE·STRICT 파일 변경 없음 (`tools/check_skeleton.py` OK).

## 6. 학습 설정과 실행 명령 (`student/`에서, conda `carla`, CARLA 서버 먼저 실행)

```bash
C:\CARLA_0.9.16\CarlaUE4.exe -RenderOffScreen          # 서버 (창 없이). 실제 프로세스: CarlaUE4-Win64-Shipping.exe
python train_rl.py --name ppo-base --segment mix --render 0 [--max-hours 4.5]   # → experiments/<시각>_<PC>_ppo-base/
python train_rl.py --resume experiments/<ID>             # 중단된 학습 재개 (다른 PC면 새 폴더 + parent)
python promote_model.py experiments/<ID> best             # 평가할 모델을 agent/model.pth로
python evaluate.py                                        # 공식 평가 3회
python "../tools/check_skeleton.py"                       # 원본 대비 검증
```

## 7. 학습 결과와 체크포인트 위치

없음 (본 학습 미실시). 스모크 테스트 산출물은 검증 후 삭제함. `EXPERIMENTS.md` 참고.

## 8. 환경 상태 (PC별)

| 항목 | 로컬 PC | 연구실 PC |
|---|---|---|
| `.machine.json` | 작성 완료 (`artifact_dir` 미정) | 미작성 |
| conda 환경 `carla` | Python 3.12.16, carla 0.9.16, torch 2.14.1+cu126 (CUDA OK, sm_75), numpy 1.26.4, gym 0.25.2, pygame 2.6.1, py_trees 0.8.3, networkx 3.4.2, shapely 2.0.7, ephem 4.2.1, six 1.17.0 | 미구축 |
| CARLA 0.9.16 서버 | `C:\CARLA_0.9.16`, 실행 확인 (DirectX June 2010 런타임 필요) | 미확인 |
| GPU | RTX 2080 Ti 11 GB | RTX 3090 (사용자 제공 정보) |
| Claude Code | VS Code 확장 v2.1.339 | 미확인 |
| OS | Windows 11 | 미확인 |

## 9. 발견된 문제와 해결 여부

| 문제 | 상태 |
|---|---|
| Windows `core.autocrlf=true` → 다른 PC clone 시 MANIFEST 해시 불일치 (테스트: 54개 파일) | 해결: `.gitattributes` `* -text` |
| 스켈레톤 `train_rl.py`가 `agent/model.pth` 덮어씀, optimizer·step 미저장 | 해결: 실험 폴더 + `last.pth`(전체 상태) + `promote_model.py` |
| `--resume` 시 `TypeError: RNG state must be a torch.ByteTensor` (map_location=cuda로 RNG 상태가 GPU로 이동) | 해결: `.cpu()` 변환 후 복원 |
| conda 기본 채널 ToS 미동의 | 우회: conda-forge |
| `CarlaUE4.exe` 즉시 종료 (레거시 DirectX DLL 없음) | 해결: 사용자가 DirectX 런타임 설치 |
| **초기 정책이 거의 움직이지 않음**: pedal 평균 0, std 0.5 → 절반은 브레이크 → 스모크 테스트 첫 에피소드 40 s 동안 1.2 m, `too_slow` | 미해결: pedal 초기 bias 등 사용자 결정 대기 |
| 무작위 데이터 단위 테스트에서 approx_kl 0.20 / clip_frac 0.65 (실제 rollout에서는 0.012–0.020 / 0.17–0.24) | 관찰 중: 학습 중 KL이 크면 `target_kl` 설정 |

## 10. 검증 완료 / 미검증

**검증 완료 (실제 실행)**
- 원본 보존·무결성: `student_original/` MANIFEST 69/69, `check_skeleton.py` 탐지 기능(스크래치 복사본), git 변조 탐지.
- 환경: torch CUDA (2080 Ti matmul), CARLA 서버 접속·Town05, `carla-v0` reset/step.
- 센서별 속도 (S1, 300 step, 로컬): `lidar_2d` 51.4 / 카메라 43.5 / 카메라+lidar 40.5 steps/s.
- 단위 테스트 (CARLA 없이): `ActorCritic` 출력 형태·범위, **GAE가 독립 참조 구현과 일치 (오차 1.6e-7)**, PPO 업데이트 1회 (손실 유한, 파라미터 13/13 변경), 학습 체크포인트를 공식 `Agent`가 로드 (`act()` 0.4 ms, CPU).
- CARLA 스모크 테스트: `train_rl.py` 2 update × 256 step → 실험 폴더·CSV·`best.pth`·`last.pth` 생성 → `--resume`으로 update 3 이어서 진행 (steps·episodes·best 유지) → `--machine lab` 재개 시 새 폴더 + parent, 원래 폴더 불변 → `promote_model.py` → `evaluate.py --runs 1` 정상 실행 (DS 0, 미학습 모델로 예상된 결과).

**미검증**
- 실제 학습이 수렴하는지 (본 학습 미실시), `--max-hours` 종료, Ctrl+C 중단 후 재개, `target_kl` 조기 종료, `train_il.py` 실데이터 학습.
- 연구실 PC 전반, `preflight.py`의 `git fetch` 경로.

## 11. 다음 작업 (우선순위)

1. **[사용자 결정]** 베이스라인 센서·관측 설계 (카메라 유지 / `lidar_2d` 중심 / 둘 다) 및 초기 pedal bias.
2. 결정 반영 (`agent/agent.py`의 `SENSORS`, `make_obs`, `OBS_DIM`, 필요 시 `ActorCritic` 초기화) → 단위 테스트·스모크 테스트.
3. **[승인 필요]** 베이스라인 학습 (예: `--segment S1`으로 짧게 학습 곡선 확인 → `mix`) → `evaluate.py` → `EXPERIMENTS.md` 등록.
4. 연구실 PC 최초 설정: clone → conda `carla` 환경 (`docs/multi_pc_workflow.md` §2) → `.machine.json` → `/session-start`.
5. **[사용자 결정]** PC 간 체크포인트 이동 매체, 연구실 PC OS·원격 접속 규정.

## 12. 결정이 필요한 사항 / 사용자 확인 대기

- 위 1번 (센서·관측, pedal 초기화).
- 체크포인트 이동 매체, 연구실 Remote Control 사용 가능 여부.

---

## 최근 작업 로그 (최근 5개만 유지, 오래된 것부터 삭제)

- 2026-12-10 · local · 작업 환경 구성: 원본 보존, 규칙·문서·도구·스킬·권한 가드 작성.
- 2026-12-10 · local · conda `carla` + carla/torch/requirements 설치, CARLA 서버 설치. DirectX 누락으로 실행 실패.
- 2026-12-10 · local · DirectX 설치 후 서버·Town05·`carla-v0` 확인 (47.6 steps/s). 로컬 환경 구축 완료.
- 2026-12-10 · local · 단계 2: ActorCritic, PPO update, 기본 보상, IL loss, 실험 폴더·체크포인트·재개·promote 구현. 단위·스모크·재개·평가 경로 검증. 센서별 속도 측정.
