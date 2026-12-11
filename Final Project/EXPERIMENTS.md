# EXPERIMENTS — 실험 등록부

모든 학습 실행을 한 줄씩 등록한다. 보고서의 방법 설명과 Novelty(베이스라인 대비 효과) 근거로 사용한다.
상세 설정·로그·평가 결과는 `student/experiments/<ID>/`에 있다 (구조: `docs/multi_pc_workflow.md` §4).

- **ID**: `YYYYMMDD-HHMM_<machine>_<name>` (machine = `local` | `lab`)
- **상태**: planned / running / stopped(중단, 재개 가능) / failed / done
- **DS**: `evaluate.py` 3회 평균 Driving Score. 학습 return이 아님. 미평가면 `-`
- **ckpt 위치**: 체크포인트가 실제로 있는 곳 (`local`, `lab`, `shared`(공유 폴더) 중 해당 항목 모두)

## 실험 목록

| ID | 상태 | 베이스라인 / 바꾼 점 (한 가지) | 주요 설정 | steps | DS (RC / IP) | ckpt 위치 | 비고 |
|---|---|---|---|---:|---|---|---|
| `20261210-16xx_lab_ppo-lidar-base` (정확한 ID는 zip 수령 후 기입) | stopped (결과 위치 미확인) | **A 베이스라인**: `agent/` = lidar_2d + ego 9, MLP 256×2 | PPO 스켈레톤 기본값, mix, seed 42, pedal init 0.3, 기본 보상, `--max-hours 2`, 코드 = commit `e090b0c` | (약 1.5 h 분) | - | lab | 2026-12-10 16:30경 시작 (RTX 4070, conda `ye`), 약 1.5 h 후 사용자가 중단. 결과를 복사해 갔으나 로컬에서 zip 미발견 → 위치 확인 후 등록 |
| `20261210-1555_local_ppo-camlidar` | done (학습 실패) | **C**: A + 전방 카메라(CNN) (`agent_camlidar/`) | A와 동일, 500 update, 코드 = commit `e090b0c` | 1,024,000 | 미평가 (정지 정책) | local | 6.1 h, 22:03경 종료. 출발 지점에서 정지하는 정책으로 수렴: update 51 이후 에피소드의 약 100 %가 too_slow, 평균 진척 0.3–0.6 m, goal 0. 최종 pedal 평균 약 −0.8 (브레이크). best avg −115.3은 update 7 |
| `20261211-0348_local_r1-pedal05` | done | A + **pedal init 0.5** (0.3은 CARLA 스로틀 문턱 아래: 상수 0.3 → 0.9 m/s, 0.4 → 4.4 m/s, 0.5 → 15 m/s) | mix, seed 42, 50 update, 보상 base, 행동 [pedal, 조향 변화율] | 102,400 | 미평가 | local | 0.5 h. **개선 없음**: 최종 avg10 −85, best −58.6, goal 0. update 26–50 에피소드의 약 70 %가 too_slow, S1 평균 진척 35–42 m. 조향 변화율 노이즈 누적이 그대로 남음 |
| `20261211-0419_local_r2-stall` | done | R1 + **보상 `stall`** (속도 < 1 m/s면 step당 −0.1) | R1과 동일, `--reward stall` | 102,400 | 미평가 | local | 0.5 h. 최종 avg10 −58.8, best −33.2, goal 0. S2만 진척 증가(평균 600 m대, 최대 832 m), S1은 오히려 악화(평균 20–31 m). R1과 차이가 시드 노이즈 수준이라 효과 불확실 |
| `20261211-0449_local_r3-steer` | done | R1 + **조향각 직접 출력** (`agent_steer/`, control dict, 초기 조향 std 0.15) | R1과 동일 | 102,400 | **9.26** (RC 33.33 / IP 0.278), best = update 20 | local (`agent_steer/model.pth` = update 20) | 0.5 h. **확실한 개선**: 최종 avg10 +127, best +201.9, goal 25회 (S2 완주 13, S3 완주 10, S1 2). 실패는 대부분 collision: S1·full은 진척 205–230 m(보행자 횡단보도 207 m), S2는 평균 720–760 m(저속 차량). std 0.32 → 0.25, approx_kl 0.028·clip 0.26으로 다소 높음 |
| `20261211-0911_local_ppo-camlidar-steer` | done (학습 실패) | **C-steer**: C + 조향각 직접 출력 (`agent_camlidar_steer/`, R3와 같은 행동 변경) | mix, seed 42, 500 update, 보상 base, pedal init 0.5 | 1,024,000 | **0.00** (update 13 / 20 / 30 모두, RC 0) | local | 6.3 h, 15:30경 종료. 초반 최고 avg10 +289.8 (update 13, R3보다 높음) 후 붕괴, update 300 이후 too_slow 약 100 % (정지 정책). approx_kl 0.04–0.16·clip_frac 0.3–0.5로 update가 너무 큼. 평가: 결정적 정책이 3개 체크포인트 모두 240 m(구간 1 끝) 전에 정적 물체 충돌·차선 이탈 후 무진척/이탈 종료 |
| `20261211-1626_local_csteer-kl-stall` | running | C-steer + **target_kl 0.02 + 보상 `stall`** (안정화 묶음, 두 변경 동시) | mix, seed 42, 200 update, `--target-kl 0.02 --reward stall` | (진행 중) | - | local | 12-11 16:26 시작, 약 2.7 h. 17:00 기준 update 40: avg10 +277.7 (best), approx_kl 0.011–0.018 (지난 C-steer는 같은 시점 0.04–0.07). 비교 대상: `20261211-0911` (붕괴 여부). 주의: stall은 S1 대기에도 벌점 |

설정 공통 기준(두 실험 동일): lr 3e-4, γ 0.99, λ 0.95, clip 0.2, K_epoch 10, T_horizon 2048, minibatch 256, reward_scale 0.1,
보상 = 진행 1.0/m − 차선 이탈 5.0/회 − 0.1×|조향 변화|, 종료 goal +100 / collision·stall·deviation −100 (`gym_carla/envs/training.py`, git commit으로 고정).

## 비교 요약 (보고서용)

베이스라인 대비 효과가 확인된 변경만 여기에 정리한다 (같은 평가 조건, 3회 평균).

| 변경 | 베이스라인 ID | 실험 ID | DS 변화 | 학습 곡선 / 기타 근거 |
|---|---|---|---|---|
| | | | | |

짧은 비교 R1–R3 (A 기반, 50 update, seed 1개, 학습 return 기준, DS 미평가): 조향각 직접 출력(R3)만 뚜렷한 효과. 공식 평가 전이라 위 표에는 아직 넣지 않음.
