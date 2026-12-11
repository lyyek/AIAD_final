# handoff.md — 현재 상태

> 이 파일은 **현재 상태의 스냅샷**이다. 이력을 덧붙이지 말고 각 섹션을 최신 내용으로 고쳐 쓴다.
> 과거 경과는 맨 아래 "최근 작업 로그"(최근 5개까지)와 git log, `EXPERIMENTS.md`에 남긴다.

**마지막 작업:** 2026-12-11 17:00 · 로컬 PC (`local`) · Claude Code (VS Code)
**마감까지:** 9일 (2026-12-20 23:59)

---

## 1. 진행 중인 학습

| PC | 실험 ID | 시작 | 예상 종료 | 상태 확인 방법 |
|---|---|---|---|---|
| **local** | **`20261211-1626_local_csteer-kl-stall`** (C-steer + `--target-kl 0.02 --reward stall`, 200 update, mix, seed 42) | 12-11 16:26 | 12-11 약 19:00 | 대시보드 http://127.0.0.1:8765, `experiments/<ID>/train.log` |

- 로컬 프로세스: python PID 33252 (별도 콘솔 창), CARLA 서버 `CarlaUE4-Win64-Shipping` PID 20116, 대시보드 서버 python PID 24536. 이 실험 폴더는 다른 PC에서 건드리지 않는다.
- 중단되면 `python train_rl.py --agent agent_camlidar_steer --resume experiments/20261211-1626_local_csteer-kl-stall` (target_kl·reward는 체크포인트 설정에서 이어받음).
- 17:00 기준 update 40/200: avg10 **+277.7 (best)**, approx_kl 0.018, clip_frac 0.20, std 0.31, 43–49 s/update. 지난 C-steer(`0911`)는 같은 시점(update 34–40)부터 무너졌으므로, **update 50–100에서 유지되는지가 target_kl 효과의 판단 기준**.
- 주의: `stall` 보상은 S1 횡단보도 대기에도 벌점을 준다 (아래 §9). 이 실험은 "target_kl로 붕괴가 멈추는가"를 보는 용도.
- 연구실 A 학습 (`*_lab_ppo-lidar-base`, 12-10 16:30경 시작, 약 1.5 h 후 사용자가 중단): 결과를 복사해 갔다고 했으나 로컬 PC에서 zip을 찾지 못함 (C:\Users\YE, D:, E: 검색). **위치 미확인** → 사용자 확인 대기.

**진행 상황 보기 (대시보드):** 프로젝트 conda 환경(로컬 `carla` / 연구실 `ye`)에서 `python "Final Project/tools/dashboard.py"` (저장소 루트 기준, 기본 포트 8765) → http://127.0.0.1:8765. 모든 `experiments/*/`의 CSV·`train.log`를 15초마다 다시 읽는다.

## 2. 프로젝트 목표와 현재 단계

- 목표: RL이 포함된 end-to-end 정책으로 Town05 경로 1,185 m 완주 + S1/S2/S3 무충돌 → Driving Score 최대화. 보고서에 베이스라인 대비 Novelty 제시.
- 채점: DS = RC × IP, RC = 통과 구간 수 / 3 (구간 끝 240 / 965 / 1,185 m), IP = 1 / (1 + 1.0·보행자 + 0.7·차량 + 0.6·정적 + 0.05·차선 이탈). 속도는 점수에 없음 (600 s 제한만). S1은 횡단보도 앞에서 멈추면 보행자가 비켜 줌, S2는 세 차선 모두 저속 차량(차선 변경 불가, 따라가기), S3는 차선 변경 필요.
- **현재 단계: 4 (개선 실험) 진입.** 지금까지 최고 공식 점수: R3 A-steer **DS 9.26** (240 m 통과, 보행자 충돌, 차선 이탈 20).
- 다음 방향 (사용자와 합의, 12-11): **IL(키보드 주행 데이터) → PPO 미세조정 + 보상 `safe`**. 그다음 후보: 벡터 frame stacking. γ 증가·LiDAR 범위 확대는 우선순위 낮음.
- 단계 계획: 0 환경 → 1 로컬 환경 → 2 TODO 구현 → 3 베이스라인 학습·평가 → **4 개선(Novelty)** → 5 제출 점검·보고서.

## 3. 완료된 작업

- 작업 환경: `student_original/`(읽기 전용, MANIFEST 69/69), 규칙·문서, 점검 도구(`tools/`), 권한 가드·스킬(`.claude/`), `.gitattributes`·`.gitignore`. 로컬 conda `carla`, CARLA `C:\CARLA_0.9.16`.
- 학습 파이프라인: PPO, 실험 폴더(`config.json`·`code/`·`train.log`·CSV·체크포인트), `--resume`·`--max-hours`, `promote_model.py`, `--agent`, 대시보드.
- 에이전트 폴더 (모두 pedal 초기 평균 0.5):

  | 폴더 | 입력 | 행동 | 비고 |
  |---|---|---|---|
  | `agent/` (A) | lidar_2d + 상태 9 (obs 99), MLP | [pedal, 조향 변화율] | 스켈레톤 행동 형식 |
  | `agent_camlidar/` (C) | 카메라 60×80 + lidar + 상태 (obs 14,499), CNN | [pedal, 조향 변화율] | |
  | `agent_steer/` (A-steer) | A와 같음 | [pedal, **조향각**] → `to_control()` dict | 초기 조향 std 0.15 |
  | `agent_camlidar_steer/` (C-steer) | C와 같음 | [pedal, **조향각**] → dict | 초기 조향 std 0.15 |

- `train_rl.py`: `--reward {base,stall,safe}`, `--target-kl` (기본 꺼짐, 재개 시 체크포인트 값), 에이전트의 `to_control()`을 학습에서도 사용, `config.json`에 `reward`·`action`·`target_kl` 기록.
- `training.py` 보상 변형: `stall`(1 m/s 미만 step당 −0.1), **`safe`**(아래 §4).
- IL 준비: `collect_data.py --agent`, `train_il.py --agent` (조향각 라벨, 결과는 새 실험 폴더 + `il_config.json`).
- 설계 설명 페이지 (아티팩트, 비공개): https://claude.ai/artifact/5Kxn8v6R6tcUqMeeoG5vSJ

## 4. 현재 모델·알고리즘 구조

- 행동: 조향각 에이전트는 Gaussian(tanh 평균, 학습되는 log_std) → `to_control()`: pedal ≥ 0 → throttle, < 0 → brake, 조향각 → steer. 평가 시 평균.
- PPO: lr 3e-4, γ 0.99, λ 0.95, clip 0.2, K_epoch 10, horizon 2048, minibatch 256, reward_scale 0.1, ent_coef 0, max_grad_norm 0.5, target_kl 선택(0.02 → approx_kl > 0.03이면 epoch 중단).
- 보상 `base`: 진척 +1/m − 차선 이탈 5/회 − 0.1×|조향 변화|; 종료 goal +100, collision / too_slow(40 s에 5 m 미만) / route_deviation(30 m) −100, time_over 0.
- 보상 `safe` (`training.py`): base + 진척 8 m/s 상한, **경로 앞 15 m 안에 장애물이 없을 때만** 정지 벌점 −0.1/step, 경로상 장애물까지 TTC < 3 s면 −2×(1 − TTC/3)/step, too_slow 60 s. 장애물 = 경로 30 m 안, 자차와 좌우 2 m 이내의 vehicle/walker/static.prop (시뮬레이터 정보, 보상 전용).
- 학습 segment `mix`: S1 0.3, S2 0.3, S3 0.2, full 0.2.

## 5. 주요 수정 파일과 이유

| 파일 | 변경 | 이유 |
|---|---|---|
| `agent/agent.py`, `agent_camlidar/agent.py` | pedal 초기 0.3 → 0.5 | 0.3은 CARLA 스로틀 문턱 아래 (상수 0.3 → 0.9 m/s, 0.5 → 15 m/s) |
| `agent_steer/`, `agent_camlidar_steer/` (신규) | 조향각 직접 출력 + `to_control()` | 조향 변화율 노이즈가 누적돼 ±1 포화 → R3에서 return −85 → +127 |
| `train_rl.py` | `--reward`, `--target-kl`, `to_control` 연동 | 보상 비교, C-steer 붕괴(approx_kl 0.04–0.16) 억제 |
| `gym_carla/envs/training.py` | `stall`, `safe` 변형 (기본 `base` 그대로) | 정지 정책 방지, 평가 점수(완주·무충돌)에 맞춘 보상 |
| `train_il.py` | `--agent`, 조향각 라벨, 실험 폴더 출력 | IL → PPO, agent의 model.pth 덮어쓰기 방지 |
| `collect_data.py` | `--agent` | 카메라를 쓰는 에이전트의 센서까지 녹화 |
| `tools/dashboard.html` | 눈금·코스 기준선(240/965/1,185 m) | 진행 확인 |
| `CLAUDE.md` §6 | 옵션으로 고르는 변형(`--reward` 등)은 main에서 허용 | 학습 중 브랜치 전환 없이 비교 |

RELEASE·STRICT 파일 변경 없음 (`check_skeleton.py` OK / 경고 4: 각 agent 폴더 `training/` 비어 있음, 제출 전 처리).

## 6. 학습 설정과 실행 명령 (`Final Project/student/`에서, conda 로컬 `carla` / 연구실 `ye`, CARLA 서버 먼저 실행)

```bash
C:\CARLA_0.9.16\CarlaUE4.exe -RenderOffScreen      # 로컬 서버. 연구실: "C:\Users\ave\Desktop\CarlaUE4.exe" -RenderOffScreen
# 데이터 수집 (키보드, pygame 창; 1 연습 / 2 녹화 / R 재시작 / ESC 종료)
python collect_data.py --agent agent_camlidar_steer                 # 전체 코스
python collect_data.py --agent agent_camlidar_steer --segment S1    # S1 | S2 | S3
# IL → PPO
python train_il.py --agent agent_camlidar_steer --data data --name il-csteer
python evaluate.py --agent agent_camlidar_steer                     # (promote_model.py로 IL 모델을 올린 뒤)
python train_rl.py --agent agent_camlidar_steer --pretrained experiments/<IL ID>/model.pth --name ft-csteer-safe --reward safe --target-kl 0.02 --segment mix --render 0
# 재개 / 평가 / 점검
python train_rl.py --agent <폴더> --resume experiments/<ID> [--max-hours H]
python promote_model.py experiments/<ID> [best|last|update_<n>]      # agent 폴더 자동 판별, 기존 model.pth 백업
python evaluate.py --agent <폴더>                                     # 공식 평가 3회
python "../tools/check_skeleton.py"
```

속도 (로컬 2080 Ti, mix): A 계열 약 36–40 s/update, C 계열 43–49 s/update → C 200 update ≈ 2.7 h, 500 update ≈ 6.3 h. 평가 3회 ≈ 1–2 분(조기 종료 시).

## 7. 학습 결과와 체크포인트 위치

| 실험 | 결과 | 체크포인트 (모두 로컬, git 제외) |
|---|---|---|
| R3 `20261211-0449_local_r3-steer` | **DS 9.26** (update 20) | `experiments/<ID>/checkpoints/` 6.5 MB, **`agent_steer/model.pth` = update 20** |
| C-steer `20261211-0911_local_ppo-camlidar-steer` | DS 0 (update 13/20/30), 붕괴 | 140 MB, `agent_camlidar_steer/model.pth` = update 30 (평가용, 제출 후보 아님) |
| C `20261210-1555`, R1, R2 | 실패 / 미평가 | 각 폴더 `checkpoints/` |
| 연구실 A | 위치 미확인 | - |

평가 로그: `experiments/<ID>/eval/*.log` (git 포함). PC 간 이동할 체크포인트 없음.

## 8. 환경 상태 (PC별)

| 항목 | 로컬 PC | 연구실 PC |
|---|---|---|
| `.machine.json` | 작성 완료 (`machine_id` local) | 12-10 작성 (`lab`), 공용 계정이라 클론과 함께 삭제했을 수 있음 |
| conda 환경 | `carla`: Python 3.12.16, carla 0.9.16, torch 2.14.1+cu126, requirements | `ye` (`C:/Users/ave/anaconda3/envs/ye/python.exe`): Python 3.12.16, torch 2.14.1+cu126, requirements 설치 (12-10) |
| 저장소 | `C:\Users\YE\Desktop\AIAD_final` | `C:\Users\ave\Desktop\RL_final_rpoject\yeoeun_20264232\AIAD_final` (사용 후 삭제 → 다시 clone, `docs/multi_pc_workflow.md` §6) |
| CARLA 0.9.16 | `C:\CARLA_0.9.16` | `C:\Users\ave\Desktop\CarlaUE4.exe` (전체 경로로 실행) |
| GPU | RTX 2080 Ti 11 GB | RTX 4070 |

## 9. 발견된 문제와 해결 여부

| 문제 | 상태 |
|---|---|
| C(12-10)가 출발 지점 정지 정책으로 수렴 | 원인 확인: pedal 0.3 < 스로틀 문턱, 조향 변화율 노이즈 누적 → ±1 포화. 해결: pedal 0.5, 조향각 출력 (R3로 확인) |
| **C-steer가 초반 avg10 +290 후 붕괴 → 정지 정책** (500 update) | 추정 원인: update 폭 과다(approx_kl 0.04–0.16, clip_frac 0.3–0.5) + 정지가 보상상 유리(too_slow −100은 할인 후 약 −2, 충돌은 즉시 −100). 대응 중: target_kl 0.02 + stall (§1) |
| **학습 return과 공식 점수 불일치**: C-steer best(update 13, return +290)가 DS 0, R3(+202)는 DS 9.26 | 추정: best는 무작위 segment 10개 평균(S2·S3 시작이 점수를 끌어올림), 평가는 결정적 정책으로 처음부터. 대응: 체크포인트는 `evaluate.py`로 고른다. 후보: 학습 중 주기적 결정적 full 코스 평가 |
| `stall` 보상이 S1 횡단보도 대기(정답 행동)에도 벌점 | 해결: `safe` 변형 (앞이 비었을 때만 정지 벌점). 현재 학습은 `stall` 사용 중 |
| `safe` 첫 설계에서 보행자에게 돌진해도 step 보상 +0.44 | 해결: W_TTC 0.5 → 2.0, TTC_MIN 2 → 3 s (오프라인 테스트로 −0.83 확인) |
| 평가 시 차선 이탈 20회 (R3, IP 절반) | 미해결: IL 데이터·`safe` 보상으로 개선 기대 |
| lidar_2d가 S1 출발점에서 중앙값 7.3 m (도로변 물체 감지로 추정) | 미확인 |

## 10. 검증 완료 / 미검증

**검증 완료**
- CARLA 실행: R1–R3(50 update), C-steer(500 update) 학습; C-steer·A-steer 1 update 스모크; `--target-kl`·`--reward stall` 실제 학습에서 config·출력 확인 (approx_kl 0.011–0.018 유지).
- `evaluate.py` 3회: R3 update 20 (DS 9.26), C-steer update 13/20/30 (DS 0).
- 오프라인(서버 없이): `safe` 보상 13개 상황(가짜 env), `train_il.py` 합성 데이터로 A·A-steer·C-steer 학습 → 공식 `Agent` 로드·`act()`·`--pretrained` 형식, 기본 출력 폴더 생성.
- `check_skeleton.py` OK (MANIFEST 69/69).

**미검증**
- `safe` 보상의 CARLA 실주행 (장애물 판정이 S1 보행자·S2 차량·S3 콘에서 실제로 맞는지, `get_actors()` 매 step 비용).
- `collect_data.py --agent agent_camlidar_steer` 실제 녹화, `train_il.py` 실데이터, IL → `--pretrained` PPO.
- 현재 학습의 최종 결과, `--max-hours` 종료, Ctrl+C 후 재개.
- 연구실 PC의 A 결과.

## 11. 다음 작업 (우선순위)

1. **[로컬, 19:00경] `csteer-kl-stall` 종료 확인 → 분석** (`/experiment-analysis`): 붕괴 여부(update 50–200의 return, too_slow 비율, approx_kl). 체크포인트 몇 개(best, update 50/100/150/200)를 `evaluate.py` 3회로 평가. [평가 실행 시 승인 필요]
2. **[로컬, 서버가 빈 뒤] `safe` 보상 CARLA 확인**: 짧은 스모크(1–2 update)로 장애물 판정·속도 확인. [승인 필요]
3. **[사용자] 키보드 주행 데이터 수집**: `python collect_data.py --agent agent_camlidar_steer` 전체 코스 3–5회 + `--segment S1`·`S3` 몇 회씩 (약 1 시간, 1회 약 190 MB, `data/`는 git 제외).
   요령: S1 횡단보도 앞 완전 정지 후 출발, S2 차선 유지하며 앞차 따라가기, S3 장애물 전 미리 차선 변경, 차선 이탈 금지.
4. **IL 학습 → 평가 → PPO 미세조정** (`--pretrained`, `--reward safe`, `--target-kl 0.02`). [승인 필요]
   미세조정 대책 후보(Novelty 재료): critic 워밍업(처음 N update는 critic만), 작은 초기 std, PPO + BC 보조 손실. 아직 미구현.
5. (선택) 연구실 PC에서 A-steer 장기 학습 → C-steer와 카메라 유무 비교. 연구실 명령은 §6 + `docs/multi_pc_workflow.md` §6.
6. (후보) 벡터 frame stacking, 학습 중 주기적 결정적 평가.
7. 제출 전: 각 agent 폴더 `training/`에 학습 코드 사본, `make_submission.py`.

## 12. 결정이 필요한 사항 / 사용자 확인 대기

- 연구실 A 결과 zip의 위치 (복사해 간 곳).
- 연구실 → 로컬 zip 이동 매체 (USB / InPrivate 클라우드).
- IL 데이터를 어느 PC에서 수집할지 (로컬은 학습 종료 후 가능).

---

## 최근 작업 로그 (최근 5개만 유지, 오래된 것부터 삭제)

- 2026-12-10 · local · A(`agent/`, lidar) / C(`agent_camlidar/`, 카메라+lidar CNN) 구현, `--agent` 옵션. 단위·스모크·평가 경로 검증.
- 2026-12-10 · local · 브랜치 규칙 확정, `code/` 사본·`train.log` 추가, 진행 대시보드 작성. C 본 학습 시작 (15:55).
- 2026-12-11 · local · C 실패 원인 진단(스로틀 문턱·조향 변화율 누적), pedal 0.5, `--reward stall`, `agent_steer/`·`agent_camlidar_steer/`. R1–R3 비교: 조향각 직접 출력만 효과 (avg10 −85 → +127).
- 2026-12-11 · local · R3 평가 DS 9.26. C-steer 500 update: 초반 +290 후 붕괴, 평가 DS 0. `--target-kl` 추가, `csteer-kl-stall` 시작 (16:26).
- 2026-12-11 · local · IL → PPO 방향 결정. `safe` 보상, `train_il.py`·`collect_data.py --agent` 구현 (오프라인 테스트만). 설계 도식 아티팩트 작성.
