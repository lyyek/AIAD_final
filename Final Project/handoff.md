# handoff.md — 현재 상태

> 이 파일은 **현재 상태의 스냅샷**이다. 이력을 덧붙이지 말고 각 섹션을 최신 내용으로 고쳐 쓴다.
> 과거 경과는 맨 아래 "최근 작업 로그"(최근 5개까지)와 git log, `EXPERIMENTS.md`에 남긴다.

**마지막 작업:** 2026-12-18 · 로컬 PC (`local`) · Claude Code (VS Code). 제출 zip 과 보고서 PDF 를 만들었다 (KLMS 업로드는 사용자가 한다). 같은 날 연구실 PC 에서 사용자가 후보 두 개를 평가
**마감까지:** 2일 (2026-12-20 23:59)

---

## 1. 진행 중인 학습

| PC | 실험 ID | 시작 | 예상 종료 | 상태 확인 방법 |
|---|---|---|---|---|
| — | 없음 | | | |

- 실행 중인 학습·평가 없음. `agent_csteer_s/model.pth` = 제출 모델 `bc10` u80 (sha256 29b3dddc…). **로컬에 CARLA 서버가 떠 있지 않다**: 12-10 부터 돌던 서버 (PID 20116) 와 대시보드는 12-18 17:04 에 확인했을 때 이미 없었고, 제출 점검용으로 띄운 서버 (`CarlaUE4.exe -RenderOffScreen`) 는 점검 뒤 내렸다. 평가·점검을 다시 하려면 §6 의 명령으로 서버부터 띄운다. 작업 폴더는 `main` 에 있다.
- 로컬 PC는 사용자가 집에서 원격으로 쓰므로 **끄기·재시작·로그아웃·VS Code 종료 금지**.

**진행 상황 보기 (대시보드):** 프로젝트 conda 환경(로컬 `carla` / 연구실 `ye`)에서 `python "Final Project/tools/dashboard.py"` (저장소 루트 기준, 기본 포트 8765) → http://127.0.0.1:8765.

## 2. 프로젝트 목표와 현재 단계

- 목표: RL이 포함된 end-to-end 정책으로 Town05 경로 1,185 m 완주 + S1/S2/S3 무충돌 → Driving Score 최대화. 보고서에 베이스라인 대비 Novelty 제시.
- 채점: DS = RC × IP, RC = 통과 구간 수 / 3 (구간 끝 240 / 965 / 1,185 m), IP = 1 / (1 + 1.0·보행자 + 0.7·차량 + 0.6·정적 + 0.05·차선 이탈). 속도는 점수에 없음 (600 s 제한만).
- **현재 단계: 5 (제출). 제출물 두 개가 준비됐고 KLMS 업로드만 남았다.** 방향: **규칙 기반 expert 데이터 → IL(BC + DAgger) → PPO 미세조정**.
- 지금까지의 공식 점수:
  - **IL만 (RL 미포함, 제출 불가): DS 100.00** — `il-expert`, `il-dagger1` 둘 다 3회 모두 완주·무위반.
  - **RL 포함 최고: DS 100.00** — `csteer-s-il-ppo-safe3` (보상 `safe3`) update 20/40/60/80/100 모두 3회 완주·무위반, **update 20 과 update 100 은 30회 반복도 각각 30/30 회 100.00**. `csteer-s-il-ppo-safe4` (보상 `safe4`) 5개와 `csteer-s-il-ppo` (보상 `safe2`) 5개, `csteer-s-il-ppo-safe3-bc10` (BC 계수 10) 5개도 3회 평가는 모두 100.00 이다. 이 중 **`bc10` u80 은 30회 반복도 30/30 회 100.00** 이라 대안 후보다 (§12). 나머지는 후보로 쓰지 않는다 (§9). BC 보조 손실을 뺀 `…-bc0` 은 u40 83.66 / u80 77.42 / u100 78.99 로 떨어진다. 처음부터 PPO 한 것 중 최고는 `csteer-kl-stall` u200 DS 17.22.
  - **빠른 expert (12-14, 브랜치 `exp/fast-expert`)**: expert 순항을 9 m/s 로 올려 파이프라인 전체를 다시 한 `csteer-s-il-ppo-v9-bc10` 은 5개 체크포인트 모두 3회 평가 100.00 이고 **주행 시간이 164–168 s** (기존 193–197 s) 로 줄었다. 그러나 노이즈 주행에서 S1 실패가 u20 17/40 · u100 11/40 (기존 `bc10` 은 0/30 · 1/60) 이라 **후보로 쓰지 않는다** (§9). 시간은 점수에 없다.
  - **연구실 PC 재확인 (12-18, RTX 4070)**: 후보 두 개 모두 로컬과 같은 결과. `safe3` u20 은 공식 평가 3회 + 10회, `bc10` u80 은 3회 + 10회 모두 100.00 · 완주 · 위반 0 (193–195 s). GPU 가 달라도 점수가 유지된다 (§10).
- **현재 제출 후보: `csteer-s-il-ppo-safe3-bc10` update 80** (`agent_csteer_s/model.pth`, sha256 29b3dddc…; 12-18 사용자 결정, `promote_model.py` 로 교체). 보상 `safe3`, BC 계수 10, critic 워밍업 10 update 뒤 **PPO 로 actor 를 70 update (143,360 step) 학습**한 모델. 공식 평가: 로컬 33회 (3 + 30) + 연구실 PC 13회 (3 + 10) 모두 DS 100.00 · 완주 · 위반 0 (194–196 s). 행동 노이즈(std 0.3 / 0.06) 주행 100회 (S1 90 + 전체 코스 10) 에서 간격 5 m 미만 통과 0회 · 충돌 0 (1회는 5.4 m 에서 조금 일찍 출발).
  - **대안 (이전 후보): `csteer-s-il-ppo-safe3` update 20** (sha256 562b3ed8…, 로컬 `models/agent_csteer_s_backup_20261218-165415.pth` 또는 `python promote_model.py experiments/20261212-1021_local_csteer-s-il-ppo-safe3 update_20 --agent agent_csteer_s`). 공식 평가 로컬 36회 + 연구실 13회 모두 100.00, 노이즈 100회 중 실패 0 (최소 간격 6.2 m). PPO 로 actor 를 10 update 만 학습해 RL 비중이 작다.
- **제출물 (12-18 작성, `student/submission/`, git 제외)**: ① `20264232_yeoeunkim.zip` — `python make_submission.py agent_csteer_s --name 20264232_yeoeunkim` (로컬, 17:05–17:08): 점검 문제 0, 공식 평가 3회 모두 100.00 (194 / 195 / 194 s), `act()` 최대 0.003 s, 경고 0, **`RESULT: READY TO SUBMIT`**. zip 안: `agent/agent.py`, `model.pth`, `training/` (코드 6 + 설정 3 + README), `requirements.txt` (numpy 1.26.4, torch 2.14.1), `check_result.json`. ② `20264232_yeoeunkim_report.pdf` — 영문 보고서 8쪽 (방법 + Novelty + 결과 + 한계), 원본은 `docs/report/`. **`agent_csteer_s/` 안의 파일을 하나라도 바꾸면 `make_submission.py` 를 다시 돌려야 한다** (zip 과 `check_result.json` 의 해시가 폴더와 같아야 함; 12-18 17:19 에 일치 확인).
- 과제 규정상 최종 정책에 RL이 포함돼야 하므로, 제출 후보는 PPO 미세조정을 거친 체크포인트 중에서 고른다. 기준은 공식 평가 DS와 **S1 정지 여유**(보행자와의 최소 간격) 둘 다.

## 3. 완료된 작업

- 작업 환경: `student_original/`(읽기 전용, MANIFEST 69/69), 규칙·문서, 점검 도구(`tools/`), 권한 가드·스킬(`.claude/`). 로컬 conda `carla`, CARLA `C:\CARLA_0.9.16`.
- 학습 파이프라인: PPO, 실험 폴더(`config.json`·`code/`·`train.log`·CSV·체크포인트), `--resume`·`--max-hours`, `promote_model.py`, `--agent`, 대시보드.
- 에이전트 폴더:

  | 폴더 | 입력 | 행동 | 비고 |
  |---|---|---|---|
  | `agent/` (A) | lidar_2d + 상태 9 (obs 99), MLP | [pedal, 조향 변화율] | 스켈레톤 행동 형식 |
  | `agent_camlidar/` (C) | 카메라 60×80 + lidar + 상태 (obs 14,499), CNN | [pedal, 조향 변화율] | |
  | `agent_steer/` (A-steer) | A와 같음 | [pedal, **조향각**] → `to_control()` dict | DS 9.26 |
  | `agent_camlidar_steer/` (C-steer) | C와 같음 | [pedal, 조향각] → dict | `model.pth` = `csteer-kl-stall` u200 (DS 17.22) |
  | **`agent_csteer_s/` (C-steer-s)** | C-steer + **경로 진행 거리 `route_s` 위치 인코딩 13개** (obs 14,512), 헤드 256×2 | [pedal, 조향각] → dict | 초기 std 0.15 / 0.04. `model.pth` = `csteer-s-il-ppo-safe3-bc10` **update 80** (IL + PPO, DS 100) |

- **`collect_expert.py` (신규)**: 규칙 기반 expert로 데이터 자동 수집 (키보드 불필요). 과제 규정의 "규칙 기반 제어기는 데이터 수집용으로만 허용"에 해당하며, 에이전트 폴더는 이 파일을 쓰지 않는다. 기능: expert 주행 기록, 노이즈 주입(DART: 실행 행동만 흔들고 라벨은 expert), DAgger(`--policy`, `--beta`, `--learner-std`), `--check-eval`(expert의 공식 평가 점수). 브랜치 `exp/fast-expert` 에는 `--cruise` (순항 속도, 기본 7.0) 가 더 있다.
- `train_il.py`: 여러 데이터 폴더(`a,b,c`), 관측 자동 재구성, `--epochs`·`--lr`·`--steer-weight`, epoch별 경과 시간.
- `train_rl.py`: `--reward {base,stall,safe,safe2,safe3,safe4}`, `--target-kl`, **미세조정 옵션** `--lr`, `--critic-lr`, `--critic-warmup`, `--critic-detach`, `--freeze-obs-norm`, `--bc-data`·`--bc-coef`·`--bc-steer-weight`, `--mix`. 모두 기본값은 꺼짐(기존 실행과 동작 동일), 값은 `config.json`에 기록되고 `--resume` 때 이어받는다. 브랜치 `exp/fast-expert` 에는 `--speed-cap` (`safe2`–`safe4` 의 진행 보상 상한, 기본 7.0) 이 더 있다.
- **`tools/margin_probe.py` (신규, 측정 전용)**: 체크포인트를 결정적 정책으로 주행시키고 시뮬레이터에서 안전 여유(S1 정지 위치, 보행자와의 최소 간격, 보행자가 있는 동안의 서행 거리, expert 주행선과의 거리)를 읽는다. `--env eval` 이면 공식 코스, `--std` 로 행동 노이즈, `--mix full:1` 로 전체 코스. 에이전트 폴더와 무관.
- 설계 설명 페이지 (아티팩트, 비공개): https://claude.ai/artifact/5Kxn8v6R6tcUqMeeoG5vSJ (IL → PPO 전환 전 내용)
- **실험 해설 페이지** (12-13, 배경지식 없는 독자용): `docs/experiments_explained.html` — 실험 1–15 의 목적 · 설계 · 결과 · 해석, 코스 그림, 용어 풀이, 후보 비교. 같은 내용의 아티팩트 (비공개): https://claude.ai/artifact/N7r9s1LN895Jqym44Hpw8d . 새 실험을 하면 이 파일도 고친다 (12-14 에 빠른 expert 실험을 "5단계 · 실험 15" 로 추가, 아티팩트도 같은 내용으로 갱신).
- **제출 폴더의 학습 코드 사본** (12-18): `student/agent_csteer_s/training/` — `train_rl.py`, `train_il.py`, `collect_expert.py`, `promote_model.py`, `training.py`, `margin_probe.py`, `configs/` (IL 두 번과 제출 PPO 실행의 설정), `README.md` (영문: 파이프라인, 명령, RL 이 어디 있는지). 원본을 고치면 사본은 따로 갱신해야 한다.
- **보고서** (12-18): `docs/report/build_report.py` 가 `student/experiments/` 의 CSV 로 그림 (SVG) 을 그려 `report.html` 을 쓰고, 헤드리스 Chrome 으로 `20264232_yeoeunkim_report.pdf` 를 출력한다 (`python build_report.py`; conda `carla` 에 reportlab · matplotlib 이 없어 이 방법을 썼다). 평가 로그에서 온 수치 (공식 평가 횟수, 여유 · 노이즈 측정) 는 `EXPERIMENTS.md` 에서 옮겨 적은 것이다. 제출용 사본은 `student/submission/` 에 복사.

## 4. 현재 모델·알고리즘 구조

- **expert (데이터 수집 전용, `collect_expert.py`)**: 계획 차선 중심선을 pure pursuit으로 추종 + 간격 규칙으로 속도 결정. 시뮬레이터 정보(보행자·차량 위치, 지도)를 읽는다.
  - 차선 계획: 출발 2차로 → 20 m에서 1차로 → 좌회전·고속도로·S2·S3 앞 두 폐쇄 구간까지 1차로 유지 → 1,100 m에서 2차로 (1차로 폐쇄 1,140 m 회피) → 종점.
  - 속도: 순항 7 m/s, 곡선 4.5 m/s까지 감속, `v = 0.5 × (간격 − 6 m)`. 횡단보도에서는 도로 위 보행자까지 6 m 앞에 완전 정지 → 도로가 비면 출발.
  - S2는 1차로 차량(20 km/h)이 950 m에서 제거될 때까지 따라잡지 않으므로 차선 변경 없이 통과.
  - 모든 출력이 현재 상태만의 함수(타이머·기억 없음) → 어떤 상태에도 라벨을 붙일 수 있고(DAgger), 기억 없는 신경망이 모방 가능.
- **C-steer-s 정책**: CNN(카메라) + 벡터(상태 9 + 진행 거리 13 + LiDAR 90) → actor / critic 헤드 (256×2, tanh). Gaussian(tanh 평균, 학습되는 log_std), 평가 시 평균. `route_s` 를 넣은 이유: 기준 경로가 341 m·765 m에서 차선을 바꾸므로 경로 오프셋만으로는 어느 차선이 맞는지 알 수 없다.
- **IL**: 평균 행동과 expert 행동의 MSE (조향 오차 가중 10), Adam lr 1e-3 cosine.
- **PPO 미세조정**: lr 3e-5 (critic 헤드 3e-4), target_kl 0.01, 처음 10 update는 critic만 학습(워밍업), critic 손실은 공유 CNN을 바꾸지 않음, 관측 정규화 고정, PPO 손실 + 2.0 × BC 손실(expert·DAgger 데이터; 계수 0 / 2 / 10 비교는 §7). 그 외 γ 0.99, λ 0.95, clip 0.2, K_epoch 10, horizon 2048, minibatch 256, reward_scale 0.1.
- 보상 (`training.py`): `base`(진척 +1/m − 차선 이탈 5/회 − 0.1×|조향 변화|, 종료 goal +100 / collision·too_slow·route_deviation −100), `stall`, `safe`, **`safe2`** = `safe` + ① 진척 보상 상한 7 m/s(expert 순항 속도; 더 빨리 달리면 return이 줄어듦) ② 도로 위에 보행자가 있는 동안은 자기 경로 밖이어도 대기 무벌점. expert의 행동이 보상의 최적점이 되도록 맞춘 것.
  - **`safe3`** = `safe2` + 보행자 앞 속도 제한: 도로 위 보행자까지의 간격(앞범퍼 기준, 차선 무관)으로 허용 속도 `0.5 × (간격 − 7 m)` 를 정하고, 넘는 만큼 step당 0.3/(m/s) 벌점. `safe2` 는 다른 차선의 보행자 옆을 지나가도 진행 보상을 그대로 줘서, PPO 가 "기다리기"를 "비켜서 지나가기"로 바꿨다 (§9).
  - **`safe4`** = `safe3` + 대기 보상: 도로 위 보행자(앞범퍼에서 15 m 이내) 앞에 완전히 서 있는 동안 step당 +0.7 (7 m/s 순항의 진행 보상과 같음). γ 0.99 에서는 보상 0 으로 12 s 를 기다리면 그 뒤의 가치가 30 % 로 깎인다는 점을 보완하려던 것. **결과: 효과 미확인** (§9) → 후보는 `safe3` 실행에서 골랐다.
- 학습 segment: 미세조정은 `full 0.7 / S1 0.3`. (S2·S3 구간 시작점은 expert 주행선과 다른 차선이라 제외.)

## 5. 주요 수정 파일과 이유

| 파일 | 변경 | 이유 |
|---|---|---|
| `agent/agent.py`, `agent_camlidar/agent.py` | pedal 초기 0.3 → 0.5 | 0.3은 CARLA 스로틀 문턱 아래 |
| `agent_steer/`, `agent_camlidar_steer/` (신규) | 조향각 직접 출력 + `to_control()` | 조향 변화율 노이즈 누적 → ±1 포화 |
| **`agent_csteer_s/` (신규)** | 진행 거리 입력, 헤드 2층, 작은 초기 std | IL → PPO용 변형 (§4) |
| **`collect_expert.py` (신규)** | 규칙 기반 expert 수집·DAgger | 원격 작업으로 키보드 수집 불가, S1(정지 → 대기 → 출발)을 PPO 탐색으로 못 찾음 |
| `train_il.py` | 여러 폴더, 관측 재구성, 조향 가중치, 대용량 처리 | expert 데이터 학습 |
| `train_rl.py` | `--reward`, `--target-kl`, 미세조정 옵션, `--mix` | IL 모델을 망가뜨리지 않는 PPO |
| `gym_carla/envs/training.py` | `stall`, `safe`, `safe2`, `safe3`, `safe4` 변형 (기본 `base` 그대로) | 평가 점수에 맞춘 보상 |
| `collect_data.py` | `--agent` | 카메라 에이전트 센서 녹화 |
| **`tools/margin_probe.py` (신규)** | 체크포인트의 안전 여유 측정 | 공식 평가 3회로는 S1 정지 붕괴가 안 보임 (§9) |
| `CLAUDE.md` §6 | 옵션으로 고르는 변형은 main에서 허용 | 학습 중 브랜치 전환 없이 비교 |
| `collect_expert.py`, `train_rl.py`, `training.py` (**브랜치 `exp/fast-expert` 만**, `d9e030f`) | `--cruise`, `--speed-cap` 옵션 (기본값 그대로), 주석 | 빠른 expert 실험. 효과가 없어 main 에 merge 하지 않음 |

RELEASE·STRICT 파일 변경 없음 (`check_skeleton.py` OK / 경고 4: 제출하지 않는 변형 폴더 `agent/` · `agent_camlidar/` · `agent_camlidar_steer/` · `agent_steer/` 의 `training/` 이 비어 있음. 제출 폴더 `agent_csteer_s/` 는 채웠다).
**커밋·push**: `main` 은 12-18 제출 준비 커밋까지 커밋·push 됨 (12-12 `88c6d8a`, 12-13 `3f34b6e` · `798d277` · `4d2c558` · `43017f3`, 12-18 제출 준비 커밋 = `43017f3` 바로 다음 커밋, 모두 사용자 요청). **브랜치 `exp/fast-expert`** 는 12-18 에 push 됨 (사용자 요청): 옵션 추가 `d9e030f`, 사용자가 직접 한 기록 커밋 `10bdf21`, 실험 폴더 세 개 `9471008`. merge 하지 않음. **12-18 제출 준비 커밋에 들어간 것**: `EXPERIMENTS.md` · `handoff.md` · `docs/experiments_explained.html` (브랜치의 기록 커밋 `10bdf21` 내용 + 연구실 PC 재확인 결과 + 제출 점검 결과; 규칙: 기록은 `main` 에서 갱신), `student/agent_csteer_s/training/` · `requirements.txt` · `check_result.json`, `docs/report/` (보고서 PDF 에는 학번과 이름이 들어 있다). **커밋하지 않은 것**: 저장소 루트의 `eval_lab_*.txt` 4개 (§12), `~$Final_Project_Instructions.pptx` (PowerPoint 가 만든 임시 파일).

## 6. 학습 설정과 실행 명령 (`Final Project/student/`에서, conda 로컬 `carla` / 연구실 `ye`, CARLA 서버 먼저 실행)

```bash
C:\CARLA_0.9.16\CarlaUE4.exe -RenderOffScreen      # 로컬 서버. 연구실: "C:\Users\ave\Desktop\CarlaUE4.exe" -RenderOffScreen
# 1) expert 점검과 데이터 수집 (자동, 창 없음)
python collect_expert.py --agent agent_csteer_s --check-eval 1 --verbose 1          # expert의 공식 평가 점수 (100이어야 함)
python collect_expert.py --agent agent_csteer_s --episodes 30 --mix "full:0.4,S1:0.25,S2:0.15,S3:0.2" --noise 0.7 --out data/expert
# 2) IL → 평가
python train_il.py --agent agent_csteer_s --data data/expert --steer-weight 10 --name il-expert
python promote_model.py experiments/<IL ID>/model.pth --agent agent_csteer_s
python evaluate.py --agent agent_csteer_s
# 3) DAgger (IL 정책이 PPO 탐색 노이즈를 얹고 주행, expert가 라벨) → 재학습
python collect_expert.py --agent agent_csteer_s --policy experiments/<IL ID>/model.pth --beta 0.2 --learner-std 0.25,0.06 --episodes 18 --out data/dagger1
python train_il.py --agent agent_csteer_s --data data/expert,data/dagger_probe,data/dagger1 --steer-weight 10 --epochs 35 --name il-dagger1
# 4) PPO 미세조정
python train_rl.py --agent agent_csteer_s --pretrained experiments/<IL ID>/model.pth --name csteer-s-il-ppo --reward safe2 \
    --segment mix --mix "full:0.7,S1:0.3" --lr 3e-5 --critic-lr 3e-4 --target-kl 0.01 --critic-warmup 10 --critic-detach 1 \
    --freeze-obs-norm 1 --bc-data data/expert,data/dagger_probe,data/dagger1 --bc-coef 2.0 --total-updates 100 --render 0
# 재개 / 평가 / 점검
python train_rl.py --agent <폴더> --resume experiments/<ID> [--max-hours H]
python promote_model.py experiments/<ID> [best|last|update_<n>]      # agent 폴더 자동 판별, 기존 model.pth 백업
python evaluate.py --agent <폴더>                                     # 공식 평가 3회
python ../tools/margin_probe.py --ckpts u20=experiments/<ID>/checkpoints/update_20.pth,u40=...   # S1 구간 8회씩: 보행자와의 최소 간격, 정지 후 서행 거리
python ../tools/margin_probe.py --std 0.3,0.06 --episodes 30 --ckpts ...                         # 행동 노이즈를 얹은 S1 30회 (전체 코스는 --mix "full:1")
python "../tools/check_skeleton.py"
```

빠른 expert (브랜치 `exp/fast-expert` 에서만): 1) · 3) 의 `collect_expert.py` 에 `--cruise 9.0`, 4) 에 `--speed-cap 9.0` 을 붙이고 데이터 폴더를 `*_v9` 로 둔다.

속도 (로컬 2080 Ti): 수집 약 50 step/s (30 에피소드 ≈ 10분), 공식 평가 3회 ≈ 2.5분(완주 시), PPO 48 s/update.
**주의: 클라이언트가 없는 CARLA 서버는 계속 렌더링하며 GPU를 점유한다.** 그 상태에서 `train_il.py`를 돌리면 20배 느리다 (21분 ↔ 1분). IL 학습 중에는 서버 렌더링을 멈춘다: 서버에 접속해 `synchronous_mode=True`로 두고 tick을 보내지 않으면 되고, 끝나면 원래 설정으로 되돌린다 (이번에는 임시 스크립트로 처리, 저장소에는 없음).

## 7. 학습 결과와 체크포인트 위치

| 실험 | 결과 | 체크포인트 (모두 로컬, git 제외) |
|---|---|---|
| **PPO 미세조정 `20261212-1021_local_csteer-s-il-ppo-safe3`** (보상 `safe3`) | **DS 100.00** (u20·u40·u60·u80·u100 각 3회, **u20 · u100 은 30회씩 추가**, 모두 완주·무위반). S1 구간 8회씩: 전부 통과, 보행자와의 최소 간격 6.5–6.7 m. 노이즈 주행: **u20 은 100회 중 0회**, u100 은 S1 30회 중 4회 도로가 비기 전 통과 | `experiments/<ID>/checkpoints/` (update_10…100). 이전 후보 update_20 (대안) |
| PPO 미세조정 `20261212-1308_local_csteer-s-il-ppo-safe4` (보상 `safe4`) | DS 100.00 (u20·u40·u60·u80·u100 각 3회). S1 구간 8회씩 전부 통과. 노이즈 주행: u20 은 40회 중 1회, u100 은 40회 중 2회 도로가 비기 전 출발 → `safe3` 보다 낫다는 근거 없음 | `experiments/<ID>/checkpoints/` (update_10…100) |
| PPO 미세조정 `20261212-1805_local_csteer-s-il-ppo-safe3-bc10` (보상 `safe3`, **BC 계수 10**) | DS 100.00 (u20·u40·u60·u80·u100 각 3회). S1 구간 8회씩 전부 통과. bc_loss 가 0.001 로 유지됨 (계수 2.0 은 0.005 까지 증가). 노이즈 S1 30회씩, 도로가 비기 전 통과: u20 0 · u40 0 · u60 1 · u80 0 · u100 1회. u100 은 시드를 바꿔 30회 더 재서 0회 (u100 합 1/60). **u80 확인 (12-13)**: 공식 평가 30회 30/30 회 100.00 (194–196 s), 노이즈 S1 60회 + 전체 코스 10회를 더 재서 u80 은 노이즈 100회 중 도로가 비기 전 통과 0회 (1회는 간격 5.4 m 에서 조금 일찍 출발) | `experiments/<ID>/checkpoints/` (update_10…100). **`agent_csteer_s/model.pth` = update_80 (제출 후보, 12-18)**, sha256 29b3dddc… (`models/agent_csteer_s_backup_20261213-164715.pth` 가 그 파일) |
| PPO 미세조정 `20261212-2005_local_csteer-s-il-ppo-safe3-bc0` (보상 `safe3`, **BC 보조 손실 없음**) | **DS u20 100.00 / u40 83.66 / u60 100.00 / u80 77.42 / u100 78.99** (보행자 충돌·차선 이탈). 학습 중 S1 보행자 충돌 24회. 노이즈 S1 30회: u100 은 10회 (충돌 3 포함), u20 도 1회 | `experiments/<ID>/checkpoints/` (update_10…100) |
| PPO 미세조정 `20261214-0024_local_csteer-s-il-ppo-v9-bc10` (**expert 9 m/s**, 보상 `safe3`, BC 계수 10, 브랜치 `exp/fast-expert`) | DS 100.00 (u20·u40·u60·u80·u100 각 3회, **164–168 s**). S1 구간 8회씩: u40–u100 은 8/8, **u20 은 1회 보행자 충돌**. 노이즈 S1 30회: **u20 13회 · u100 7회 실패** (대부분 보행자 충돌), 노이즈 전체 코스 10회: u20 4회 · u100 4회 실패. 후보로 쓰지 않음 | `experiments/<ID>/checkpoints/` (update_10…100) |
| PPO 미세조정 `20261212-0246_local_csteer-s-il-ppo` (보상 `safe2`) | DS 100.00 (u20·u40·u60·u80·u100 각 3회). S1 정지 여유는 u20–u60 만 IL 수준, u80·u100 은 무너짐 (§9) | `experiments/<ID>/checkpoints/` (update_10…100) |
| IL `20261214-0021_local_il-dagger1-v9`, `20261214-0008_local_il-expert-v9` (expert 9 m/s) | 둘 다 **DS 100.00** (3회 완주·무위반, 164–166 s). RL 미포함. 노이즈 측정 안 함 | `experiments/<ID>/model.pth` |
| IL `20261212-0240_local_il-dagger1` | **DS 100.00** (3회 완주·무위반). RL 미포함, PPO 시작점 | `experiments/<ID>/model.pth` |
| IL `20261212-0202_local_il-expert` | **DS 100.00** (3회 완주·무위반). RL 미포함 | `experiments/<ID>/model.pth` |
| `20261211-1626_local_csteer-kl-stall` | DS 17.22 (u200) — 처음부터 PPO 한 것 중 최고 | `agent_camlidar_steer/model.pth` = u200 |
| `20261211-2315_local_csteer-safe-ft` | **DS 0.00** (u200, best u155) | `experiments/<ID>/checkpoints/` |
| R3 `20261211-0449_local_r3-steer` | DS 9.26 (update 20) | `agent_steer/model.pth` = update 20 |
| C-steer `0911`, C `1555`, R1, R2 | DS 0 / 미평가 | 각 폴더 `checkpoints/` |

데이터 (git 제외, `student/data/`): `expert/` 30 에피소드 965 MB, `dagger_probe/` 4, `dagger1/` 18. 빠른 expert 용: `expert_v9/` 830 MB, `dagger_probe_v9/` 206 MB, `dagger1_v9/` 466 MB. 수집·학습 로그 `data/logs/`.
평가 로그: `experiments/<ID>/eval/*.log`.

## 8. 환경 상태 (PC별)

| 항목 | 로컬 PC | 연구실 PC |
|---|---|---|
| `.machine.json` | 작성 완료 (`machine_id` local) | 12-10 작성 (`lab`), 공용 계정이라 클론과 함께 삭제했을 수 있음 |
| conda 환경 | `carla`: Python 3.12.16, carla 0.9.16, torch 2.14.1+cu126, requirements | `ye` (`C:/Users/ave/anaconda3/envs/ye/python.exe`): Python 3.12.16, torch 2.14.1+cu126 |
| 저장소 | `C:\Users\YE\Desktop\AIAD_final` | `C:\Users\ave\Desktop\RL_final_rpoject\yeoeun_20264232\AIAD_final` (사용 후 삭제 → 다시 clone) |
| CARLA 0.9.16 | `C:\CARLA_0.9.16` | `C:\Users\ave\Desktop\CarlaUE4.exe` (전체 경로로 실행) |
| GPU | RTX 2080 Ti 11 GB | RTX 4070 |

로컬 PC 전원: 절전·최대 절전 꺼짐(AC). Windows Update 자동 재시작(00–08시)만 남은 위험 → §12.

## 9. 발견된 문제와 해결 여부

| 문제 | 상태 |
|---|---|
| PPO만으로는 S1(완전 정지 → 보행자 퇴장 대기 → 출발)을 못 찾음 (`csteer-kl-stall` DS 17.22, `csteer-safe-ft` DS 0) | **해결: expert 데이터 IL** (IL만으로 DS 100) |
| `csteer-safe-ft`: `safe` 보상 미세조정에서 주행이 나빠짐 (S1·full은 출발 직후 25–45 m 이탈 또는 정지, S3는 첫 장애물 앞 정지) | 폐기. 추정 원인: 서행(creep)은 S1 정지 판정을 못 받아 보행자가 안 비킴 + 대기 무벌점 악용, 정적 장애물 TTC 벌점 |
| 대기 중인 CARLA 서버가 GPU를 점유해 IL 학습이 20배 느림 | 해결: IL 학습 중 서버 렌더링 정지 (§6) |
| IL 정책 + 탐색 노이즈 std 0.25/0.06 에서 S1 보행자 충돌 1회(full 7회 중), S3 구간 시작(3차로) 충돌 1회 | 완화: 초기 std 0.15/0.04, 해당 상태를 DAgger 데이터에 포함, PPO 학습에서 S2·S3 구간 시작 제외 |
| **PPO 미세조정(`safe2`)을 오래 하면 S1 정지가 무너짐.** S1 구간 8회 측정(결정적 정책)에서 보행자와의 최소 간격 평균: IL 6.58 / u20 6.56 / u40 6.55 / u60 6.57 / u80 2.96 / u100 4.13 m. u80 은 4/8 회 보행자가 도로에 있는데 횡단보도 통과, u100 은 2/8 회 충돌. 횡단보도 앞에서 옆으로 최대 2.2 m 비켜 감. u60 은 공식 코스 추가 1회에서 보행자 충돌 (DS 46.51) | **부분 해결: 보상 `safe3`** (보행자 앞 속도 제한). 같은 설정에서 보상만 바꾼 `1021` 실행은 노이즈 없이는 u100 까지 S1 8/8 통과, 최소 간격 6.5–6.7 m, 도로가 비기 전 출발 0회, 학습 중 충돌 0. **그러나 행동 노이즈(std 0.3 / 0.06) S1 30회에서 u100 은 4회 보행자가 남아 있는데 통과** (IL · u20 은 0회). 할인(γ 0.99) 때문이라고 보고 대기 보상을 준 **`safe4` 도 해결하지 못함**: 노이즈 주행에서 u100 은 40회 중 2회, u20 도 40회 중 1회 도로가 비기 전 출발 (충돌 0). 표본이 작아 `safe3` 와 구분되지 않는다. **BC 계수 비교** (보상 `safe3`, 노이즈 S1 30회에서 u100 이 도로가 비기 전 통과한 횟수): 계수 0 은 10회 (충돌 3 포함, 공식 DS 도 78.99), 계수 2.0 은 4회, 계수 10.0 은 1회. BC 보조 손실이 S1 정지를 지키는 핵심이고 계수가 클수록 낫지만, 계수 10 (bc_loss 가 0.001 로 유지됨) 에서도 0 이 되지는 않았다. 계수 10 실행을 더 잰 결과 (노이즈 S1, 체크포인트당 30회, u100 은 60회): u20 0 / u40 0 / u60 1 / u80 0 / u100 1 → 합 2/180. update 가 늘어도 실패가 늘지 않는다 (계수 2.0 은 u100 에서 4/30). **u80 은 `safe3` u20 과 같은 구성으로 더 쟀다** (노이즈 S1 60회 + 전체 코스 10회 추가, 합 100회): 간격 5 m 미만 통과 0회 · 충돌 0. 다만 S1 1회는 보행자가 다 나가기 직전에 출발했다 (최소 간격 5.4 m, 도로가 비는 순간 2.7 m/s; `safe3` u20 은 100회 모두 6.2 m 이상 · 0.9 m/s 이하). 공식 평가 30회도 30/30 회 100.00 → `bc10` u80 은 `safe3` u20 과 거의 같은 수준의 대안 후보 (§12). **대응: PPO 를 짧게 한 `safe3` u20 을 후보로 사용** (노이즈 100회 중 0회, IL 과 같은 수준). update 20 은 네 실행(`safe2`·`safe3`·`safe4`·`bc10`)을 합쳐 200회 중 1회, update 100 은 세 실행(`safe3`·`safe4`·`bc10`)을 합쳐 130회 중 7회. 미세조정을 길게 해도 유지되게 하는 방법은 미해결 (§11-3) |
| **expert 를 9 m/s 로 올리면 S1 정지가 약해짐** (`csteer-s-il-ppo-v9-bc10`, 12-14). 공식 평가는 15회 모두 100.00 · 164–168 s 이지만, 노이즈(std 0.3 / 0.06) 주행에서 u20 은 40회 중 17회, u100 은 40회 중 11회 실패 (대부분 횡단보도 보행자 충돌; 7 m/s `bc10` 은 0/30 · 1/60). 노이즈 없는 S1 8회에서도 u20 이 1회 충돌, PPO 학습 중에도 보행자 충돌 4회. 정지하지 못한 경우와 정지 후 일찍 출발한 경우가 섞여 있다. S2 앞차 추종 (간격 14 m 이상) 과 S3 는 문제 없었음 | **채택 안 함** (점수 이득이 없음). 원인 미확인: DAgger 재학습의 val loss 가 0.038 로 7 m/s (0.007) 보다 컸고 bc_loss 도 2배 → 모방이 덜 정확. IL 모델(`il-expert-v9` · `il-dagger1-v9`)의 노이즈 측정을 하지 않아 약점이 IL 에서 왔는지 PPO 에서 왔는지 모른다 (§11-6) |
| **공식 평가 3회로는 위 문제가 안 보임** (15회 모두 DS 100). 평가는 완전히 결정적이지 않다: 같은 모델의 주행 시간이 187–195 s 로 달라지고, 드물게 실패가 섞인다 | 대응: 체크포인트는 공식 평가 + S1 정지 여유 측정으로 고르고, 최종 후보는 공식 평가를 더 많이 반복한다 |
| 학습 return과 공식 점수 불일치 | 대응: 체크포인트는 `evaluate.py`로 고른다 |
| C(12-10) 정지 정책, C-steer(12-11) 붕괴 | 원인 확인·대응 완료 (pedal 0.5, 조향각 출력, target_kl) |
| lidar_2d가 S1 출발점에서 중앙값 7.3 m | 미확인 (점수 영향 없음) |

## 10. 검증 완료 / 미검증

**검증 완료 (CARLA 실행)**
- expert 공식 평가 1회: DS 100.00 (194 s, 위반 0). expert 수집 30 에피소드 전부 완주.
- `evaluate.py` 3회: `il-expert` 100.00, `il-dagger1` 100.00, **`csteer-s-il-ppo-safe3` u20·u40·u60·u80·u100 각 100.00**, `csteer-s-il-ppo-safe4` u20·u40·u60·u80·u100 각 100.00, `csteer-s-il-ppo-safe3-bc10` u20·u40·u60·u80·u100 각 100.00, `csteer-s-il-ppo-safe3-bc0` u20 100.00 · u40 83.66 · u60 100.00 · u80 77.42 · u100 78.99, `csteer-s-il-ppo` u20·u40·u60·u80·u100 각 100.00, `csteer-safe-ft` u200·best 0.00, `csteer-kl-stall` u200 17.22.
- **`evaluate.py --runs 30`: `csteer-s-il-ppo-safe3` u20 → 30/30 회 DS 100.00** (193–195 s), **u100 → 30/30 회 DS 100.00** (189–193 s). **`csteer-s-il-ppo-safe3-bc10` u80 → 30/30 회 DS 100.00** (194–196 s). `safe3` u20 은 12-13 에 3회 더: 3/3 회 100.00.
- S1 정지 여유 측정 (`tools/margin_probe.py`, 학습 환경 S1 구간 8회, 결정적 정책): `safe2` 실행의 IL + 체크포인트 5개 (§9), `safe3` · `safe4` · `bc10` 실행의 체크포인트 5개씩 (전부 8/8), `bc0` 실행의 5개 (u20 만 정상, u40 은 4/8 회 보행자 옆 통과, u60 · u100 은 충돌 1회씩). `safe2` 체크포인트는 공식 코스 추가 1회씩: u60 만 DS 46.51, 나머지 100.
- 행동 노이즈(std 0.3 / 0.06) 측정: S1 30회씩 (IL, `safe2` u20, `safe3` u20·u100, `safe4` u20·u100), `safe3` u20 은 seed 를 바꿔 60회 더, 전체 코스 10회씩 (IL, `safe3` u20, `safe4` u20·u100). 전부 완주 · 충돌 0. 도로가 비기 전 출발: IL 0/40, `safe3` u20 0/100, `safe4` u20 1/40, `safe4` u100 2/40, `safe3` u100 4/30, `bc10` u20 0/30 · u40 0/30 · u60 1/30 · u80 0/100 (S1 90 + 전체 코스 10; 1회는 간격 5.4 m 에서 조금 일찍 출발) · u100 1/60 (시드 7 로 30회 + 시드 11 로 30회), `bc0` u20 1/30 · u100 10/30 (충돌 3 포함). 전체 코스 50회 (`bc10` u80 10회 포함) 에서 앞차와의 최소 간격 38 m 이상, expert 주행선과의 최대 거리 1.73 m 이하.
- IL 정책 + 노이즈(std 0.2/0.05) full 4회 전부 무충돌 완주 (학습 환경).
- **연구실 PC (RTX 4070, conda `ye`, 12-18, 사용자가 실행하고 출력을 전달)**: `main` 을 새로 clone, 모델 파일 두 개를 옮겨 sha256 확인 (562b3ed8… / 29b3dddc…). `evaluate.py --runs 3`: `safe3` u20 → 100.00 ×3 (195 s), `bc10` u80 → 100.00 ×3 (194–195 s). `--runs 10`: `bc10` u80 → 10/10 회 100.00 (194–195 s, 실행 직후 `model.pth` 해시 29b3dddc… 확인), `safe3` u20 → 10/10 회 100.00 (193–195 s, 이 실행의 모델 해시는 아직 확인받지 못함). 첫 시도는 CARLA 서버가 꺼져 있어 실패했고 서버를 다시 띄워 해결.
- **빠른 expert (9 m/s, 브랜치 `exp/fast-expert`, 12-14)**: expert 공식 평가 3회 100.00 (166 s). expert 수집 30 에피소드 중 29 완주 (노이즈 full 1회 S3 앞 충돌). `evaluate.py` 3회: `il-expert-v9` 100.00, `il-dagger1-v9` 100.00, `csteer-s-il-ppo-v9-bc10` u20·u40·u60·u80·u100 각 100.00 (164–168 s). S1 구간 8회씩: u20 7/8 (보행자 충돌 1), u40–u100 8/8. 노이즈 S1 30회: u20 13 · u100 7회 실패. 노이즈 전체 코스 10회: u20 4 · u100 4회 실패 (완주 15회에서 앞차와의 최소 간격 14.1 m, expert 주행선과의 최대 거리 1.34 m).
- PPO 미세조정 명령: 스모크 3 update (워밍업 → PPO 전환, BC 손실, `--mix`, `safe2`) 후 본 실행 시작.

**검증 완료 (오프라인)**
- 주행선(지도 파일): 차선 이탈 0, 폐쇄 구간과 3.5 m 이상. 미세조정 옵션 단위 테스트(워밍업은 critic만 변경, `--critic-lr` 그룹, optimizer 상태 재로드). 보상 변형 4종 가짜 env 비교(`safe` 동작 불변 확인). `check_skeleton.py` OK (MANIFEST 69/69).
- **제출 점검 (12-18 17:05–17:08, 로컬)**: `make_submission.py agent_csteer_s --name 20264232_yeoeunkim` → 원본 release 코드 사본에서 공식 평가 3회 모두 100.00, `RESULT: READY TO SUBMIT`, 경고 0. 제출 모델 `bc10` u80 의 공식 평가는 이로써 49회 모두 100.00 (로컬 36 + 연구실 13). 보고서 PDF 는 8쪽 전부를 눈으로 확인했다 (표 · 그림 겹침 없음).

**미검증**
- 다른 시드에서 IL·PPO 재현성 (지금까지 seed 42 한 번씩).
- 채점용 PC 에서의 점수 (연구실 PC RTX 4070 에서는 두 후보 모두 100.00 확인. 채점 PC 의 GPU 는 모름). 노이즈 측정은 로컬 PC 에서만 했다.
- S2·S3 구간만 따로 뗀 안전 여유 측정은 안 함 (노이즈 전체 코스 50회와 공식 평가에서 위반 0 인 것만 확인).
- 빠른 expert: IL 모델 두 개의 노이즈 측정, u40–u80 의 노이즈 측정, S1 약점의 원인.
- `--resume`으로 미세조정 실행 재개 (옵션 이어받기는 코드상 구현, 실제 재개는 안 해 봄).

## 11. 다음 작업 (우선순위)

1. **KLMS 업로드 (사용자, 마감 12-20 23:59)**: `student/submission/20264232_yeoeunkim.zip` 과 `student/submission/20264232_yeoeunkim_report.pdf` 두 파일. 올리기 전에 보고서의 이름 표기 ("Yeoeun Kim") 와 5장 한계 서술을 사용자가 확인한다 (§12).
2. **보고서용 비교 실험 (Novelty)** — 사용자 승인 후. 각 100 update ≈ 80분 + 평가 40분: ① critic 워밍업 없이, ② `route_s` 입력 없는 C-steer에 같은 IL. (보상 `safe2` / `safe3` / `safe4` 비교, BC 계수 0 / 2 / 10 비교는 완료, `EXPERIMENTS.md` 비교 요약.)
3. (선택, 사용자 승인 후) PPO 를 길게 해도 S1 정지가 유지되게 하는 실험. BC 계수는 클수록 나았으나 (0 → 2 → 10 에서 10 → 4 → 1 회) 0 이 되지 않았다. 남은 후보: 학습 주행에 행동 노이즈 구간을 넣어 PPO 가 흔들린 상태에서도 벌점을 받게, BC 데이터에 더 큰 노이즈(std 0.3)의 DAgger 주행을 추가, γ 를 0.995 이상으로. `bc10` u40–u100 노이즈 측정은 끝냈다 (§9): 실패 2/180 으로 적지만 `safe3` u20 보다 낫다는 근거는 없어 후보를 바꾸지 않았다.
4. 강건성: 다른 시드로 IL·PPO 재학습 (seed 42 결과가 우연이 아닌지).
5. (완료, 12-18) 제출 구성: `agent_csteer_s/` 를 그대로 `make_submission.py` 에 넘겨 `agent/` 로 묶었다 (`agent/` 폴더는 건드리지 않음). `training/` 사본, `/compliance-check` 수준의 규정 검토 (에이전트에 규칙 · 제어기 · `import carla` 없음) 포함.
6. (선택, 사용자 승인 후) 빠른 expert 의 S1 약점이 어디서 생겼는지 확인: `il-expert-v9` · `il-dagger1-v9` 를 같은 노이즈 S1 30회로 잰다 (모델당 약 7분). IL 모델도 약하면 9 m/s 접근 자체(제동 여유)의 문제, IL 은 괜찮으면 PPO 단계의 문제다. 점수에는 영향이 없으므로 보고서에 원인을 쓰고 싶을 때만.
7. (완료, 12-18) `main` 의 변경 (§5: 기록 세 파일, `agent_csteer_s/training/` 등, `docs/report/`) 을 커밋·push 했다 (사용자 요청).

## 12. 결정이 필요한 사항 / 사용자 확인 대기

- **expert 사용 방식 확인**: 규칙 기반 expert가 시뮬레이터 정보(보행자·차량 위치)를 읽어 데이터를 만든다. README §10 "Rule-based controllers only for collecting training data"에 해당한다고 판단해 진행했다. 최종 정책은 `sensors`만 입력받는 신경망이고 PPO 학습을 거친다. 조교 확인이 필요하다고 보면 문의.
- **Windows Update 일시 중지** (설정 → Windows 업데이트 → 업데이트 일시 중지): 야간 자동 재시작 방지. 관리자 권한이 필요해 사용자가 직접.
- **제출 후보: 결정됨 (12-18)** — `bc10` u80. 이유: 두 후보의 점수가 로컬 · 연구실 모두 같고, `bc10` u80 이 RL 학습량이 7배이며 보고서 서술 (BC 계수를 키우면 PPO 를 오래 해도 S1 정지 유지) 과 맞는다. 사용자가 "bc10 update 80이 맞음" 이라고 확인했다.
- **보고서 확인 (사용자)**: ① 표지의 이름을 "Yeoeun Kim" 으로 적었다 (사용자가 준 표기는 파일 이름용 `yeoeunkim`). ② 5장에 "IL 모델만으로 이미 100.00 이라 PPO 단계는 점수를 올리지 않고 유지한다" 는 한계를 그대로 적었다. 고칠 곳이 있으면 `docs/report/build_report.py` 의 본문을 고치고 다시 실행한 뒤 `student/submission/` 에 복사한다.
- 저장소 루트의 `eval_lab_*.txt` 4개 (12-18 연구실 PC 평가 출력, git 미추적): `bc10` u80 3회 + 10회, `safe3` u20 3회 + 10회 모두 100.00 임을 파일로 확인했다. 보관할지 (예: 해당 실험의 `eval/` 폴더로 옮김) 지울지는 사용자가 정한다.
- **빠른 expert 실험 (12-14)**: 결과는 "더 빠르지만 덜 안전" 이라 후보를 바꾸지 않았다. 실험 폴더와 브랜치는 12-18 에 push 했다. 기록은 12-18 에 `main` 에 커밋·push 했다. 남은 결정: 원인 확인 측정 (§11-6, 약 15분) 을 할지.
- 연구실 → 로컬 zip 이동 매체 (USB / InPrivate 클라우드).

---

## 최근 작업 로그 (최근 5개만 유지, 오래된 것부터 삭제)

- 2026-12-13 · local · BC 계수 실험 커밋 `3f34b6e` push. `bc10` 추가 노이즈 측정 (S1 30회씩): u40 0 · u60 1 · u80 0 · u100 (시드 11) 0 → 5개 체크포인트 합 2/180. 제출 후보는 그대로 `safe3` u20.
- 2026-12-13 · local · 기록 커밋 `798d277` push. 후보 `safe3` u20 공식 평가 3회 재확인 (모두 100.00). `bc10` u80 확인 측정: 공식 평가 30/30 회 100.00, 노이즈 S1 60회 + 전체 코스 10회에서 간격 5 m 미만 통과 0회 (1회는 5.4 m 에서 조금 일찍 출발) → 대안 후보. `model.pth` 는 `safe3` u20 그대로.
- 2026-12-14 · local · 해설 페이지 커밋 `43017f3` push. 브랜치 `exp/fast-expert` 에서 빠른 expert (9 m/s) 실험: IL · DAgger · PPO 모두 공식 DS 100.00, 주행 164–168 s (기존 193–197 s). 그러나 노이즈 주행의 S1 실패가 u20 17/40 · u100 11/40 → 채택 안 함. `model.pth` 는 `safe3` u20 그대로. 실험 폴더와 기록은 커밋 전.
- 2026-12-18 · local + lab · 브랜치 `exp/fast-expert` push (실험 폴더 커밋 `9471008`). 연구실 PC (RTX 4070) 에서 사용자가 후보 두 개를 평가: `safe3` u20 · `bc10` u80 모두 3회 + 10회 100.00 (193–195 s). 기록은 `main` 작업 폴더에 반영 (같은 날 제출 준비 커밋에 포함). 같은 날 제출 후보를 `bc10` u80 으로 결정, `model.pth` 교체 (sha256 29b3dddc…).
- 2026-12-18 · local · 제출 준비: `agent_csteer_s/training/` 작성, `make_submission.py` → 공식 평가 3회 100.00 · `RESULT: READY TO SUBMIT` → `student/submission/20264232_yeoeunkim.zip`. 영문 보고서 8쪽 작성 (`docs/report/`, PDF 는 `student/submission/` 에도 복사). 점검용 CARLA 서버는 내렸다. 기록 · `training/` · 보고서를 `main` 에 커밋·push (사용자 요청).
