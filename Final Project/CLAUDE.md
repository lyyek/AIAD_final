# CLAUDE.md — Final Project 공통 작업 규칙

CARLA 0.9.16 기반 강화학습 end-to-end 자율주행 과제(Town05 고정 경로, S1 보행자 / S2 저속 차량 / S3 정적 장애물).
**마감: 2026-12-20 23:59 (KLMS, zip + 보고서 PDF).** 성적 = Driving Score 순위 80% + Novelty(보고서) 20%.

## 0. 작업 시작 전 (매 세션 필수)

1. `Final Project/Final_Project_Instructions.md`와 `Final Project/handoff.md`를 읽는다. 세부 규정은 `student/README.md`.
2. `/session-start` 스킬로 동기화·무결성 점검을 한다. 작업을 마칠 때는 `/session-end`로 `handoff.md`를 갱신한다.
3. `handoff.md`의 "다음 작업"과 사용자의 이번 요청이 다르면, 사용자의 요청을 따르되 handoff에 반영한다.

## 1. 폴더 구조와 수정 권한

| 경로 | 용도 | 수정 |
|---|---|---|
| `Final Project/CLAUDE.md`, `handoff.md`, `EXPERIMENTS.md`, `docs/`, `tools/` | 공통 규칙·문서·점검 도구 | 가능 |
| `Final Project/student/` | 실제 개발 코드 (모든 스크립트는 이 폴더에서 실행) | 아래 표 참고 |
| `Final Project/student_original/` | 원본 스켈레톤 보존·비교용 | **절대 금지** (수정·삭제·이동·덮어쓰기 모두) |

`student/` 내부 파일 등급 (근거: `student/README.md` §4, `grading/MANIFEST.json`):

| 등급 | 파일 | 규칙 |
|---|---|---|
| STRICT | `evaluate.py`(“Do not change this file”), `make_submission.py`, `grading/**` | **절대 수정 금지** |
| RELEASE | MANIFEST에 있는 나머지(`gym_carla/course/**`, `envs/carla_env.py`, `sensors.py`, `actions.py`, `third_party/**`, `gym_carla/__init__.py`) | 채점은 항상 원본을 사용한다. 학습용 변경도 **사용자 승인 후에만**. 변경 시 원본 사본에서 평가 점수 재확인 |
| FREE | `agent/**`, `train_rl.py`, `train_il.py`, `collect_data.py`, `gym_carla/envs/training.py` | 수정 가능 (TODO 구현 대상) |

- 코드 주석에 `Do not change` / `Do not modify` 류 표시가 있으면 그 부분은 등급과 무관하게 수정하지 않는다.
- 수정 후에는 `python "Final Project/tools/check_skeleton.py"`로 원본 대비 변경과 수정 금지 영역을 검증한다.

## 2. 과제 규정 (요약 — 원문 우선)

- 최종 정책에는 **RL이 반드시 포함**된다 (IL 사전학습은 허용).
- **End-to-end**: 행동은 신경망이 센서 입력으로부터 직접 산출한다. 손으로 쓴 주행 규칙(“LiDAR < 12 m면 브레이크”), PID / pure pursuit / Stanley / MPC 등 규칙 기반 제어기의 전부 또는 일부 사용, 그 출력을 입력·행동에 섞는 것 모두 금지. 규칙 기반 제어기는 **데이터 수집용으로만** 허용.
- 정책 입력은 `sensors` dict만. agent에서 `import carla`, `gym_carla/course/` 값 사용 금지. 보상·종료 판정(`training.py`)에는 시뮬레이터 정보를 써도 된다.
- 센서는 차량에 장착된 위치여야 한다. 학습과 `act()`의 **SENSORS·관측 전처리·행동 형식은 동일**해야 한다.
- 제출물은 `agent/` 하나. 외부 파일·모듈·절대경로·`sys.path` 사용 불가. 모델은 `os.path.join(folder, ...)`, `map_location='cpu'`로 로드. 학습 코드 사본은 `agent/training/`에(데이터·로그·체크포인트 제외).
- `act()`는 평균 0.5 s보다 충분히 빠르게. Python 3.12 / CARLA 0.9.16 기준.
- 규정이 불명확하면 **임의로 해석하지 말고 사용자에게 질문**한다.

## 3. 사용자 승인이 필요한 작업

다음은 실행 전에 무엇을, 왜, 얼마나(시간·용량) 하는지 밝히고 허락을 받는다.

- 학습 실행(`train_rl.py`, `train_il.py`, 수 분 이상 걸리는 모든 작업), 데이터 수집
- 패키지 설치·삭제·업그레이드, conda 환경 생성·변경
- 모델·체크포인트·로그·데이터 삭제 또는 덮어쓰기 (`agent/model.pth`는 `promote_model.py`로만 교체하며, 기존 파일은 자동 백업된다)
- RELEASE 등급 파일 수정, git 히스토리 변경(`reset --hard`, `rebase`, force push 금지), 원격 push

## 4. 코드 작업 원칙

- 수정 전에 관련 파일의 구조와 호출 관계(예: `agent.py` ↔ `train_rl.py` ↔ `carla_env.py` ↔ `training.py`)를 먼저 읽고 파악한다.
- 단순하고 효과적인 방법을 우선한다. 요청 범위를 넘는 리팩터링·구조 변경을 하지 않는다.
- 주요 설계 결정(관측, 행동, 보상, 네트워크, 알고리즘, 하이퍼파라미터)에는 **이유와 대안**을 짧게 설명한다.
- 사용자가 코드를 직접 이해할 수 있도록, 변경한 코드의 동작을 파일·함수 단위로 설명한다. 설명은 한국어, 코드·식별자·주석은 영어.
- Python 실행·패키지 설치는 항상 그 PC의 프로젝트 conda 환경(Python 3.12)에서 한다: 로컬 **`carla`**, 연구실 **`ye`** (`.machine.json`의 `conda_env`·`python`). base나 다른 환경에 설치하지 않는다.
- 경로는 `student/` 기준 상대 경로만 사용한다. 절대 경로는 `Final Project/.machine.json`(git 제외)에만 둔다.

## 5. 검증과 보고

- **실행해서 확인한 것만 “완료/성공”이라고 말한다.** 문법 확인, 단위 테스트, CARLA 실제 실행, `evaluate.py` 3회 평가는 서로 다른 수준의 검증이다. 어느 수준까지 확인했는지 명시한다.
- 학습 성능은 학습 return이 아니라 **`evaluate.py`의 Driving Score**(3회 평균, RC·IP·충돌 내역 포함)로 판단한다.
- 실패·중단도 원인과 함께 기록한다.

## 6. 여러 컴퓨터 작업 (상세: `docs/multi_pc_workflow.md`)

- 코드는 Git(GitHub `origin`)으로만 동기화한다. 시작 시 `git pull --ff-only`, 종료 시 commit + push. force push 금지.
- 브랜치: 두 PC 모두 기본은 `main` (검증된 공용 코드, 에이전트 변형 폴더 `agent/`·`agent_*/`, handoff·실험 기록).
  **에이전트 변형(센서·관측·네트워크)은 브랜치가 아니라 폴더로 나눈다** (`--agent`).
  **공용 코드(보상, PPO, 환경 래퍼)를 바꾸는 실험은 `exp/<이름>` 브랜치**에서 하고, 효과가 확인되면 main에 merge, 아니면 버린다.
  예외: 기본 동작을 그대로 두고 **옵션으로 고르는 변형**(예: `train_rl.py --reward stall`, 값은 `config.json`에 기록)은 main에서 추가해도 된다. 행동 형식은 에이전트 폴더의 `to_control()`로 나눈다.
  handoff·`EXPERIMENTS.md`는 main에서만 갱신한다 (exp 브랜치 실험도 main의 기록에 등록).
- 모델 가중치(`*.pth`)·체크포인트·데이터·원시 로그는 git에 넣지 않는다. PC 간 이동은 문서의 절차를 따르고 SHA256으로 확인한다.
- 실험 ID는 `YYYYMMDD-HHMM_<machine>_<name>` 형식이라 두 PC의 결과 폴더가 겹치지 않는다. 다른 PC의 실험 폴더는 덮어쓰지 않는다.
- 학습 중인 PC가 있으면 `handoff.md`의 "진행 중인 학습"에 기록하고, 그 실험 폴더는 다른 PC에서 건드리지 않는다.

## 7. 실험 기록

- 모든 학습 실행은 `EXPERIMENTS.md`에 한 줄로 등록한다(ID, PC, 베이스라인 대비 변경점, 설정, 평가 결과, 체크포인트 위치).
- 실험마다 설정·시드·git commit·결과를 `student/experiments/<ID>/`에 분리 저장한다. 보고서의 Novelty(베이스라인 대비 효과) 근거로 쓴다.
- 한 번에 한 가지 변수만 바꾸는 비교를 우선한다. 남은 일정(마감 12/20)과 연구실 PC 사용 시간(하루 약 5시간)을 고려해 학습 계획을 제안한다.
