# handoff.md — 현재 상태

> 이 파일은 **현재 상태의 스냅샷**이다. 이력을 덧붙이지 말고 각 섹션을 최신 내용으로 고쳐 쓴다.
> 과거 경과는 맨 아래 "최근 작업 로그"(최근 5개까지)와 git log, `EXPERIMENTS.md`에 남긴다.

**마지막 작업:** 2026-12-10 · 로컬 PC (`local`) · Claude Code (VS Code)
**마감까지:** 10일 (2026-12-20 23:59)

---

## 1. 진행 중인 학습

| PC | 실험 ID | 시작 | 예상 종료 | 상태 확인 방법 |
|---|---|---|---|---|
| 없음 | | | | |

## 2. 프로젝트 목표와 현재 단계

- 목표: RL이 포함된 end-to-end 정책으로 Town05 경로 1,185 m 완주 + S1/S2/S3 무충돌 → Driving Score 최대화. 보고서에 베이스라인 대비 Novelty 제시.
- **현재 단계: 0. 작업 환경 구성 완료 / 학습 코드 수정 시작 전.**
- 단계 계획(초안, 사용자 확인 전): 0 환경 구성 → 1 Python 3.12·CARLA 환경 구축 및 스켈레톤 동작 확인 → 2 TODO 구현(ActorCritic, PPO update, reward) + 체크포인트·재개 기능 → 3 베이스라인 학습·평가 → 4 개선(Novelty) 실험 → 5 제출 점검·보고서.

## 3. 완료된 작업

- `student_original/` 생성 (원본 스켈레톤 77개 파일, 읽기 전용 속성 설정). `grading/MANIFEST.json` 69개 해시 일치 확인.
- 작업 규칙·문서: `CLAUDE.md`(루트 포인터 + `Final Project/CLAUDE.md`), `handoff.md`, `EXPERIMENTS.md`, `docs/multi_pc_workflow.md`, `machine.example.json`.
- 점검 도구: `tools/check_skeleton.py`(원본 대비 변경·수정 금지 영역·agent 정적 검사), `tools/preflight.py`(PC·git 동기화·무결성).
- Git: `.gitattributes`(`* -text`, 줄바꿈 변환 방지), `.gitignore`(가중치·데이터·로그·PC별 설정 제외).
- Claude: `.claude/settings.json`(권한 가드), 스킬 5개(`session-start`, `session-end`, `rl-review`, `experiment-analysis`, `compliance-check`).
- 로컬 PC: conda 환경 **`carla`** 생성 (conda-forge, Python 3.12.16) + `carla==0.9.16`, `torch==2.14.1+cu126`, `requirements.txt` 전체 설치. `.machine.json` 작성, `env/freeze_local.txt` 기록.
- 로컬 PC: CARLA 0.9.16 서버를 `C:\CARLA_0.9.16`에 설치 (zip 7,812,252,810 B 크기 일치, 압축 해제 19 GB, Town05 포함). 실행은 DirectX 런타임 설치 후 확인 필요.

## 4. 현재 모델·알고리즘 구조 (스켈레톤 그대로, 미구현)

- 센서: 전방 RGB 카메라 160×120 1개 (`agent/agent.py` `SENSORS`).
- 관측: `make_obs()` = ego 9개(speed, steer, route_offset, heading_error, route_preview 5) + 카메라 60×80×3 flatten → `OBS_DIM = 14409`. `RunningMeanStd`로 정규화.
- 행동: `[pedal, steering rate]` ∈ [−1, 1]², Gaussian 정책, 평가 시 평균 사용.
- 네트워크: `ActorCritic` — **TODO (비어 있음)**. 알고리즘: PPO — `train_rl.py` `train_net()` **TODO**. 보상: `training.py` `get_reward()` **TODO** (현재 0 반환).
- 하이퍼파라미터(스켈레톤 기본): lr 3e-4, γ 0.99, λ 0.95, clip 0.2, K_epoch 10, T_horizon 2048, minibatch 256, total_updates 500, reward_scale 0.1.

## 5. 주요 수정 파일과 이유

| 파일 | 변경 | 이유 |
|---|---|---|
| `student/` 코드 | 없음 | 아직 학습 코드 수정 전 |

## 6. 학습 설정과 실행 명령

아직 학습 실행 가능 상태 아님 (TODO 미구현, 학습 환경 미구축). 스켈레톤 기준 명령 (`student/`에서, CARLA 서버 먼저 실행):

```bash
python train_rl.py --segment mix --render 0     # 주의: agent/model.pth, models/ppo_*.pth 덮어씀
python evaluate.py                              # 공식 평가 3회
python "../tools/check_skeleton.py"             # 원본 대비 검증
```

## 7. 학습 결과와 체크포인트 위치

없음. (`EXPERIMENTS.md` 참고)

## 8. 환경 상태 (PC별)

| 항목 | 로컬 PC | 연구실 PC |
|---|---|---|
| `.machine.json` | 작성 완료 (`artifact_dir` 미정) | 미작성 |
| conda 환경 `carla` | Python 3.12.16, carla 0.9.16, torch 2.14.1+cu126 (CUDA OK, sm_75), numpy 1.26.4, gym 0.25.2, pygame 2.6.1, py_trees 0.8.3, networkx 3.4.2, shapely 2.0.7, ephem 4.2.1, six 1.17.0. `pip check` 이상 없음 | 미확인 |
| CARLA 0.9.16 서버 | `C:\CARLA_0.9.16` 설치. **실행 실패: DirectX 런타임 없음** (설치 파일 `C:\CARLA_0.9.16\prereq\dx\DXSETUP.exe` 준비됨, 관리자 실행 필요) | 미확인 |
| GPU | RTX 2080 Ti 11 GB 확인 (`nvidia-smi`) | RTX 3090 (사용자 제공 정보) |
| Claude Code | VS Code 확장 v2.1.339 | 미확인 |
| OS | Windows 11 | 미확인 |

## 9. 발견된 문제와 해결 여부

| 문제 | 상태 |
|---|---|
| Windows `core.autocrlf=true` → 다른 PC에서 clone 시 CRLF 변환으로 MANIFEST 해시 불일치 위험 | 해결: `.gitattributes` `* -text` |
| `train_rl.py`는 실행할 때마다 best를 0부터 다시 세어 `agent/model.pth`를 덮어씀, optimizer·step 미저장 → 재개 불가 | 미해결: 단계 2에서 체크포인트·재개 기능 구현 예정 (`docs/multi_pc_workflow.md` §4.2 설계) |
| 로컬 PC에 Python 3.12 / carla 패키지 환경 없음 | 해결: conda `carla` 환경 |
| `conda create`가 Anaconda 기본 채널 약관(ToS) 미동의로 실패 | 우회: `-c conda-forge --override-channels` 사용 (약관 동의는 사용자 몫이라 대신 하지 않음) |
| `C:\` 바로 아래에 zip 다운로드 시 쓰기 오류(curl exit 23, 일반 권한) | 해결: `C:\CARLA_0.9.16\` 폴더 안에 다운로드 |
| `CarlaUE4.exe` 실행 즉시 종료, 로그 없음. `XINPUT1_3.dll`, `d3dx9_43.dll` 등 레거시 DirectX DLL 없음 | 미해결: 사용자가 `DXSETUP.exe`를 관리자 권한으로 실행해야 함 (Microsoft 서명 확인 완료) |
| torch 버전: 설치 PDF(중간 프로젝트)는 2.11.0+cu128, Final `requirements.txt`는 2.14.1 | 결정: 2.14.1 사용 (README "same torch version"). 2.14.1 Windows 빌드는 cu126/cu130/cu132뿐 → cu126 선택 |

## 10. 검증 완료 / 미검증

**검증 완료 (실제 실행)**
- `student_original/` ≡ `student/` (diff 동일), 둘 다 MANIFEST 69/69 일치.
- `tools/check_skeleton.py`: 현 상태 OK. 스크래치 복사본에서 STRICT 파일 수정, RELEASE 파일 수정, `import carla`, 절대경로, 신규 파일을 각각 탐지하는 것 확인.
- `tools/preflight.py --env --no-fetch` 실행 확인: `carla` 환경 Python 3.12.16, carla 0.9.16 인식.
- `import carla`, `carla.Client('localhost', 2000).get_client_version()` = 0.9.16 (서버 접속은 아님).
- torch 2.14.1+cu126: `cuda.is_available()` True, RTX 2080 Ti에서 1024×1024 matmul 실행 성공, arch list에 sm_75·sm_86 포함.
- `carla` 환경에서 `import gym_carla, evaluate`, `load_agent_module('agent')` 성공 (OBS_DIM 14409).

**미검증**
- CARLA 서버 실행·접속 (DirectX 런타임 설치 대기), `preflight.py`의 `git fetch` 경로.
- `.claude/settings.json` 권한 규칙의 실제 차단 동작 (다음 세션부터 적용).
- 연구실 PC에서의 clone·환경·Remote Control 동작.
- 2080 Ti에서 requirements의 torch 버전 CUDA 지원(sm_75) 여부.

## 11. 다음 작업 (우선순위)

1. **[사용자 결정]** PC 간 체크포인트 이동 방법(클라우드 폴더 / USB), 연구실 PC OS와 원격 접속 규정 확인.
2. **[사용자]** `C:\CARLA_0.9.16\prereq\dx\DXSETUP.exe` 관리자 실행 (DirectX End-User Runtime).
3. CARLA 서버 실행 확인: `C:\CARLA_0.9.16\CarlaUE4.exe` (실제 서버는 `CarlaUE4-Win64-Shipping.exe`, 실행기는 바로 종료됨) → Python 클라이언트 접속·Town05 로드.
4. 스켈레톤 동작 확인 (`evaluate.py`는 모델이 없어 실패하므로, 환경 생성·reset·step 수준 확인).
5. 단계 2: TODO 구현 계획 수립·사용자 확인 → `ActorCritic`, PPO update, reward 구현 + 실험 폴더·체크포인트·재개 기능.
6. 연구실 PC 최초 설정: clone → conda `carla` 환경 구축 (`docs/multi_pc_workflow.md` §2) → `.machine.json` → `/session-start`.

## 12. 결정이 필요한 사항 / 사용자 확인 대기

- 체크포인트 이동 매체 (위 1번).
- 연구실 PC의 Remote Control 사용 가능 여부 (연구실 규정).

---

## 최근 작업 로그 (최근 5개만 유지, 오래된 것부터 삭제)

- 2026-12-10 · local · 작업 환경 구성: 원본 보존, 규칙·문서·도구·스킬·권한 가드 작성. 학습 코드 미수정.
- 2026-12-10 · local · conda `carla` 환경(Python 3.12.16) + carla 0.9.16 설치. CARLA 서버는 이 PC에 없음 확인.
- 2026-12-10 · local · torch 2.14.1+cu126, requirements 설치(검증 완료). CARLA 서버 `C:\CARLA_0.9.16` 설치, DirectX 런타임 없어 실행 실패 → 사용자 설치 대기.
