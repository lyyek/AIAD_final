# 여러 컴퓨터 작업 절차 (로컬 PC ↔ 연구실 PC)

| | 로컬 PC (`local`) | 연구실 PC (`lab`) |
|---|---|---|
| 사양 | i9-13900K, RTX 2080 Ti 11 GB, RAM 32 GB | RTX 4070 (CPU·RAM 확인 필요) |
| conda 환경 | `carla` | `ye` (기존 환경) |
| 사용 시간 | 제한 없음 (야간 학습 가능) | 하루 기본 약 5시간 |
| OS | Windows 11 | (확인 필요) |

원칙은 세 가지다. ① 코드는 Git으로만 옮긴다. ② 무거운 산출물(가중치·체크포인트·데이터)은 git 밖에서, 해시로 확인하며 옮긴다.
③ 한 실험 폴더는 한 PC만 쓴다. 그러면 두 PC가 같은 파일을 덮어쓸 수 없다.

---

## 1. 컴퓨터별 설정 분리

- 각 PC에서 `Final Project/machine.example.json`을 `Final Project/.machine.json`으로 복사해 채운다 (git 제외 파일).
  `machine_id`(`local` / `lab`), 학습용 Python 경로, CARLA 경로·포트, 산출물 공유 폴더 같은 **절대 경로는 이 파일에만** 둔다.
- 코드와 문서에는 `student/` 기준 상대 경로만 쓴다 (스켈레톤도 `agent/`, `models/`, `data/`를 상대 경로로 사용한다).
- Claude Code 로컬 설정(`.claude/settings.local.json`)도 git 제외. 공통 권한 가드는 `.claude/settings.json`(git 포함).

## 2. Python 환경 (두 PC 동일하게)

필수: **Python 3.12, CARLA 0.9.16** (채점 환경). 나머지는 `student/requirements.txt`(TA 검증 버전)를 기준으로 맞춘다.
**모든 패키지 설치와 실행은 각 PC의 프로젝트 conda 환경에서 한다**: 로컬 `carla`, 연구실 `ye`
(이름은 PC마다 다르고 `.machine.json`의 `conda_env`·`python`에 적는다. 내용(Python 3.12, carla 0.9.16, torch, requirements)은 같게 맞춘다).
아래 명령은 새로 만드는 경우이고, 연구실은 `ye`를 활성화한 뒤 `preflight.py --env`에서 빠진 패키지만 설치한다.

```bash
# Anaconda 기본 채널은 약관 동의가 필요하므로 conda-forge 사용
conda create -n carla -c conda-forge --override-channels python=3.12
conda activate carla
python -m pip install carla==0.9.16     # CARLA Python API (서버와 같은 버전)
# torch: requirements.txt와 같은 2.14.1의 CUDA 12.6 빌드 (2080 Ti sm_75, 4070 sm_89 모두 지원. nvcc 불필요)
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
cd "Final Project/student"
python -m pip install -r requirements.txt     # numpy 1.26.4, gym 0.25.2, pygame, 시나리오 패키지
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_arch_list())"
# 3) 설치 결과 기록 (PC 간 비교용, git에 커밋)
pip freeze > "../env/freeze_<machine_id>.txt"
```

- CARLA 서버: https://github.com/carla-simulator/carla/releases 의 0.9.16 `[Windows] CARLA_0.9.16.zip`(약 7.8 GB, Town05 포함 → AdditionalMaps 불필요)을
  받아 압축 해제 (로컬 PC: `C:\CARLA_0.9.16`). `CarlaUE4.exe` 실행 시 DirectX 오류가 나면 DirectX End-User Runtime 설치.
  `C:\` 바로 아래에는 일반 권한으로 파일을 쓸 수 없으므로 폴더를 만들고 그 안에 받는다.
- 과제 설치 안내 PDF(중간 프로젝트)는 torch 2.11.0 + CUDA 12.8이지만, Final Project `requirements.txt`가 torch 2.14.1을 지정하므로 2.14.1을 따른다 (README §3: "same torch version").
- 패키지 추가 시 `pip install <pkg> "numpy==1.26.4"`처럼 numpy를 고정한다 (README §3). 추가한 패키지는 두 PC 모두에 설치하고 `handoff.md`에 적는다.
- 확인: `python "Final Project/tools/preflight.py" --env` → Python 3.12, carla/torch/numpy/gym 버전, CUDA 사용 가능 여부 출력.
- 주의(미검증): RTX 2080 Ti는 compute capability 7.5다. 설치한 torch 빌드가 지원하는지 `torch.cuda.get_arch_list()`에 `sm_75`가 있는지 확인한다.
- 환경 설치는 사용자 승인 후 진행한다 (CLAUDE.md §3).

## 3. Git 동기화 규칙

- 원격: `origin` = GitHub `lyyek/AIAD_final`, 기본 브랜치 `main`. 두 PC 모두 `main`에서 작업한다 (1인 프로젝트, 동시에 두 PC에서 코드를 편집하지 않는 전제).
- **변형 관리 규칙 (2026-12-10 결정)**

  | 무엇이 다른가 | 방법 | 예 |
  |---|---|---|
  | 에이전트 내부만 (SENSORS, `make_obs`, 네트워크) | **폴더**: `agent/`(A), `agent_<이름>/` + `--agent` | `agent_camlidar/` (C) |
  | 공용 코드 (보상 `training.py`, 행동 표현, PPO, 환경) | **브랜치** `exp/<이름>` → 효과 있으면 main에 merge, 없으면 삭제 | `exp/reward-v2`, `exp/steer-angle` |

  - 이유: 폴더 방식은 공용 코드 수정이 모든 변형에 자동 반영되고 handoff가 하나로 유지된다. 공용 코드 자체를 바꾸는 실험은 폴더로 나눌 수 없으므로 브랜치로 격리해 main의 베이스라인을 보호한다.
  - exp 브랜치 실험도 `config.json`에 commit과 코드 사본(`code/`)이 남는다. 기록(`EXPERIMENTS.md`, handoff)은 main에서 갱신한다.
  - exp 브랜치로 학습 중인 PC에서는 그 실험이 끝날 때까지 브랜치를 바꾸지 않는다 (실행 중인 프로세스는 이미 코드를 읽었지만, 재개·평가 시 코드가 달라진다).
- **시작**: `git pull --ff-only` → 실패하면(양쪽에 다른 커밋) 멈추고 원인을 확인한다. 자동 merge·rebase·force push는 하지 않는다.
- **종료**: 변경을 commit → push. push가 거부되면 pull 후 충돌을 직접 확인한다.
- 학습이 돌아가는 동안 코드를 다른 PC에서 고쳐야 하면: 학습 중인 PC는 실행 중인 코드의 commit을 `config.json`에 남기므로, 다른 PC에서 고쳐 push해도 실행 중인 실험에는 영향이 없다. 학습 PC에서 다음에 pull할 때만 반영된다.
- `.gitattributes`의 `* -text`: 줄바꿈 자동 변환을 끈다. Windows `core.autocrlf=true`로 clone하면 LF가 CRLF로 바뀌어 `grading/MANIFEST.json` 해시와 달라지고, `make_submission.py`가 "평가 파일이 수정됨" 경고를 낸다. 이 설정이 그것을 막는다.

## 4. 실험·모델·체크포인트 관리

### 4.1 실험 폴더 (`train_rl.py`에 구현됨, 2026-12-10)

```
student/experiments/<ID>/            ID = YYYYMMDD-HHMM_<machine>_<name>   예: 20261211-1400_lab_ppo-base
├── config.json        git O  하이퍼파라미터, segment, seed, SENSORS, OBS_DIM, git commit, machine, parent(이어받은 실험 ID)
├── notes.md           git O  목적, 바꾼 점, 관찰, 결론
├── metrics.csv        git O  update별 통계 (loss, entropy, avg return, steps, 시간)
├── episodes.csv       git O  episode별 return, 길이, route_s, end_reason, segment
├── code/              git O  시작 시 실제 사용한 agent.py·train_rl.py·training.py 사본 (재개마다 code_resume<k>/)
├── eval/*.json|txt    git O  evaluate.py 결과 (DS, RC, IP, 충돌 내역)
├── checkpoints.sha256 git O  아래 체크포인트들의 SHA256 (PC 간 이동 확인용)
├── checkpoints/       git X  last.pth, best.pth, update_<n>.pth
└── train.log, tb/     git X  콘솔 출력 전체 (stdout·stderr), 원시 로그
```

`.gitignore`가 이미 이 구조에 맞춰져 있다 (`*.pth`, `experiments/*/checkpoints/`, `tb/`, `*.log` 제외).
진행 상황은 `python "Final Project/tools/dashboard.py"` → http://127.0.0.1:8765 에서 모든 실험을 함께 본다 (pull한 다른 PC 실험 포함).

### 4.2 학습 재개용 체크포인트 형식 (구현됨. `eval/`, `notes.md`, `checkpoints.sha256`은 수동 작성)

`checkpoints/last.pth` (N update마다, 임시 파일에 쓴 뒤 `os.replace`로 교체 → 저장 중 중단돼도 이전 파일이 남음):

| 키 | 내용 | 이유 |
|---|---|---|
| `model`, `obs_rms` | 네트워크, 관측 정규화 통계 | 스켈레톤 `save_checkpoint()`와 같은 키 → `Agent`가 그대로 로드 가능 |
| `optimizer` | Adam 상태 | 재개 직후 학습이 흔들리지 않도록 |
| `n_update`, `total_steps`, `n_epi` | 진행 카운터 | 이어서 세고, 학습률 스케줄 등에 사용 |
| `best_avg`, `recent_scores` | best 판정 상태 | 스켈레톤은 재실행 시 best가 0부터 다시 시작해 `agent/model.pth`를 덮어쓴다 → 이를 막음 |
| `rng` | python / numpy / torch(+cuda) RNG 상태 | 재현성 (단, CARLA 시뮬레이션 자체가 완전히 결정적이지 않으므로 완전 재현은 보장 불가) |
| `config`, `git_commit`, `machine` | 실행 조건 | 어떤 코드·설정으로 만든 모델인지 추적 |

- 재개: `--resume experiments/<ID>` (같은 PC) → 같은 폴더에서 이어서 학습. 환경은 새 episode로 시작한다.
- **다른 PC에서 재개**: 새 ID(`..._lab_<name>-r1`)를 만들고 `config.json`의 `parent`에 원래 ID를 적은 뒤 `last.pth`를 가져와 시작한다. 원래 PC의 폴더는 건드리지 않는다.
- `agent/model.pth`(제출 모델)는 학습이 자동으로 덮어쓰지 않고, 평가로 고른 체크포인트를 명시적으로 복사(promote)할 때만 바꾼다. 제출 모델에는 `model`, `obs_rms`만 넣는다 (optimizer 제외 → 용량 절감).
- 제출 모델 교체: `python promote_model.py experiments/<ID> [best|last|update_<n>]` (기존 `agent/model.pth`는 `models/agent_backup_<시각>.pth`로 백업).
- 저장 시점: `last.pth`는 매 update(중단 시 최대 1 rollout 손실), `best.pth`는 최근 10 에피소드 평균 return이 갱신될 때, `update_<n>.pth`는 10 update마다.
- 연구실 PC: `--max-hours 4.5`처럼 지정하면 그 시간이 지난 update 직후 저장하고 종료한다.

### 4.3 PC 간 체크포인트 이동

- 연구실 → 로컬: **실험 폴더 전체를 zip 하나로** 옮긴다 (§6.3–6.5). 연구실은 공용 계정이라 거기서 commit·push하지 않는다.
- 매체(사용자 결정): USB, 또는 InPrivate 창으로 접속한 본인 클라우드.
- 로컬 → 다른 곳: 필요한 실험의 `checkpoints/last.pth`, `best.pth`(와 IL 데이터가 필요하면 `data/`). 작은 파일(config, metrics, eval)은 git으로 이미 이동된다.
- 확인: 받은 쪽에서 SHA256을 `checkpoints.sha256`과 비교한다.
  ```bash
  python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" path/to/last.pth
  ```
- 공유 폴더에도 `<ID>/` 단위로 두고, 다른 PC의 폴더에 덮어쓰지 않는다.

## 5. 컴퓨터를 옮길 때 체크리스트

**떠나는 PC**
0. **연구실 PC라면 §6.3 종료 절차를 따른다** (zip으로 가져오고, commit·push는 로컬에서 한다).
1. 학습 중이면: 계속 돌릴지 결정. 멈출 경우 Ctrl+C로 정상 종료(마지막으로 끝난 update가 `checkpoints/last.pth`에 남는다) → 저장 확인.
2. 다른 PC에서 이어 쓸 체크포인트를 공유 폴더에 복사하고 SHA256을 `checkpoints.sha256`에 기록.
3. `EXPERIMENTS.md`, `handoff.md` 갱신 (`/session-end`).
4. commit → push. `git status`가 깨끗하고 `ahead 0`인지 확인.

**도착한 PC**
1. `git pull --ff-only`.
2. `python "Final Project/tools/preflight.py"` → 동기화 상태·원본 무결성 확인 (`/session-start`).
3. `handoff.md`의 "진행 중인 학습"·"다음 작업" 확인. 필요한 체크포인트를 공유 폴더에서 가져와 해시 확인.
4. CARLA 서버 실행 후 작업 시작.

## 6. 연구실 PC (여러 명이 쓰는 공용 계정)

연구실 PC는 여러 명이 같은 Windows 계정(`ave`)을 쓴다. 떠날 때는 다음 세 가지를 지킨다.
① 과제 코드·결과를 남기지 않는다. ② 로그인 흔적(GitHub, 클라우드)을 남기지 않는다. ③ GPU를 비워 둔다.

그래서 **연구실에서는 commit·push하지 않는다.** 실험 폴더를 zip 하나로 가져와서 로컬 PC에서 commit한다.
이렇게 하면 연구실 PC에 GitHub 로그인이 필요 없다.

위치 (연구실): 저장소 `C:\Users\ave\Desktop\RL_final_rpoject\yeoeun_20264232\AIAD_final`, conda `ye`, CARLA `C:\Users\ave\Desktop`.
명령은 Anaconda Prompt(cmd, `(ye)`) 기준이다.

### 6.1 시간 계획 (하루 약 5시간)

- 짧은 실험(디버깅, 보상 수정 확인, segment별 학습)은 로컬 PC에서, 큰 학습은 연구실 PC에서 돌리는 것을 기본으로 한다. 로컬 PC는 야간 장시간 학습에 쓴다.
- `--max-hours H`를 쓰면 H시간이 지난 update 직후 저장하고 종료한다. H는 다음과 같이 잡는다.
  - 평가를 생략할 때: **퇴실까지 남은 시간 − 0.5 h** (정리 약 15분 + 여유)
  - 평가까지 할 때: **퇴실까지 남은 시간 − 0.75 h**

### 6.2 남길 것 / 지울 것

| 대상 | 위치 (연구실) | 처리 | 이유 |
|---|---|---|---|
| 실험 폴더 `experiments/<ID>/` 전체: `config.json`, `code/`, `metrics.csv`, `episodes.csv`, `train.log`, `checkpoints/`, `eval/` | 저장소 `student\experiments\` | **zip으로 가져감** | 체크포인트·`train.log`는 git 제외라 이 zip이 유일한 사본. A 2 h 기준 약 20 MB 이하 (체크포인트 0.8 MB × 10 update마다 + `last.pth` 2.3 MB) |
| 저장소 클론 `AIAD_final\` | `...\yeoeun_20264232\` | **삭제** (zip 업로드 확인 후) | 코드는 GitHub에 있다. 공용 계정에 과제 코드를 남기지 않는다 |
| `agent\model.pth`, `models\` (promote 결과·백업) | 클론 안 | 클론과 함께 삭제 | `best.pth`로 언제든 다시 만들 수 있다 |
| `.machine.json` | 클론 안 | 클론과 함께 삭제 | 비밀 정보는 없고, 다음에 §6.4대로 다시 만든다 |
| zip, `.sha256.txt` | `...\yeoeun_20264232\` | 업로드 확인 후 삭제 | |
| GitHub 로그인 정보 | Windows 자격 증명 관리자 | **있으면 삭제** | 남아 있으면 다른 사람이 내 저장소에 push할 수 있다 |
| 클라우드·메일 로그인 | 브라우저 | InPrivate 창(Edge `Ctrl+Shift+N`)으로만 로그인하고, 끝나면 창을 닫는다 | |
| pip 다운로드 캐시 (torch 약 2.5 GB) | `%LOCALAPPDATA%\pip\cache` | 삭제 권장 | 공용 디스크 확보. 필요하면 다시 받는다 |
| conda 환경 `ye` | `C:\Users\ave\anaconda3\envs\ye` | **유지** | 공개 패키지만 들어 있다. 매일 재설치(약 2.5 GB)하지 않기 위해. 연구실 사용을 완전히 끝낼 때 본인 환경이면 `conda env remove -n ye` |
| CARLA 서버 | `C:\Users\ave\Desktop` | **유지**, 프로세스만 종료 | 기존 설치본이라 다른 사람도 쓸 수 있다 |

### 6.3 종료 절차 (순서대로)

**0. 학습 종료 확인.** 콘솔에 `stopping: --max-hours ... reached`(또는 `interrupted: ...`)가 나오고 프롬프트로 돌아왔는지 본다.
도중에 멈춰야 하면 `Ctrl+C`를 한 번만 누른다. 마지막으로 끝난 update까지 저장된다.

**1. (선택, 시간이 20분 이상 남았을 때) 평가.**
`evaluate.py`는 결과를 화면에만 출력하므로 파일로 받는다. 실행 중에는 화면에 아무것도 나오지 않는다.
```
cd /d "C:\Users\ave\Desktop\RL_final_rpoject\yeoeun_20264232\AIAD_final\Final Project\student"
set ID=<실험 ID, 예: 20261210-1650_lab_ppo-lidar-base>
python promote_model.py experiments\%ID% best
mkdir experiments\%ID%\eval
python evaluate.py > experiments\%ID%\eval\eval_best.txt 2>&1
type experiments\%ID%\eval\eval_best.txt
```
시간이 부족하면 생략한다. 평가는 나중에 로컬 PC에서 zip의 `best.pth`로 할 수 있다.

**2. 실험 폴더 zip + SHA256.**
```
cd /d "C:\Users\ave\Desktop\RL_final_rpoject\yeoeun_20264232\AIAD_final\Final Project\student\experiments"
set ID=<실험 ID>
set OUT=C:\Users\ave\Desktop\RL_final_rpoject\yeoeun_20264232\%ID%.zip
tar -a -c -f "%OUT%" %ID%
certutil -hashfile "%OUT%" SHA256 > "%OUT%.sha256.txt"
type "%OUT%.sha256.txt"
dir "%OUT%"
```

**3. 가져가기.** zip과 `.sha256.txt`를 USB에 복사하거나, InPrivate 창에서 본인 클라우드(Google Drive 등)에 올린다.
올라간 파일 크기가 `dir`에 나온 바이트 수와 같은지 확인한다.

**4. 프로세스 종료 (GPU 비우기).**
```
taskkill /im CarlaUE4-Win64-Shipping.exe /f
nvidia-smi
```
`nvidia-smi`에서 내 python·CARLA 프로세스가 없으면 된다.

**5. 삭제.** 3이 확인된 뒤에만 한다. 되돌릴 수 없다. `%ID%`를 쓰므로 2와 같은 창에서 실행한다.
```
cd /d C:\Users\ave\Desktop\RL_final_rpoject\yeoeun_20264232
rmdir /s /q AIAD_final
del "%ID%.zip" "%ID%.zip.sha256.txt"
python -m pip cache purge
```

**6. 로그인 흔적 제거.**
```
cmdkey /list | findstr /i github
```
나온 항목이 있으면 `cmdkey /delete:<Target 이름>`으로 지운다. 보통 `cmdkey /delete:git:https://github.com`이다.
- `git config --global user.name` / `user.email`을 연구실에서 직접 설정했다면 `git config --global --unset user.name`, `git config --global --unset user.email`로 지운다.
- 브라우저의 InPrivate 창을 닫는다. Claude Code·VS Code에 로그인했다면 로그아웃한다.

### 6.4 다음 연구실 사용 때 복구 (약 3분)

```
cd /d C:\Users\ave\Desktop\RL_final_rpoject\yeoeun_20264232
git clone https://github.com/lyyek/AIAD_final.git
cd "AIAD_final\Final Project"
copy machine.example.json .machine.json
notepad .machine.json
```
`.machine.json`을 아래 내용으로 바꿔서 저장한다.
```json
{
  "machine_id": "lab",
  "description": "Lab PC / RTX 4070",
  "python": "C:/Users/ave/anaconda3/envs/ye/python.exe",
  "conda_env": "ye",
  "carla_root": "C:/Users/ave/Desktop",
  "carla_port": 2000,
  "daily_hours": 5,
  "artifact_dir": null
}
```
그다음 `conda activate ye` → `python tools\preflight.py --env` → `start "" "C:\Users\ave\Desktop\CarlaUE4.exe" -RenderOffScreen`.

전날 학습을 이어서 하려면, 전날 zip을 받아서 `student\experiments\` 아래에 푼 뒤 재개한다. 같은 `lab` 실험 폴더에 이어서 기록된다.
```
cd student
tar -x -f "<받은 zip 경로>" -C experiments
python train_rl.py --resume experiments\<ID> --max-hours <H>
```

### 6.5 로컬 PC에서 받아 기록하기

1. zip과 `.sha256.txt`를 받는다. PowerShell `(Get-FileHash <zip>).Hash`가 `.sha256.txt`의 값과 같은지 확인한다 (대소문자는 무시).
2. `Expand-Archive <zip> -DestinationPath "Final Project/student/experiments"`로 푼다. 이미 같은 ID의 폴더가 있으면 덮어쓰지 말고 먼저 확인한다.
3. `git add "Final Project/student/experiments/<ID>"`로 추가한다. `checkpoints/`와 `train.log`는 `.gitignore`가 자동으로 뺀다.
   그다음 `EXPERIMENTS.md`·`handoff.md`를 갱신하고 commit·push한다.
4. zip 원본은 로컬의 산출물 보관 폴더에 둔다. 체크포인트를 보관하는 사본이다.

## 7. Claude Remote Control

조사 기준: https://code.claude.com/docs/en/remote-control.md (2026-12-10 확인). 로컬 VS Code 확장 v2.1.339 (VS Code 지원 최소 v2.1.79).

### 할 수 있는 것
- 실행 중인 로컬 Claude Code 세션을 claude.ai/code나 Claude 모바일 앱에서 이어서 조작한다. 실행·파일 접근은 계속 그 PC에서 일어난다.
- 켜는 방법: VS Code 프롬프트에서 `/remote-control` (또는 `/rc`). 터미널은 `claude --remote-control` 또는 서버 모드 `claude remote-control`.
- 항상 켜기: `/config` → "Enable Remote Control for all sessions" (사용자 설정 `remoteControlAtStartup`). 프로젝트 설정으로는 켤 수 없고 끄기만 가능.

### 제약
- **로컬 `claude` 프로세스가 계속 실행 중이어야 한다.** VS Code·터미널을 닫거나 PC가 꺼지면 세션이 오프라인이 된다. 절전·네트워크 단절 후에는 자동 재연결을 시도한다(서버 모드는 약 10분 단절 시 종료).
- claude.ai 로그인(Pro/Max/Team/Enterprise) 필요. API 키 불가. Team/Enterprise는 조직 관리자가 허용해야 한다.
- **세션을 PC A에서 PC B로 옮기는 기능은 문서화되어 있지 않다.** 세션 기록은 각 PC의 `~/.claude/projects/`에만 있다. 즉 Remote Control은 "다른 기기에서 그 PC의 세션을 원격 조작"하는 기능이지, 세션을 다른 PC로 이전하는 기능이 아니다.
- 재접속: 같은 PC에서 `claude --continue` / `claude --resume`로 세션을 다시 연 뒤 `/remote-control`. 서버 모드는 `claude remote-control --continue`(약 4시간 내).

### 보안
- 외부로 나가는 HTTPS만 사용하고 들어오는 포트를 열지 않는다. 연결 중 대화 기록은 Anthropic 서버에도 저장된다.
- 원격에서 조작하는 동안 그 PC의 사용자 권한으로 명령이 실행된다.

### 권장 운용
- **로컬 PC**: 필요할 때 VS Code에서 `/remote-control`. 장시간 원격 조작이 필요하면 전용 터미널에서 `claude remote-control`을 띄우고 절전을 끈다. "모든 세션 자동 활성화"는 편하지만 원격 노출 시간이 길어지므로 선택 사항.
- **연구실 PC**: 연구실 규정(원격 접속·외부 서비스 사용 허용 여부, 공용 PC 여부)을 먼저 확인한다. 허용되는 경우에도 자리에 있을 때만 `/remote-control`을 켜고, 퇴실 전 끈다. 공용 PC라면 `claude auth logout`. 자동 실행(시작 프로그램·서비스 등록)은 하지 않는다.
- 연결이 끊겨도 작업은 `handoff.md`로 이어진다: 어느 PC에서든 새 세션 → `/session-start`.
