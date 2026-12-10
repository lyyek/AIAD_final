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
| (아직 없음) | | | | | | | |

## 비교 요약 (보고서용)

베이스라인 대비 효과가 확인된 변경만 여기에 정리한다 (같은 평가 조건, 3회 평균).

| 변경 | 베이스라인 ID | 실험 ID | DS 변화 | 학습 곡선 / 기타 근거 |
|---|---|---|---|---|
| | | | | |
