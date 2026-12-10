# env/

PC별 Python 패키지 기록. 환경을 만들거나 패키지를 바꾼 뒤 갱신해 커밋한다.

```bash
pip freeze > "Final Project/env/freeze_<machine_id>.txt"     # machine_id = local | lab
```

두 PC의 파일을 비교해 버전 차이를 확인한다. 기준 버전은 `student/requirements.txt` (Python 3.12, CARLA 0.9.16).
설치 절차는 `docs/multi_pc_workflow.md` §2.
