# LiftPoint 실행·데이터·모델 준비

루트 README의 Python 3.12 설치와 환경변수 두 개를 설정한 뒤 `python -m streamlit run streamlit_app.py`를 실행합니다. TensorFlow/Keras 및 scikit-learn 버전은 루트 requirements.txt에 고정돼 있습니다.

기존 공개 `private_artifacts/liftpoint-v1.zip`(8,093,025 bytes)의 SHA-256은 `0667d1c8025c745f66713171faf121e3b905c4f69a9febe119ff6d1de02ffc62`입니다. ZIP 안의 manifest와 각 항목 해시를 프로그램이 검사하고 작업 폴더 밖 임시 캐시에 풀어 읽습니다. `LIFTPOINT_CACHE_ROOT`로 캐시 위치를, `LIFTPOINT_RECORD_DIR`로 환경 재현 기록 위치를 지정할 수 있습니다. 개발자 PC의 절대경로가 앱 실행에 필요하지 않습니다.

기본 재생은 저장 예측·선정·집계를 사용하고 모델 라이브러리를 불필요하게 로드하지 않습니다. 현재 환경의 실제 추론을 사용하려면 같은 두 환경변수 설정 뒤 다음을 별도로 실행합니다. 이 명령은 기존 고정 모델의 출력과 선정 고객 일치를 검사하며 fit·성능 재평가·bootstrap을 하지 않습니다.

```powershell
.\.venv\Scripts\python.exe verify_reproduction.py --model all
```

환경·번들·코드·커밋 지문에 일치하는 모델만 실제 추론이 활성화됩니다. 다른 PC나 이전 배포의 PASS를 복사해 쓰지 않습니다. Secrets 예시의 토큰과 커밋 자리표시는 로컬 재생의 필수 설정이 아닙니다. 앱 배포를 새로 설정하는 작업은 이번 정리 범위가 아닙니다.

번들에는 고정 MLP와 LR 두 분류기, 40,008명×91개 테스트 입력, 익명 ID·원단위 표시 요약·기준 예측·기존 집계가 있습니다. 실제 발송/정답 배열, 전체 원자료·학습/검증 배열·시퀀스는 없습니다. 과거 테스트의 사후 시연으로 새 고객의 캠페인 효과를 검증하지 않습니다.

원자료의 제공 안내는 [ODS X5 RetailHero](https://ods.ai/competitions/x5-retailhero-uplift-modeling/data)이며 프로젝트가 사용한 배포 사본은 [retailhero-uplift 데이터 카드](https://huggingface.co/datasets/pytorch-lifestream/retailhero-uplift)입니다. 정확한 원자료 이용·재배포 허용 조항은 확인되지 않았고 새 라이선스를 부여하지 않습니다. 이번에는 기존 공개 번들을 그대로 유지하고 추가 고객 자료·모델을 게시하지 않았습니다.

[실험 근거](EXPERIMENTS.md)는 Notebook·코드·설정·집계·곡선입니다. 전체 학습 재현용 입력과 전처리 상태는 별도 확보 대상이며 공개 번들로 7종 학습을 모두 재현할 수 있다고 주장하지 않습니다. 기존 main은 앱 배포용으로 보존합니다.
