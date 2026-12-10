# 실행 범위 메타데이터 주석

이번 실제 범위는 `comparison_config.json`의 seeds=[42], status=authorized_seed42_baseline_only와 최신 사용자 지시를 따른다. 각 실행 summary.seed도42이며 다른 시드/비용 전용 학습은 없다.

검증한 핵심 실행 코드를 유지하기 위해 기존 준비 노트북을 복사했다. 일부 설정 셀 주석의 허용 시드42·2026·3407/cost 예시와 summary.purpose의 'three-seed development comparison' 문구는 이전 준비 템플릿의 설명이다. 실제 이번 실행 횟수나 승인 범위를 나타내지 않는다. 코드의 CFG.seeds=[42] 검사와 실행된 PHASE='comparison', 실제 모델별 summary/log가 근거다. 실행 중 모델 노트북을 수정하거나 과거 출력/해시를 덮어쓰지 않았다.

00_model_readiness 실행 도중 실행 도구의 source_commit 하드코딩을 config 읽기로 정정했다. 따라서 이 사전 검사 로그의 source_commit은 이전 준비 커밋 df13...이며, 검사 노트북의 실제 출력·실제 config는 새로 읽은 ffce1f3f650f4384f785c8b89570408c34a9e802다. 이후 모든 학습·감사 로그는 config의 커밋을 기록한다. 핵심 모델/입력/평가 조건은 이 도구 메타데이터 수정으로 달라지지 않는다.

원래 MLP·GRU p10 실행과 이번 p5 최초 종료 재생을 구분한다. 원본 전체 fit 시간·RSS는 원본 범위 그대로이며 p5 시점만의 새 실측값으로 바꾸지 않는다. 이번 재사용 감사는 별도의 검증 비용이며 학습 비용이 아니다.
