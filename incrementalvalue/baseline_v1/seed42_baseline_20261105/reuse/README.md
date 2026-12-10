# MLP·GRU 기존 공식 실행의 재사용 감사

이번 사용자 요청은 seed42 단일 기본 비교이며, 설정과 저장 모델이 일치할 때만 기존 MLP·GRU 결과를 재사용하도록 명시했다. 기존 관찰의 가중치를 이어 학습하지 않는다. 과거 3회 비교 준비에서 새 초기화를 원칙으로 둔 기록과 달리 이번 단일 비교에 한해 사용자가 허용한 **기록 재생**이다.

- `../notebooks/80_reuse_mlp_gru_audit.ipynb`: 입력 잠금·공식 유효 시도·환경·학습 조건·첫p5 종료 재생·저장 최고점 일치·별도 프로세스 전체 검증 예측·새 기본 모델 정의 동등성 감사 원문이다.
- `../notebooks/81_checkpoint_epoch_evidence.ipynb`: `.keras` 안의 실제 Adam step으로 저장 epoch를 추가 확인한다. MLP5,628=1,876×3, GRU9,380=1,876×5다. optimizer 업데이트는 하지 않는다.
- `reuse_summary.json`: 감사가 모두 통과한 경우에만 생성되는 최종 재사용 판정이다. 출력에는 실제 고객 행이나 고객별 예측을 저장하지 않는다.
- `{model}_p5_replayed_history.json`: 기존p10 history를 첫p5 종료까지 잘라 보존한 기록이다. MLP는8epoch 중 최고3, GRU는10epoch 중 최고5다. 원래 실행은 각각13/15epochs였다.
- `{model}_fresh_reload_audit.json`: 기존 저장 모델을 별도 Python 프로세스에서 읽어40,008명 예측·저장 예측·독립 동점 정렬/효과와 비교한 실제 실행 결과다. 새 정의 초기 해시/파라미터, 저장 가중치 이식 후 전체 예측 및 첫 학습 배치의 관측 손실·gradient 동등성도 확인한다.
- `checkpoint_step_evidence.json`: 저장 파일 epoch 추가 증거다.

원본은 `C:/Users/human-09/Documents/ChatGPT/DL/.local/restart_v1_full_20261105/runs/observation/{mlp,gru}`에 그대로 둔다. 무효 MLP 시도001은 사용하지 않으며 공식 MLP002와 GRU001만 연결한다.

원래 MLP 실행의 runtime은 시퀀스 배치 mmap 개선 이전 파일 해시다. MLP는 시퀀스를 입력하지 않으므로 해당 변경의 영향을 받지 않는다. static 배열 슬라이스와 셔플 정책은 같다. GRU의 현재 로더는 공식 관찰 로더와 파일 해시가 같다. 새 모델 정의에서 추가한0패딩 입력 마스크는 실제 입력에서 항등 연산이며 가중치·출력·관측 손실·gradient 동등성으로 확인한다.

시간은 원래 기록의 p5 prefix epoch 시간 합계이며 **새 p5 fit 시간 실측으로 표현하지 않는다**. 메모리도 원래p10 전체 실행의 샘플링 RSS이며 p5만의 별도 peak로 바꾸어 표현하지 않는다. 새 감사 실행 시간은 logs 및 fresh audit에 별도로 남긴다. 현재 판단은 단일 시드 기본 비교용이며 반복 성능·우승 선정·최종 테스트 결과가 아니다.
