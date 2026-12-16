from pathlib import Path
import nbformat as nf
p=Path(__file__).parent/'restart_v1_seed42_20261105/notebooks/90_results.ipynb'
n=nf.read(p,4)
assert not any('task-timing' in c.metadata.get('tags',[]) for c in n.cells)
n.cells.append(nf.v4.new_markdown_cell('## 실제 작업 경과 시간과 병렬 실행 비용\n학습 시간 합계와 실제 시계 경과 시간을 구분합니다. 두 모델을 함께 실행한 구간이 있어 합계가 경과 시간보다 클 수 있습니다. 기존 MLP·GRU 학습 비용은 이번 새 학습 합계에 넣지 않습니다. 여기서 기록하는 시간은 결과·곡선 작성까지이며 뒤의95번은 짧은 파일 감사만 합니다.'))
c=nf.v4.new_code_cell('''if complete:
    from datetime import datetime,timezone,timedelta
    start=datetime(2026,11,5,10,24,41,tzinfo=timezone.utc)
    end=datetime.now(timezone.utc)
    fresh_names=['simplernn','lstm','bilstm','cnn1d','tcn']
    fit_sum=sum(r['fit_seconds_this_task'] for r in rows)
    logs=[read_json(p) for p in (RUN_ROOT/'logs').glob('*_execution.json')]
    new_logs=[x for x in logs if any(Path(x['source_notebook']).name.endswith('_train_'+name+'.ipynb') for name in fresh_names)]
    timing={'task_start_utc':start.isoformat(),'results_and_curves_completed_utc':end.isoformat(),
            'results_and_curves_completed_kst':end.astimezone(timezone(timedelta(hours=9))).isoformat(),
            'elapsed_seconds_to_results':(end-start).total_seconds(),
            'new_fit_runs':5,'audited_reuse_results':2,'new_fit_seconds_sum':fit_sum,
            'new_training_notebooks_seconds_sum':sum(x['wall_seconds'] for x in new_logs),
            'target_kst':'2026-11-05T20:40:00+09:00','target_was_hard_stop':False,
            'completed_before_target':end<datetime(2026,11,5,11,40,tzinfo=timezone.utc),
            'max_concurrent_training_or_reload_workloads':2,
            'note':'Sums overlap in real time; CPU load includes concurrent work. Original MLP/GRU p10 fits are historical, not charged as new fits.'}
    (RUN_ROOT/'task_timing.json').write_text(json.dumps(timing,ensure_ascii=False,indent=2),encoding='utf-8')
    with (RUN_ROOT/'RESULTS.md').open('a',encoding='utf-8') as f:
        f.write('\\n## 이번 작업 실제 경과와 계산 비용\\n\\n')
        f.write(f"결과·곡선 완료: {timing['results_and_curves_completed_kst']}. 요청 이후 약{timing['elapsed_seconds_to_results']/60:.2f}분. 새5종 fit 합계는{fit_sum/60:.2f}분이며 두 작업이 겹치는 구간이 있어 실제 시계 경과 시간과 다릅니다. 원본 MLP·GRU p10 fit은 새 학습 비용에 포함하지 않습니다.\\n")
        f.write('\\n각 새 학습의 시간에는 동시 작업 부하가 포함됩니다. 단독 실행 속도 비교로 해석하지 않습니다. RSS는0.2초 샘플링값이며 순간 최고점/GPU 메모리가 아닙니다.\\n')
        f.write('\\n일부 복사 템플릿의 오래된 설명 문구와 실제 실행 범위의 구분은 source/METADATA_NOTES.md에 기록했습니다. 실제 실행은 seed42만이며 추가 시드·비용 전용 학습이 없습니다.\\n')
    print('완료 KST:',timing['results_and_curves_completed_kst'])
    print('실제 경과 분:',round(timing['elapsed_seconds_to_results']/60,2),'새 fit 합계 분:',round(fit_sum/60,2))
    print('20:40 이전 완료:',timing['completed_before_target'])
''')
c.metadata['tags']=['task-timing'];n.cells.append(c)
nf.validate(n);nf.write(n,p)
