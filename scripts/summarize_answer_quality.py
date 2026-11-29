"""Publish aggregate semantic results and seven-case score comparisons, without QA text."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from quality_evaluation import OUTPUT, ROOT, CASES, load_quality


def main():
    report=load_quality()
    rows=[json.loads(s) for s in (OUTPUT/'scores.jsonl').read_text(encoding='utf-8').splitlines()]
    frame=pd.DataFrame(report['summaries'])
    export={k:report[k] for k in ('sources','code_sha256','rubric_sha256','scores_sha256','summaries','manual_validation','judge')}
    encoder=Path(report['semantic']['model'])
    identifier=encoder.parent.parent.name.removeprefix('models--').replace('--','/')
    export['semantic']={**report['semantic'],'model':identifier,'revision':encoder.name}
    export['paired_semantic']={}
    for split in ('validation','test'):
        selected=[r for r in rows if r['split']==split and r['cohort']=='reproduced']
        a={r['question_id']:r['semantic']['f1'] for r in selected if r['system']=='M3-A'}
        b={r['question_id']:r['semantic']['f1'] for r in selected if r['system']=='M3-B'}
        if a.keys()!=b.keys():raise ValueError('Unpaired semantic scores')
        delta=np.array([b[i]-a[i] for i in sorted(a)])
        rng=np.random.default_rng(42)
        boot=delta[rng.integers(len(delta),size=(2000,len(delta)))].mean(axis=1)
        export['paired_semantic'][split]=dict(n=len(delta),mean=float(delta.mean()),
            ci95=np.quantile(boot,[.025,.975]).tolist(),seed=42,resamples=2000,
            improved=int((delta>1e-10).sum()),worsened=int((delta< -1e-10).sum()),unchanged=int((abs(delta)<=1e-10).sum()))
        subset=frame[(frame.cohort=='reproduced')&(frame.split==split)].set_index('system')
        ax=subset[['semantic_precision','semantic_recall','semantic_f1']].plot.bar(figsize=(11,5),rot=30)
        ax.set_title(f"{split.title()} BERTScore · {identifier}, layer {report['semantic']['layers']}")
        ax.set_ylabel('Mean score (not accuracy)')
        plt.tight_layout()
        plt.savefig(ROOT/f'docs/figures/quality_{split}_semantic.png',dpi=140)
        plt.close()
    (ROOT/'docs/answer_quality_summary.json').write_text(json.dumps(export,indent=2)+'\n',encoding='utf-8')
    frame.to_csv(ROOT/'docs/answer_quality_summary.csv',index=False)
    case_rows=[dict(cohort=r['cohort'],system=r['system'],question_id=r['question_id'],**r['semantic'])
               for r in rows if r['split']=='test' and r['question_id'] in CASES]
    pd.DataFrame(case_rows).to_csv(ROOT/'docs/answer_quality_cases.csv',index=False)
    print(json.dumps(export['paired_semantic'],indent=2))


if __name__=='__main__':main()
