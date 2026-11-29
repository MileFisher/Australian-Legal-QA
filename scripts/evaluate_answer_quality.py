"""Score saved answers; export blind judge requests or invoke a configured local adapter."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from datetime import datetime, timezone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from config import ROOT
from corpus import file_hash
from quality_evaluation import (OUTPUT, CASES, RUBRIC, inventory, digest, blinded_request,
                                validate_judgment, manual_comparison, aggregate)


def run(args):
    rows, sources = inventory()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(sources=sources, rubric_sha256=digest(RUBRIC), created_at=datetime.now(timezone.utc).isoformat(),
                    code_sha256={p:file_hash(ROOT/p) for p in ('quality_evaluation.py', 'scripts/evaluate_answer_quality.py')})
    requests = [blinded_request(r) for r in rows]
    random.Random(42).shuffle(requests)
    write = lambda path, value: (args.output/path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    (args.output/'requests.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in requests), encoding='utf-8')
    sample = [r for r in rows if r['split']=='test' and r['question_id'] in CASES]
    validation_ids=set(random.Random(42).sample(range(146),10))
    sample += [r for r in rows if r['split']=='validation' and r['question_id'] in validation_ids]
    random.Random(42).shuffle(sample)
    write('manual_sample.json', [dict(**blinded_request(r), reviewer=None, judgment=None) for r in sample])
    semantic = dict(status='Not evaluated', reason='No local encoder specified')
    if args.semantic_from:
        previous=json.loads((args.semantic_from/'results.json').read_text(encoding='utf-8'))
        if (previous['sources'] != sources or previous['semantic']['status'] != 'complete'
                or file_hash(args.semantic_from/'scores.jsonl') != previous['scores_sha256']):
            raise ValueError('Cached semantic evaluation provenance mismatch')
        cached=[json.loads(s) for s in (args.semantic_from/'scores.jsonl').read_text(encoding='utf-8').splitlines()]
        by_id={r['id']:r for r in cached}
        if len(by_id)!=len(cached) or set(by_id)!={r['id'] for r in rows}:
            raise ValueError('Cached semantic prediction IDs differ')
        for row in rows:
            old=by_id[row['id']]
            if any(old.get(k)!=v for k,v in row.items()):
                raise ValueError('Cached prediction differs')
            scores=old['semantic']
            if set(scores)!={'precision','recall','f1'} or not all(type(v) in (int,float) and np.isfinite(v) for v in scores.values()):
                raise ValueError('Invalid cached semantic scores')
            row['semantic']=scores
        semantic=previous['semantic']
        manifest['semantic_reused_from_sha256']=previous['scores_sha256']
    elif args.encoder:
        try:
            os.environ['HF_HUB_OFFLINE']='1'
            from bert_score import BERTScorer
            import torch
            torch.set_num_threads(4)
            encoder = args.encoder.resolve()
            if not encoder.is_dir():
                raise ValueError('Encoder must be an existing local snapshot')
            scorer = BERTScorer(model_type=str(encoder), num_layers=args.layers, idf=False,
                rescale_with_baseline=False, device='cpu', batch_size=16, use_fast_tokenizer=True)
            # Reject hidden truncation rather than silently score only a prefix.
            for row in rows:
                for key in ('answer', 'reference'):
                    if len(scorer._tokenizer.encode(row[key])) > scorer._model.config.max_position_embeddings:
                        raise ValueError('Encoder length exceeded; no truncated semantic scores published')
            p,r,f = scorer.score([x['answer'] for x in rows], [x['reference'] for x in rows])
            values = list(zip(p.tolist(),r.tolist(),f.tolist()))
            if not all(np.isfinite(v).all() for v in values):
                raise ValueError('Nonfinite BERTScore')
            for row, value in zip(rows, values):
                row['semantic']=dict(zip(('precision','recall','f1'), value))
            semantic=dict(status='complete', model=str(encoder), layers=args.layers, idf=False,
                rescale_with_baseline=False, fast_tokenizer=True, device='cpu', batch_size=16,
                bert_score_version=importlib.metadata.version('bert-score'), transformers_version=importlib.metadata.version('transformers'),
                encoder_files={p.name:file_hash(p) for p in encoder.iterdir() if p.is_file()})
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            semantic=dict(status='Not evaluated', reason=str(error))
    judge = dict(status='Not evaluated', reason='No configured judge adapter', rubric_sha256=digest(RUBRIC))
    indexed={r['id']:r for r in rows}
    if args.judge_config:
        config=json.loads(args.judge_config.read_text(encoding='utf-8'))
        if (not config.get('model') or not config.get('revision') or not isinstance(config.get('command'),list)
                or not config['command'] or not all(isinstance(x,str) for x in config['command'])
                or config.get('temperature')!=0 or type(config.get('seed')) is not int):
            raise ValueError('Judge config requires model, revision, command list, temperature=0 and integer seed')
        judge=dict(status='complete', configuration=config, rubric_sha256=digest(RUBRIC), failures=[])
        with (args.output/'judge_responses.jsonl').open('w',encoding='utf-8') as stream:
            for request in requests:
                try:
                    payload=dict(**request,evaluator={k:config[k] for k in ('model','revision','temperature','seed')})
                    completed=subprocess.run(config['command'], input=json.dumps(payload), text=True,
                        encoding='utf-8', capture_output=True, timeout=config.get('timeout_seconds',120), check=True)
                    value=json.loads(completed.stdout)
                    indexed[request['id']]['judged']=validate_judgment(value,indexed[request['id']])
                    stream.write(json.dumps(dict(id=request['id'], judgment=value))+'\n');stream.flush()
                except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError) as error:
                    judge['failures'].append(dict(id=request['id'], error=type(error).__name__))
        if judge['failures']:judge['status']='partial'
    annotations=json.loads(args.manual.read_text(encoding='utf-8')) if args.manual else []
    comparison=manual_comparison(rows,annotations)
    if args.manual:
        manifest['manual_annotation_sha256']=file_hash(args.manual)
    (args.output/'scores.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    report=dict(**manifest, semantic=semantic, judge=judge, manual_validation=comparison,
        scores_sha256=file_hash(args.output/'scores.jsonl'), summaries=aggregate(rows),
        selection='M3-B retained from lexical validation. No revised strategy selection without independently reviewed validation judgments.')
    validation=[s for s in report['summaries'] if s['cohort']=='reproduced' and s['split']=='validation']
    if len(validation)==10 and all(s['semantic_f1_n']==146 for s in validation):
        best=max(s['semantic_f1'] for s in validation)
        report['semantic_validation_leaders']=[s['system'] for s in validation if s['semantic_f1']==best]
        report['selection'] += ' Semantic validation leader(s): ' + ', '.join(report['semantic_validation_leaders']) + '.'
    write('results.json',report)
    print(json.dumps(dict(records=len(rows),semantic=semantic['status'],judge=judge['status'],manual_comparisons=comparison['compared'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--encoder',type=Path)
    parser.add_argument('--semantic-from',type=Path,help='Reuse verified semantic scores for identical saved predictions')
    parser.add_argument('--layers',type=int,default=6)
    parser.add_argument('--judge-config',type=Path)
    parser.add_argument('--manual',type=Path)
    run(parser.parse_args())
