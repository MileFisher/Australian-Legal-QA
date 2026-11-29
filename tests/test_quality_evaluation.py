import copy
import pytest
from quality_evaluation import blinded_request, validate_judgment, aggregate, manual_comparison


@pytest.fixture
def record():
    return dict(id='opaque',system='M3-B',cohort='reproduced',split='test',question_id=84,
        question='Was it approved?',reference='No.',answer='It was approved.',
        original_source='It was not approved.',actual_context='It was not approved.',lexical={})


@pytest.fixture
def judgment():
    return dict(assessable=True,essential_facts=[dict(fact='Not approved',covered=False,
        source_quote='not approved')], claims=[dict(answer_quote='It was approved.',support='contradicted',
        context_quote='not approved')],evidence_sufficient=True,rationale='The answer reverses the outcome.')


def test_blinding_excludes_model_scores_and_reference_metadata(record):
    payload=blinded_request(record)
    assert set(payload)=={'id','rubric','data'}
    assert set(payload['data'])=={'question','reference','answer','original_source','actual_context'}
    assert 'M3-B' not in str(payload)


def test_negation_and_sufficient_evidence_are_independent(record,judgment):
    result=validate_judgment(judgment,record)
    assert result==dict(completeness=0,complete=False,faithfulness=0,evidence_sufficiency=True)


def test_supported_claim_requires_actual_context_quote(record,judgment):
    judgment['claims'][0].update(support='supported',context_quote='It was approved.')
    with pytest.raises(ValueError,match='actual context'):validate_judgment(judgment,record)


def test_nonrag_and_empty_claim_denominators(record,judgment):
    judgment['claims']=[]
    assert validate_judgment(judgment,record)['faithfulness'] is None
    record['actual_context']=None
    with pytest.raises(ValueError,match='not applicable'):validate_judgment(judgment,record)
    judgment.update(claims=None,evidence_sufficient=None)
    assert validate_judgment(judgment,record)['evidence_sufficiency'] is None


def test_missing_is_not_zero_and_cohorts_stay_separate(record,judgment):
    other=copy.deepcopy(record);other.update(id='other',cohort='historical')
    record['judged']=validate_judgment(judgment,record)
    summaries=aggregate([record,other])
    assert summaries[0]['judged_completeness'] is None
    assert summaries[1]['judged_completeness']==0
    assert summaries[1]['judged_completeness_n']==1


def test_manual_disagreement_and_duplicate_rejected(record,judgment):
    record['judged']=validate_judgment(judgment,record)
    manual=copy.deepcopy(judgment);manual['essential_facts'][0]['covered']=True
    entry=dict(id=record['id'],reviewer='Independent reviewer',judgment=manual)
    result=manual_comparison([record],[entry])
    assert result['compared']==1 and result['exact_record_agreement']==0
    assert result['disagreements'][0]['differences']['completeness']=={'manual':1,'judge':0}
    with pytest.raises(ValueError,match='Duplicate'):manual_comparison([record],[entry,entry])


def test_quality_report_rejects_tampered_summary_and_missing_answers(tmp_path,record,monkeypatch):
    import json
    import quality_evaluation as module
    from corpus import file_hash
    monkeypatch.setattr(module,'inventory',lambda:([record],{}))
    path=tmp_path/'scores.jsonl'
    path.write_text(json.dumps(record)+'\n',encoding='utf-8')
    report=dict(sources={},semantic={'status':'Not evaluated'},scores_sha256=file_hash(path),summaries=aggregate([record]))
    target=tmp_path/'results.json'
    target.write_text(json.dumps(report),encoding='utf-8')
    module.load_quality(tmp_path)
    report['summaries'][0]['predictions']=100
    target.write_text(json.dumps(report),encoding='utf-8')
    with pytest.raises(ValueError,match='summary'):module.load_quality(tmp_path)
    path.write_text('',encoding='utf-8')
    report.update(scores_sha256=file_hash(path),summaries=[])
    target.write_text(json.dumps(report),encoding='utf-8')
    with pytest.raises(ValueError,match='coverage'):module.load_quality(tmp_path)


def test_judge_adapter_records_only_valid_structured_outputs(tmp_path,record,judgment,monkeypatch):
    import json
    from types import SimpleNamespace
    from scripts import evaluate_answer_quality as runner
    monkeypatch.setattr(runner,'inventory',lambda:([record],{}))
    config=tmp_path/'judge.json'
    config.write_text(json.dumps(dict(model='test-evaluator',revision='fixture',temperature=0,seed=42,command=['fixture'])))
    def adapter(command,**kwargs):
        payload=json.loads(kwargs['input'])
        assert payload['evaluator']['model']=='test-evaluator'
        assert 'system' not in payload['data']
        return SimpleNamespace(stdout=json.dumps(judgment))
    monkeypatch.setattr(runner.subprocess,'run',adapter)
    args=SimpleNamespace(output=tmp_path/'run',encoder=None,semantic_from=None,judge_config=config,manual=None)
    runner.run(args)
    report=json.loads((args.output/'results.json').read_text())
    assert report['judge']['status']=='complete'
    assert report['summaries'][0]['judged_faithfulness']==0
    assert report['manual_validation']['exact_record_agreement'] is None
