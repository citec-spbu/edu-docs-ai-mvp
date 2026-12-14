from pathlib import Path
from uuid import uuid4

import pytest

from worker.validation.semantic_theory_practice import evaluate_theory_practice
from worker.validation.validator import Document, ValidationError, load_rules, run_validation


def row(topic, activity, number, section='2.2. Структура и содержание учебных занятий', table=4):
    return {'topic': topic, 'activity': activity,
            'source_ref': {'file': 'RPD.docx', 'section': section, 'table': table, 'row': number}}


def lecture(topic, number, **kwargs):
    return row(topic, 'лекции', number, **kwargs)


def practice(topic, number, **kwargs):
    return row(topic, 'практические занятия', number, **kwargs)


def reply(coverage='covered', ids=('T001',)):
    def evaluator(payload, config):
        return {'results': [{'practice_id': item['id'], 'coverage': coverage,
                             'required_theory_ids': list(ids)} for item in payload['practical_lessons']]}
    return evaluator


def evaluate(rows, evaluator=None, config=None, **kwargs):
    return evaluate_theory_practice(document_label='RPD.docx', course_content=rows,
                                    llm_config=config or {}, evaluator=evaluator or reply(), **kwargs)


def codes(findings):
    assert all(f['status'] == 'needs_review' for f in findings)
    return [f['code'] for f in findings]


def test_covered_earlier_silent_and_order_not_input_order():
    checks, findings, summary = evaluate([practice('Задачи', 3), lecture('Теория', 2)])
    assert (checks, findings) == (1, [])
    assert summary['verdicts'] == {'covered': 1, 'covered_self_sufficient': 0,
                                  'missing': 0, 'unclear': 0, 'later': 0}


def test_later_code_not_model_and_provenance():
    count, findings, summary = evaluate([practice('Задачи', 2), lecture('Теория', 4)])
    assert count == 1 and codes(findings) == ['theory_later']
    assert 'Теория' in findings[0]['message']
    assert [ref['row'] for ref in findings[0]['evidence']['source_refs']] == [2, 4]
    assert findings[0]['evidence']['later_theory_ids'] == ['T001']


def test_missing_partial_and_unclear():
    rows = [lecture('Теория', 2), practice('Задачи', 3)]
    assert codes(evaluate(rows, reply('missing'))[1]) == ['theory_missing']
    assert codes(evaluate(rows, reply('unclear'))[1]) == ['unclear']


@pytest.mark.parametrize('activity', ['практические занятия', 'лабораторные работы', 'семинарские занятия', 'практикум'])
def test_practicum_no_lectures_is_sent_to_model(activity):
    seen = []
    def model(payload, config):
        seen.append(payload)
        return reply('covered', ())(payload, config)
    assert evaluate([row("Инструктаж", activity, 2)], model)[:2] == (1, [])
    assert seen[0]['lecture_topics'] == []
    assert codes(evaluate([row('Сложные задачи', activity, 2)], reply('missing', ()))[1]) == ['theory_missing']


def test_self_study_and_other_sections_ignored():
    def model(payload, config):
        assert len(payload['practical_lessons']) == 1
        assert len(payload['lecture_topics']) == 1
        assert not any('position' in item or 'source_ref' in item for item in payload['practical_lessons'] + payload['lecture_topics'])
        return reply()(payload, config)
    assert evaluate([lecture('Теория', 2), practice('Задачи', 3),
                     row('Задачи', 'самостоятельная работа', 4),
                     row('Тема', 'по методическим материалам', 5),
                     lecture("Другой раздел", 6, section="3.1")], model)[:2] == (1, [])


@pytest.mark.parametrize('sections,expected', [(('2.1', '2.2'), []), (('2.2', '2.1'), ['theory_later']), (('2.10', '2.2'), ['theory_later'])])
def test_section_numeric_prefix(sections, expected):
    assert codes(evaluate([lecture('Теория', 9, section=sections[0]), practice('Задачи', 2, section=sections[1])])[1]) == expected


def test_table_order_and_same_row():
    assert evaluate([lecture("Теория", 20, table=3), practice("Задачи", 2, table=4)])[:2] == (1, [])
    assert codes(evaluate([lecture('Теория', 2), practice('Задачи', 2)])[1]) == ['unclear']
    assert codes(evaluate([lecture('Теория', None), practice('Задачи', 2)])[1]) == ['unclear']


@pytest.mark.parametrize('reverse', [False, True])
def test_grouped_activity_blocks_one_card_and_missing_not_hidden(reverse):
    first, second = (practice, lecture) if reverse else (lecture, practice)
    rows = [first('A', 2), first('B', 3), second('C', 4), second('D', 5)]
    _, findings, summary = evaluate(rows)
    assert codes(findings) == ['unclear'] and findings[0]['evidence']['reason'] == 'chronology_grouped'
    assert codes(evaluate(rows, reply('missing', ()))[1]) == ['unclear', 'theory_missing', 'theory_missing']


def test_interleaved_rows_detect_later():
    rows = [lecture('A', 2), practice('B', 3), lecture('C', 4), practice('D', 5)]
    def model(payload, config):
        return {'results': [{'practice_id': p['id'], 'coverage': 'covered', 'required_theory_ids': ['T002']} for p in payload['practical_lessons']]}
    assert codes(evaluate(rows, model)[1]) == ['theory_later']


@pytest.mark.parametrize('count,expected_batches,omitted', [(20,[20],0),(21,[20,1],0),(60,[20,20,20],0),(75,[20,20,20],15)])
def test_hard_batch_and_request_limits(count, expected_batches, omitted):
    calls = []
    def model(payload, config):
        calls.append(len(payload['practical_lessons']))
        assert config['rate_limit_retries'] == config['semantic_retries'] == 0
        return reply('covered', ())(payload, config)
    checks, findings, summary = evaluate([practice(str(i), i+1) for i in range(count)], model,
                                {'max_practices_per_request': 100, 'max_requests_per_document': 100})
    assert checks == count and calls == expected_batches
    assert codes(findings) == (['unclear'] if omitted else [])
    if omitted:
        assert len(findings[0]['evidence']['unreviewed_practice_ids']) == omitted


@pytest.mark.parametrize('bad', [None, {}, {'results': []}, {'results':[{'practice_id':'P001','coverage':'covered','required_theory_ids':['T999']}]}, {'results':[{'practice_id':'P001','coverage':'covered','required_theory_ids':[{}]}]}, {'results':[{'practice_id':'P001','coverage':'ok','required_theory_ids':[]}]}, {'results':[{'practice_id':'P001','coverage':'covered','required_theory_ids':[]}]*2}])
def test_malformed_model_output_is_review_not_pass(bad):
    assert codes(evaluate([lecture('T', 1), practice('P', 2)], lambda *_: bad)[1]) == ['unclear']


def test_model_failure_no_retry_and_no_secret_in_findings():
    calls = []
    def broken(*args):
        calls.append(1)
        raise RuntimeError('secret-token')
    _, findings, summary = evaluate([practice(str(i), i+1) for i in range(41)], broken)
    assert len(calls) == 3 and len(findings) == 41
    assert 'secret-token' not in str(findings)


def test_empty_and_no_practice():
    assert codes(evaluate([])[1]) == ['unclear']
    checks, findings, summary = evaluate([lecture('T', 1)])
    assert (checks, findings) == (0, [])
    assert summary['practices'] == 0 and summary['lectures'] == 1


def test_manual_scope_and_auto_exclusion():
    docs = [Document({'meta':{'doc_type':'rpd'}, 'course_content':[practice('A',2)]}, 'one','one'),
            Document({'meta':{'doc_type':'rpd'}, 'course_content':[practice('B',2)]}, 'two','two'),
            Document({'meta':{'doc_type':'rpp'}}, 'three','three')]
    seen = []
    def model(payload, config):
        seen.extend(item['topic'] for item in payload['practical_lessons'])
        return reply('covered', ())(payload, config)
    config = load_rules()
    auto = run_validation(docs, config, phase='graph_validation', semantic_evaluator=model)
    assert all(r.rule_id != 'R-17' for r in auto.results)
    assert seen == []
    report = run_validation(docs, config, phase='graph_validation', rule_codes=['R-17'], document_ids=['two'], semantic_evaluator=model)
    assert seen == ['B'] and report.results[0].status == 'passed'
    for scope in ({}, {'document_ids':['one','two']}, {'document_ids':['three']}, {'document_ids':['missing']}, {'document_ids':['one'], 'competency_code':'A'}):
        with pytest.raises(ValidationError):
            run_validation(docs, config, phase='graph_validation', rule_codes=['R-17'], **scope)
    with pytest.raises(ValidationError):
        run_validation(docs, config, phase='graph_validation', rule_codes=['R-11','R-17'], document_ids=['one'])


def test_api_contract_manual_scope():
    from app.review_contract import CheckCreate
    from pydantic import ValidationError as ContractError
    version, document = uuid4(), uuid4()
    assert CheckCreate(version_id=version, rule_codes=['R-17'], document_ids=[document])
    for scope in ({'rule_codes':['R-17']}, {'rule_codes':['R-17','R-11'], 'document_ids':[document]}, {'rule_codes':['R-17'], 'document_ids':[document, uuid4()]}, {'rule_codes':['R-17'], 'competency_code':'A'}):
        with pytest.raises(ContractError):
            CheckCreate(version_id=version, **scope)


def test_real_rpd_projection_and_sources(monkeypatch):
    from app.domain import SnapshotV2
    from app.local_parser import parse_local_document
    from app.parser_adapter import to_snapshot
    from app.review_contract import CheckResult
    from app.review_projection import validator_result_for_contract
    from app.validation_bridge import project_snapshot_documents, run_local_check
    path = Path(__file__).resolve().parents[2] / 'tests' / 'originals' / 'РПД_матанализ1.docx'
    program_id, document_id = uuid4(), uuid4()
    parsed = parse_local_document('РПД/' + path.name, path.read_bytes(), program_id)
    snapshot, _ = to_snapshot(program_id, [{'document_id':document_id,'output':parsed}])
    snapshot = SnapshotV2.model_validate(snapshot)
    projected = project_snapshot_documents([{'document_id':str(document_id),'parsed':parsed}], snapshot)
    def fake(self, payload, config):
        assert len(payload['lecture_topics']) == 4
        assert len(payload['practical_lessons']) == 4
        return {'results':[{'practice_id':p['id'], 'coverage':'covered', 'required_theory_ids':['T004']} for p in payload['practical_lessons']]}
    monkeypatch.setattr('app.validation_bridge._ValidationBudget.semantic', fake)
    result = run_local_check(projected, snapshot, uuid4(), rule_codes=['R-17'], document_ids=[str(document_id)])
    assert result['coverage'][0]['status'] == 'needs_review'
    assert len(result['issues']) == 3 and all(i['type'] == 'theory_later' and len(i['source_ref_ids']) == 2 for i in result['issues'])
    assert result['ruleset']['required_rules'] == []
    CheckResult.model_validate(validator_result_for_contract(result))


def test_duplicate_document_id_is_rejected_before_model_call():
    doc = Document({'meta':{'doc_type':'rpd'}, 'course_content':[practice('A',2)]}, 'one','one')
    with pytest.raises(ValidationError):
        run_validation([doc, doc], phase='graph_validation', rule_codes=['R-17'], document_ids=['one'])


def test_incomplete_lecture_name_is_not_definite_missing():
    assert codes(evaluate([lecture('', 2), practice('P', 3)], reply('missing', ()))[1]) == ['unclear']


def test_code_ignores_model_order_even_if_returned():
    def model(payload, config):
        result = reply()(payload, config)
        result['results'][0]['order'] = 'later'
        return result
    assert evaluate([lecture("T", 2), practice("P", 3)], model)[:2] == (1, [])


def test_summary_counts_verdicts_and_kinds():
    rows = [lecture('Основа', 2), practice('Задачи', 4), lecture('Продолжение', 6), practice('Семинар', 8)]
    def model(payload, config):
        entries = []
        for lesson in payload['practical_lessons']:
            if lesson['topic'] == 'Задачи':
                entries.append({'practice_id': lesson['id'], 'required_theory_ids': ['T001'], 'coverage': 'covered'})
            else:
                entries.append({'practice_id': lesson['id'], 'required_theory_ids': [], 'coverage': 'covered'})
        return {'results': entries}
    count, findings, summary = evaluate(rows, model)
    assert (count, findings) == (2, [])
    assert summary['lectures'] == 2 and summary['practices'] == 2
    assert summary['grouped_chronology'] is False
    assert summary['verdicts']['covered'] == 2
    assert summary['verdicts']['covered_self_sufficient'] == 1
    assert summary['model_available'] is True


def test_handler_reason_explains_what_was_checked():
    docs = [Document({'meta': {'doc_type': 'rpd', 'file_name': 'RPD.docx'},
                      'disciplines': [{'name': 'Дис'}],
                      'course_content': [lecture('Основа', 2), practice('Задачи', 4)]}, 'RPD.docx', 'doc-1')]
    config = load_rules()
    config['rules'] = [rule for rule in config['rules'] if rule['id'] == 'R-17']
    report = run_validation(docs, config, phase='graph_validation', rule_codes=['R-17'],
                            document_ids=['doc-1'],
                            semantic_evaluator=lambda p, c: {
                                'results': [{'practice_id': 'P001',
                                             'required_theory_ids': ['T001'],
                                             'coverage': 'covered'}]})
    result, = report.results
    assert 'Проверено 1 практическое занятие в «RPD.docx»' in result.reason
    assert 'с необходимой теорией раньше по документу' in result.reason


def test_handler_reason_explains_no_practices():
    docs = [Document({'meta': {'doc_type': 'rpd', 'file_name': 'RPD.docx'},
                      'disciplines': [{'name': 'Дис'}],
                      'course_content': [lecture('Основа', 2)]}, 'RPD.docx', 'doc-1')]
    config = load_rules()
    config['rules'] = [rule for rule in config['rules'] if rule['id'] == 'R-17']
    report = run_validation(docs, config, phase='graph_validation', rule_codes=['R-17'],
                            document_ids=['doc-1'], semantic_evaluator=lambda p, c: {})
    result, = report.results
    assert result.status == 'skipped'
    assert 'нет практических' in result.reason and 'проверять нечего' in result.reason


def test_handler_reason_starts_with_model_summary():
    docs = [Document({'meta': {'doc_type': 'rpd', 'file_name': 'RPD.docx'},
                      'disciplines': [{'name': 'Дис'}],
                      'course_content': [lecture('Основа', 2), practice('Задачи', 4)]}, 'RPD.docx', 'doc-1')]
    config = load_rules()
    config['rules'] = [rule for rule in config['rules'] if rule['id'] == 'R-17']
    report = run_validation(docs, config, phase='graph_validation', rule_codes=['R-17'],
                            document_ids=['doc-1'],
                            semantic_evaluator=lambda p, c: {
                                'results': [{'practice_id': 'P001',
                                             'required_theory_ids': ['T001'],
                                             'coverage': 'covered'}],
                                'summary': 'Семинар по задачам опирается на вводную лекцию об основах'})
    result, = report.results
    assert result.reason.startswith('Семинар по задачам опирается на вводную лекцию об основах.')
    assert 'порядок теории и практики не нарушен' in result.reason


def test_model_summary_is_optional_and_normalized():
    rows = [lecture('Основа', 2), practice('Задачи', 4)]
    count, findings, summary = evaluate(rows, lambda p, c: {
        'results': [{'practice_id': 'P001', 'required_theory_ids': ['T001'], 'coverage': 'covered'}],
        'summary': '  Короткое   резюме без точки'})
    assert (count, findings) == (1, [])
    assert summary['model_summary'] == 'Короткое резюме без точки'
