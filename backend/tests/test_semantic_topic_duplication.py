"""R-19: дублирование тем — предфильтр, профили, пары и карточки."""
from worker.validation.semantic_duplication import evaluate_topic_duplication
from worker.validation.semantic_llm import SemanticEvaluationUnavailable
from worker.validation.validator import Document, load_rules, run_validation


def doc(label, topics, disciplines=()):
    rows = [{"topic": topic, "activity": "лекции",
             "source_ref": {"file": label, "table": 4, "row": i + 1}}
            for i, topic in enumerate(topics)]
    return {"label": label,
            "disciplines": [{"name": label, "semesters": [1], **d} for d in disciplines]
            or [{"name": label, "semesters": [1]}],
            "course_content": rows}


def reply(classification, a=(), b=(), reason="Пересечение по содержанию."):
    def evaluator(payload, _config):
        return {
            "classification": classification,
            "overlapping_topics": {"a": list(a), "b": list(b)},
            "reason": reason,
        }

    return evaluator


def counting(reply_fn):
    calls = []

    def evaluator(payload, config):
        calls.append((payload["discipline_a"]["document"], payload["discipline_b"]["document"]))
        return reply_fn(payload, config)

    return evaluator, calls


def run(documents, evaluator=None, **limits):
    return evaluate_topic_duplication(
        documents=documents,
        llm_config={"topic_overlap_threshold": 0.2, "max_pairs_per_program": 30,
                    "max_topics_per_side": 40, **limits},
        evaluator=evaluator,
    )


ML = ["Введение в машинное обучение", "Линейная регрессия и градиентный спуск",
      "Деревья решений и ансамбли", "Метрики качества классификации"]
DL = ["Введение в глубокое обучение", "Нейронные сети и градиентный спуск",
      "Деревья решений и ансамбли", "Метрики качества классификации"]
DISCRETE = ["Теория графов", "Комбинаторика", "Булевы функции"]


def test_duplicate_pair_produces_card_with_topics():
    evaluator, calls = counting(reply("duplicate", a=["TA001"], b=["TB003"]))
    checks, findings, summary = run([doc("ml.docx", ML), doc("dl.docx", DL)], evaluator)
    assert checks == 1 and len(calls) == 1
    finding, = findings
    assert finding["code"] == "topic_duplicate"
    assert "ml.docx" in finding["message"] and "dl.docx" in finding["message"]
    refs = finding["evidence"]["source_refs"]
    assert {"file": "ml.docx", "table": 4, "row": 1} in refs
    assert {"file": "dl.docx", "table": 4, "row": 3} in refs
    assert finding["evidence"]["overlapping_topics_a"][0]["topic"] == ML[0]


def test_related_prerequisite_and_distinct_stay_silent():
    for classification in ("related_prerequisite", "distinct"):
        evaluator, calls = counting(reply(classification))
        checks, findings, summary = run([doc("ml.docx", ML), doc("dl.docx", DL)], evaluator)
        assert (checks, findings, len(calls)) == (1, [], 1), classification


def test_disjoint_topics_never_reach_the_model():
    evaluator, calls = counting(reply("duplicate"))
    checks, findings, summary = run([doc("ml.docx", ML), doc("discrete.docx", DISCRETE)], evaluator)
    assert (checks, findings, calls) == (0, [], [])


def test_different_profiles_are_not_compared():
    evaluator, calls = counting(reply("duplicate"))
    documents = [doc("С5_ТОП_Глубокое обучение.docx", ML),
                 doc("С5_Стандарт_Машинное обучение.docx", ML)]
    checks, findings, summary = run(documents, evaluator)
    assert (checks, findings, calls) == (0, [], [])


def test_same_profile_pair_is_compared():
    evaluator, calls = counting(reply("distinct"))
    documents = [doc("С4_ТОП_A.docx", ML), doc("С5_ТОП_B.docx", DL)]
    checks, findings, summary = run(documents, evaluator)
    assert (checks, len(calls)) == (1, 1)


def test_unmarked_documents_join_both_trajectories():
    evaluator, calls = counting(reply("distinct"))
    documents = [doc("С5_ТОП_A.docx", ML), doc("common.docx", DL)]
    checks, findings, summary = run(documents, evaluator)
    assert (checks, len(calls)) == (1, 1)


def test_threshold_gates_weak_overlap():
    evaluator, calls = counting(reply("duplicate"))
    weak = ["Основы программирования на python", "Версионирование и сборка проектов",
            "Тестирование модулей", "Работа с коллекциями"]
    checks, findings, summary = run([doc("ml.docx", ML), doc("devops.docx", weak)], evaluator,
                           topic_overlap_threshold=0.3)
    assert (checks, findings, calls) == (0, [], [])


def test_pair_cap_keeps_most_similar():
    evaluator, calls = counting(reply("distinct"))
    documents = [
        doc("a.docx", ML), doc("b.docx", DL), doc("c.docx", ML[:3] + ["Уникальная тема c"]),
        doc("d.docx", DISCRETE),
    ]
    checks, findings, summary = run(documents, evaluator, max_pairs_per_program=1)
    assert checks == 1
    pair = calls[0]
    assert set(pair) in ({"a.docx", "b.docx"}, {"a.docx", "c.docx"}, {"b.docx", "c.docx"})


def test_model_unavailable_stops_with_single_card():
    def evaluator(_payload, _config):
        raise SemanticEvaluationUnavailable("Нет ключа.")

    documents = [doc("a.docx", ML), doc("b.docx", DL), doc("c.docx", ML)]
    checks, findings, summary = run(documents, evaluator)
    assert checks == 1
    assert [finding["code"] for finding in findings] == ["topic_duplication_model_unavailable"]


def test_invalid_classification_reports_pair():
    def evaluator(_payload, _config):
        return {"classification": "мусор"}

    checks, findings, summary = run([doc("ml.docx", ML), doc("dl.docx", DL)], evaluator)
    assert [finding["code"] for finding in findings] == ["topic_duplication_response_invalid"]


def test_unknown_overlap_ids_are_dropped_but_card_stays():
    evaluator, _ = counting(reply("duplicate", a=["TA999"], b=["TB001"]))
    checks, findings, summary = run([doc("ml.docx", ML), doc("dl.docx", DL)], evaluator)
    finding, = findings
    assert finding["code"] == "topic_duplicate"
    assert finding["evidence"]["overlapping_topics_a"] == []
    assert finding["evidence"]["overlapping_topics_b"]


def test_documents_without_topics_are_skipped():
    checks, findings, summary = run([doc("empty.docx", []), doc("ml.docx", ML)], None)
    assert (checks, findings) == (0, [])


def test_handler_via_run_validation_manual_only():
    rules = load_rules()
    rules["rules"] = [rule for rule in rules["rules"] if rule["id"] == "R-19"]
    documents = [
        Document({"meta": {"doc_type": "rpd", "file_name": "ml.docx"},
                  "disciplines": [{"name": "МО", "semesters": [4]}],
                  "course_content": doc("ml.docx", ML)["course_content"]}, "ml.docx", "doc-1"),
        Document({"meta": {"doc_type": "rpd", "file_name": "dl.docx"},
                  "disciplines": [{"name": "ГО", "semesters": [5]}],
                  "course_content": doc("dl.docx", DL)["course_content"]}, "dl.docx", "doc-2"),
        Document({"meta": {"doc_type": "curriculum", "file_name": "up.docx"}}, "up.docx", "doc-3"),
    ]
    evaluator = reply("duplicate", a=["TA002"], b=["TB002"])

    automatic = run_validation(
        documents, rules, phase="graph_validation", semantic_evaluator=evaluator,
    )
    assert automatic.results == []

    manual = run_validation(documents, rules, phase="graph_validation",
                            semantic_evaluator=evaluator, rule_codes=["R-19"])
    result, = manual.results
    assert result.rule_id == "R-19"
    assert result.status == "needs_review"
    assert [finding.code for finding in result.findings] == ["topic_duplicate"]
    assert result.findings[0].evidence["similarity"] > 0.3


def test_summary_reports_pairs_and_verdicts():
    evaluator = reply("related_prerequisite")
    checks, findings, summary = run([doc("ml.docx", ML), doc("dl.docx", DL)], evaluator)
    assert (checks, findings) == (1, [])
    assert summary["documents"] == 2
    assert summary["threshold"] == 0.2
    assert summary["model_checked"] is True
    assert summary["pairs"] == [{"a": "ml.docx", "b": "dl.docx"}]
    assert summary["verdicts"] == {"related_prerequisite": 1}


def test_summary_without_pairs_explains_threshold():
    checks, findings, summary = run([doc("ml.docx", ML), doc("discrete.docx", DISCRETE)], None)
    assert (checks, findings) == (0, [])
    assert summary["pairs"] == []
    assert summary["model_checked"] is False
    assert summary["documents"] == 2


def test_handler_reason_explains_what_was_compared():
    rules = load_rules()
    rules["rules"] = [rule for rule in rules["rules"] if rule["id"] == "R-19"]
    documents = [
        Document({"meta": {"doc_type": "rpd", "file_name": "ml.docx"},
                  "disciplines": [{"name": "МО", "semesters": [4]}],
                  "course_content": doc("ml.docx", ML)["course_content"]}, "ml.docx", "doc-1"),
        Document({"meta": {"doc_type": "rpd", "file_name": "dl.docx"},
                  "disciplines": [{"name": "ГО", "semesters": [5]}],
                  "course_content": doc("dl.docx", DL)["course_content"]}, "dl.docx", "doc-2"),
    ]
    report = run_validation(documents, rules, phase="graph_validation",
                            semantic_evaluator=reply("distinct"), rule_codes=["R-19"])
    result, = report.results
    assert result.reason is not None
    assert "Сравнено 1 пар" in result.reason
    assert "«МО» ↔ «ГО»" in result.reason
    assert "углублением или пререквизитами" in result.reason
