"""R-16: пределы нагрузки, альтернативы, источники и неполные данные."""
import unittest
from pathlib import Path

from backend.worker.validation.validator import Document, ValidationError, load_rules, run_validation


def row(semester, credits, name="Дисциплина", context="", **extra):
    return {"semester": semester, "credit_units": credits, "discipline_name": name,
            "hours_total": credits * 36 if type(credits) is int else None,
            "source_ref": {"section": context, "table": 1, "row": 1}, **extra}


def plan(*rows, **extra):
    return {"meta": {"doc_type": "curriculum", "file_name": "UP.docx"},
            "curriculum_items": list(rows), **extra}


def config(**overrides):
    rules = load_rules()
    rules["rules"] = [r for r in rules["rules"] if r["id"] == "R-16"]
    rules["rules"][0]["inputs"].update({"semester_weeks": {i: 20 for i in range(1, 9)}, **overrides})
    return rules


def check(*docs, **overrides):
    return run_validation(docs, config(**overrides), phase="graph_validation").results[0]


def findings(result, code):
    return [f for f in result.findings if f.code == code]


CREDIT = "curriculum_semester_credit_overload"
WEEKLY = "curriculum_semester_weekly_overload"
IMBALANCE = "curriculum_adjacent_semester_imbalance"
MISSING = "curriculum_semester_load_incomplete"
WEEKS = "curriculum_semester_weeks_missing"


class SemesterCreditTests(unittest.TestCase):
    def test_exact_total_and_practice(self):
        result = check(plan(row(1, 24), row(1, 6, "Практика", block="Блок.2..прки"), row(2, 30)))
        self.assertEqual((result.status, result.checks), ("passed", 2))

    def test_underload_not_violation_and_overload(self):
        self.assertEqual(check(plan(row(1, 28))).status, "passed")
        result = check(plan(row(1, 28), row(2, 32)))
        self.assertEqual(result.status, "failed")
        self.assertEqual([(f.evidence["semester"], f.evidence["maximum"]) for f in findings(result, CREDIT)], [(2, 32)])

    def test_weekly_overload_independent(self):
        result = check(plan(row(1, 20, hours_total=1100)), semester_weeks={1: 20})
        self.assertFalse(findings(result, CREDIT))
        f, = findings(result, WEEKLY)
        self.assertEqual((f.evidence["maximum"], f.evidence["weeks"], f.evidence["total_hours"]), (55, 20, 1100))

    def test_missing_weeks_does_not_hide_overload(self):
        result = check(plan(row(1, 33)), semester_weeks={})
        self.assertEqual(result.status, "failed")
        self.assertTrue(findings(result, CREDIT))
        self.assertTrue(findings(result, WEEKS))
        self.assertFalse(findings(result, WEEKLY))
        self.assertEqual(check(plan(row(1, 30)), semester_weeks={}).status, "needs_review")

    def test_imbalance_both_metrics_and_boundary(self):
        result = check(plan(row(1, 10), row(2, 21)))
        self.assertEqual({f.evidence["field"] for f in findings(result, IMBALANCE)}, {"credit_units", "hours_total"})
        self.assertEqual(check(plan(row(1, 10), row(2, 20))).status, "passed")
        self.assertFalse(findings(check(plan(row(1, 0), row(2, 20))), IMBALANCE))
        self.assertFalse(findings(check(plan(row(1, 10), row(3, 25))), IMBALANCE))

    def test_profiles_tracks_and_facultative(self):
        common = "Базовая часть; Блок дисциплин Иностранный язык; "
        variant = "Вариативная часть; Блок дисциплин по выбору; "
        result = check(plan(row(1, 21), row(1, 3, context=common+"Траектория 1"),
                            row(1, 3, context=common+"Траектория 2"),
                            row(1, 6, context=variant+"Профиль A"),
                            row(1, 6, context=variant+"Профиль B"),
                            row(1, 9, block="Факультативные занятия")))
        self.assertEqual(result.status, "passed")
        result = check(plan(row(1, 21), row(1, 3, context=common+"Траектория 1"),
                            row(1, 4, context=common+"Траектория 2"), row(1, 6, context=variant+"Профиль A")))
        self.assertEqual(result.status, "needs_review")
        f, = findings(result, CREDIT)
        self.assertEqual((f.evidence["minimum"], f.evidence["maximum"]), (30, 31))

    def test_same_profile_only(self):
        result = check(plan(row(1, 8, context="Профиль A"), row(1, 25, context="Профиль B"),
                            row(2, 8, context="Профиль A"), row(2, 25, context="Профиль B")))
        self.assertEqual(result.status, "passed")
        result = check(plan(row(1, 10), row(2, 21, context="Профиль A"), row(2, 10, context="Профиль B")))
        self.assertEqual({f.evidence["profile"] for f in findings(result, IMBALANCE)}, {"профиль a"})

    def test_possible_imbalance(self):
        result = check(plan(row(1, 10, context="Блок; Траектория A"), row(1, 20, context="Блок; Траектория B"), row(2, 25)))
        self.assertEqual(result.status, "needs_review")
        self.assertTrue(all(f.status == "needs_review" for f in findings(result, IMBALANCE)))

    def test_heaviest_rows_with_provenance(self):
        rows = [row(1, c, name=f"Курс {c}", source_ref={"table": 2, "row": c}) for c in (3, 10, 7, 14)]
        result = check(Document(plan(*rows), "UP.docx", "doc-id"))
        f, = findings(result, CREDIT)
        self.assertEqual([r["credit_units"] for r in f.evidence["heaviest_rows"]], [14, 10, 7])
        self.assertEqual(f.evidence["heaviest_rows"][0]["source_ref"]["row"], 14)
        self.assertEqual(f.evidence["heaviest_rows"][0]["source_ref"]["document_id"], "doc-id")
        self.assertIn("Курс 14", f.message)

    def test_known_physical_training_alternatives(self):
        result = check(plan(row(1, 29), *[
            row(1, 1, "Физическая культура и спорт ("+suffix+")", registration_number="900000")
            for suffix in ("дополн", "оздор", "основной", "прог эл обуч", "спорт")]))
        self.assertEqual(result.status, "passed")

    def test_missing_fields_and_semesters(self):
        for doc in (plan(row(1, None)), plan(row(1, 30), row(3, 30)), plan(),
                    plan(row(None, 30)), plan(row(1, True))):
            with self.subTest(doc=doc):
                self.assertEqual(check(doc).status, "needs_review")
        result = check(plan(row(1, 33, hours_total=None)))
        self.assertTrue(findings(result, CREDIT))
        self.assertTrue(findings(result, MISSING))
        result = check(plan(row(1, None, hours_total=1200)))
        self.assertTrue(findings(result, WEEKLY))
        self.assertTrue(findings(result, MISSING))

    def test_missing_choice_group_not_silently_counted(self):
        issue = {"category": "manual_review", "message": "УП: группа выбора не является отдельной дисциплиной",
                 "source_ref": {"section": "Организация обучения; Семестр 1"}}
        self.assertEqual(check(plan(row(1, 30), parse_issues=[issue])).status, "needs_review")
        issue["source_ref"]["section"] += "; Факультативные занятия"
        self.assertEqual(check(plan(row(1, 30), parse_issues=[issue])).status, "passed")

    def test_documents_not_mixed_and_no_curriculum_skipped(self):
        result = check(Document(plan(row(1, 15)), "one", "1"), Document(plan(row(1, 15)), "two", "2"))
        self.assertEqual((result.status, result.checks), ("passed", 2))
        self.assertEqual(check({"meta": {"doc_type": "rpp"}}).status, "skipped")

    def test_configurable_thresholds(self):
        self.assertEqual(check(plan(row(1, 33), row(2, 15)), max_credit_units=35,
                               max_hours_per_week=70, max_adjacent_ratio=3).status, "passed")

    def test_config_validation_and_phase(self):
        self.assertEqual(run_validation([plan(row(1, 30))], config(), phase="document_reconciliation").results, [])
        for key in ("max_credit_units", "max_hours_per_week", "max_adjacent_ratio"):
            for bad in (0, -30, True, None, float("nan"), float("inf")):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValidationError):
                    run_validation([], config(**{key: bad}), phase="graph_validation")
        for bad in ({1: 0}, {1: True}, {9: 20}, {"1": 20}, [], {1: float("inf")}):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                run_validation([], config(semester_weeks=bad), phase="graph_validation")

    def test_real_curriculum(self):
        from backend.worker.parser.parse_curriculum import parse_curriculum
        path = Path(__file__).resolve().parents[1] / "originals" / "UP.docx"
        parsed = parse_curriculum(path).model_dump(mode="json")
        result = check(parsed, semester_weeks={})
        self.assertEqual((result.status, result.checks), ("failed", 8))
        self.assertEqual({f.evidence["semester"] for f in findings(result, CREDIT)}, {5, 6, 7, 8})
        self.assertEqual(len(findings(result, WEEKS)), 8)
        self.assertFalse(findings(result, WEEKLY))


if __name__ == "__main__":
    unittest.main()
