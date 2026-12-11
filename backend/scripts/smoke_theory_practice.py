"""Live R-17 smoke; never prints provider credentials or raw provider errors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import uuid4

from app.validation_bridge import _ValidationBudget, validation_documents
from backend.worker.parser.parse_rpd import parse_rpd
from worker.validation.validator import load_rules, run_validation


def main() -> int:
    parser = argparse.ArgumentParser(description='Живая проверка R-17 через VALIDATION_LLM_* из .env')
    parser.add_argument('rpd', type=Path, help='Путь к одной РПД DOCX')
    args = parser.parse_args()
    document_id = str(uuid4())
    try:
        parsed = parse_rpd(args.rpd, program_id=str(uuid4())).model_dump(mode='json')
        documents = validation_documents([{'document_id': document_id, 'parsed': parsed}])
        budget = _ValidationBudget()
        report = run_validation(
            documents, load_rules(), phase="graph_validation",
            rule_codes=["R-17"], document_ids=[document_id],
            semantic_evaluator=budget.semantic,
        ).to_dict()
    except Exception as error:
        print(f'Не удалось выполнить smoke-тест ({type(error).__name__}).')
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    result = report['results'][0]
    incomplete = {'model_unavailable', 'invalid_response', 'request_budget'}
    if budget.calls == 0 or result['checks'] == 0 or not parsed.get('course_content') or any(
        item['evidence'].get('reason') in incomplete for item in result['findings']
    ):
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
