#!/usr/bin/env bash
set -euo pipefail

# Запускаем из корня репозитория без настроек и ключей из локального .env.
export POSTGRES_PASSWORD=test-only TEMPORAL_DB_PASSWORD=temporal-test-only
export PARSER_URL= ANALYSIS_URL= CHAT_ENABLED=false CHAT_API_KEY= CHAT_BASE_URL= CHAT_MODEL=
export LOCAL_VALIDATION_ENABLED=true VALIDATION_LLM_MODEL= VALIDATION_LLM_API_BASE= VALIDATION_LLM_API_KEY=
fixtures=(
  tests/test_review_integration.py tests/test_chat_write_integration.py
  tests/test_chat_source_fragments.py tests/test_chat_validation_integration.py
  tests/test_chat_agent_integration.py tests/test_document_pipeline.py tests/test_import_processing.py
)
services=(frontend worker)
case "${1:-}" in
  local)
    flags=(-e RUN_INTEGRATION=1 -e GENERATION_REAL_DOC_TESTS=1 -e LOCAL_REVIEW_TESTS=1)
    selection=(tests "${fixtures[@]/#/--ignore=}" --ignore=tests/test_chat_findings_runtime.py)
    ;;
  fixtures)
    export PARSER_URL=http://parser-fixture:8090/parse ANALYSIS_URL=http://review-fixture:8091
    export CHAT_ENABLED=true CHAT_API_KEY=test-only CHAT_MODEL=openai/chat-test
    export CHAT_BASE_URL=http://model-fixture:8092/v1 CHAT_MODEL_TIMEOUT_SECONDS=3
    services+=(parser-fixture review-fixture model-fixture)
    flags=(-e PARSER_FIXTURE_TESTS=1 -e REVIEW_FIXTURE_TESTS=1 -e CHAT_AGENT_FIXTURE_TESTS=1)
    selection=("${fixtures[@]}")
    ;;
  *) echo "Использование: $0 local|fixtures" >&2; exit 2 ;;
esac
compose=(docker compose --env-file /dev/null -p "education-ci-$1-$$" -f docker-compose.yaml -f docker-compose.ci.yaml)
cleanup() {
  if (( $? != 0 )); then
    "${compose[@]}" logs --tail 30 api worker app-migrate
  fi
  "${compose[@]}" down -v
}
trap cleanup EXIT
"${compose[@]}" up --no-build --wait --wait-timeout 240 "${services[@]}"
if [[ $1 == fixtures ]]; then
  # Конфигурация модели доступна только в worker. Тест использует локальную функцию.
  "${compose[@]}" exec -T -e REVIEW_FIXTURE_TESTS=1 -e CHAT_FINDINGS_RUNTIME=1 \
    worker python -m pytest -q -rs -m integration tests/test_chat_findings_runtime.py
fi
"${compose[@]}" exec -T "${flags[@]}" api python -m pytest -q -rs -m integration "${selection[@]}"
