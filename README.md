# RAG Constructor

Code-first конструктор автономных модульных RAG-систем: Python-библиотека, CLI и версионируемые JSON-спецификации.

## Что уже зафиксировано

- Архитектура POC: `docs/architecture/rag-constructor-poc-v0.1.md`.
- JSON Schema SystemSpec: `specs/system/system-spec-v0.1.schema.json`.
- Пример научного PDF RAG: `specs/system/examples/scientific-pdf.system.json`.
- Инструкции для реализации в Kimi CLI: `AGENTS.md`.

## Структура

```text
docs/                 архитектура, ADR и материалы
specs/                SystemSpec, artifact/capability/diagnostic/evaluation schemas
src/rag_constructor/  ядро: domain, contracts, compiler, runtime, evaluation, release
plugins/              независимые реализации компонентов и стандартных pipelines
tests/                unit, contract, integration, architecture, smoke и fixtures
datasets/             внешние наборы и ручной набор scientific_manual_25
corpus/               локальные PDF, не коммитятся
artifacts/            промежуточные артефакты, не коммитятся
builds/               автономные сборки, не коммитятся
scripts/              локальные вспомогательные команды
```

## Установка для разработки

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest -m smoke
```

На Windows активация: `.venv\Scripts\activate`.

## Порядок реализации

1. **P0.1:** SystemSpec parser, plugin registry, semantic validation, diagnostics, resolved build hash.
2. **P0.2–P0.4:** доменные артефакты, artifact store, manifests, ExecutionContext и стандартные pipelines.
3. **P0.5–P0.6:** научный PDF профиль, Ollama, Qdrant/Chroma, BGE reranker и Kimi generator.
4. **P0.7–P0.8:** CLI, Evaluation, VerificationReport и release gate.

Полный объём и приёмочные сценарии находятся в архитектурной спецификации.

## Принципы

- Нет универсального DAG engine и горячей замены компонентов.
- Автономный runtime не вызывает компилятор.
- Крупные стабильные контракты снаружи, заменяемые этапы внутри стандартных pipelines.
- Vendor-specific знание находится только в адаптерах.
- `Unknown != Invalid`; детерминированный `Conflict = Invalid`.
- Секреты, PDF, внешние датасеты и сгенерированные артефакты не коммитятся.
- Unit и smoke tests не требуют сети, GPU, Ollama или Kimi API.
