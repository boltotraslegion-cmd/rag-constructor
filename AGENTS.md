# Руководство для Kimi CLI

## Обязательный контекст

Перед изменением кода прочитай:

1. `docs/architecture/rag-constructor-poc-v0.1.md`.
2. `specs/system/system-spec-v0.1.schema.json`.
3. `specs/system/examples/scientific-pdf.system.json`.

Сейчас реализуется POC v0.1. Готовы этапы **P0.1** (SystemSpec parser, plugin descriptors/registry, semantic reference validation, versioned capabilities/artifact kinds, diagnostics, resolved build hash), **P0.2** (домен и артефакты), **P0.3** (ExecutionContext, spans/events, ошибки), **P0.4** (стандартные `IndexBuilder`/`SearchPipeline`/`QueryPipeline` в `src/rag_constructor/runtime/`, контракты в `src/rag_constructor/contracts/`), **P0.5** (научный PDF профиль в `src/rag_constructor/scientific_profile/`), **P0.6** (Ollama/Qdrant/Chroma/BGE/Kimi адаптеры и fakes в `src/rag_constructor/adapters/`), **P0.7** (CLI `rag` в `src/rag_constructor/cli.py`, слой сборки в `src/rag_constructor/assembly/`, `DocumentGroupedSearchPresenter` в `src/rag_constructor/presenters.py`) и **P0.8** (evaluation engine в `src/rag_constructor/evaluation/`: DatasetAdapter, метрики, suites, EvaluationReport, VerificationReport, release gate; датасет `datasets/scientific_manual_25/`).

## Архитектурные инварианты

- Не добавлять универсальный DAG/workflow engine, hot swap или UI.
- Runtime не зависит от компилятора и не разрешает плагины повторно при каждом запросе.
- Наружные контракты крупные: `IndexBuilder`, `SearchPipeline`, `QueryPipeline`.
- Стандартные мелкие этапы находятся внутри стандартных реализаций, а не в ядре.
- `SearchPipeline` и `QueryPipeline` могут использовать разные кандидатные наборы и индексы.
- Ядро не импортирует vendor SDK и не знает конкретные БД/LLM.
- Vendor-specific config проверяется схемой соответствующего плагина.
- Evidence расширяется versioned kinds, а не неограниченным `Any`.
- `NoResults` и `InsufficientEvidence` не являются техническими сбоями.
- Молчаливые fallback запрещены.
- Release не принимает простое `accepted=true` как закрытие обязательного предупреждения.

## Правила реализации

- Python 3.12, пакетный layout `src/`.
- Сохранять публичные контракты и `spec_version`; изменения контрактов оформлять через ADR в `docs/decisions/`.
- Не записывать секреты в specs, manifests, traces или тесты.
- Не помещать PDF, corpus, builds и generated artifacts в git.
- Unit/smoke tests должны работать без сети, GPU, Ollama и Kimi API.
- Реальные интеграции помечать `integration`; совместимость плагинов — `contract`; расширяемость ядра — `architecture`.
- Для каждой ветки валидации добавлять позитивные и негативные тесты.
- Не объявлять GraphRAG/multi-DB поддержкой, пока есть только проектные extension tests.

## Проверка перед завершением задачи

```bash
python -m compileall -q src tests
pytest -m smoke
pytest
```

Если менялись схемы, дополнительно проверить валидный пример и все `tests/fixtures/specs/invalid/*`. После патча повторно запускать затронутые и соседние тесты, а не только новый сценарий.

## Текущий Definition of Done для P0.1

- SystemSpec читается и проверяется по JSON Schema.
- Проверяются component/index references, включая ссылки внутри plugin config.
- Ошибки и warnings имеют коды, severity, spec path и suggestions.
- Поддержаны open/strict режимы без запрета неизвестных extension kinds.
- ResolvedSystemSpec стабильно сериализуется и имеет воспроизводимый hash.
- Валидный пример и негативные fixtures проходят тесты.
