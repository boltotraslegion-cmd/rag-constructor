# Архитектура модульного конструктора RAG — POC v0.1

Статус: зафиксировано для реализации POC.  
Язык: Python.  
Формат: библиотека + CLI, JSON-конфигурация, code-first.  
Первый продуктовый профиль: поиск и ответы по научным PDF.

Связанные файлы:

- [JSON Schema SystemSpec v0.1](system-spec-v0.1.schema.json)
- [Пример SystemSpec научного PDF RAG](scientific-pdf.system.json)

## 1. Назначение и границы

Система — конструктор автономных RAG-продуктов. Она собирает конкретный runtime из независимых плагинов и зафиксированной конфигурации.

Основная полезная функция:

> Собрать воспроизводимую RAG-систему под заданный продуктовый сценарий без изменения универсального ядра.

Ключевые решения:

1. Гибкость существует между сборками, а не как горячая замена компонентов во время запроса.
2. Каждая собранная система неизменяема и не зависит от платформы-конструктора в query path.
3. Универсальный DAG/workflow engine не создаётся.
4. Наружу предоставляются крупные стабильные контракты; канонические RAG-этапы находятся внутри стандартных реализаций.
5. Ядро не знает конкретные БД, LLM и vendor SDK. Эти знания локализуются в адаптерах.
6. Новые стратегии добавляются плагинами, versioned capabilities и typed artifacts.
7. Визуальный интерфейс, GraphRAG, multi-DB, sandbox и автоматический подбор конфигураций не входят в POC.

## 2. Системные уровни

```text
Product Profile
    ↓
SystemSpec
    ↓
Compiler + Plugin Registry
    ↓
BuildManifest + ResolvedSystemSpec
    ↓
Autonomous Build
    ↓
IndexArtifact конкретного корпуса
    ↓
Search / Query Run
    ↓
RunManifest + результат
```

Разделяются три результата:

- **Product Profile** — набор плагинов, схем, конфигураций и правил для класса продуктов.
- **Autonomous Build** — конкретные версии кода, плагинов и параметров; может обслуживать разные корпуса.
- **IndexArtifact** — неизменяемый результат индексации конкретной версии корпуса.

Смена корпуса не требует новой кодовой сборки.

## 3. Контракты

### 3.1 Крупные границы runtime

| Контракт | Вход | Выход | Назначение |
|---|---|---|---|
| `IndexBuilder` | Источники и build-конфигурация | `IndexArtifact` | Скрывает стратегию построения базы знаний |
| `SearchPipeline` | Пользовательский запрос | `SearchResult` | Поиск статей и фрагментов |
| `QueryPipeline` | Пользовательский запрос | `Answer` | Ответ с доказательствами |

Runtime зависит только от этих крупных границ.

### 3.2 Стандартный IndexBuilder

```text
Source → Parser → Normalizer → Chunker
       → RepresentationBuilder → Backend/IndexWriter
```

Каждый этап заменяется конфигурацией. Другой `IndexBuilder` может иметь иную внутреннюю структуру, не меняя ядро.

### 3.3 Стандартный SearchPipeline

```text
Query → Retriever → optional Reranker
      → Search Selection / Presentation → SearchResult
```

### 3.4 Стандартный QueryPipeline

```text
Query → Retriever → optional Reranker
      → ContextBuilder → Generator → Citation Validator → Answer
```

`SearchPipeline` и `QueryPipeline` могут использовать разные кандидатные наборы, retriever, параметры и индексы. Общий `RetrievalResult` между ними не предполагается.

### 3.5 Базовые контракты компонентов

| Контракт | Семантика |
|---|---|
| `DocumentSource` | Поставляет документы и исходные идентификаторы |
| `DocumentParser` | Преобразует исходный документ в `ParsedDocumentArtifact` |
| `Normalizer` | Нормализует структуру и метаданные |
| `Chunker` | Создаёт `ChunkArtifact` |
| `RepresentationBuilder` | Создаёт embeddings или другие представления |
| `IndexWriter` | Материализует поисковую структуру |
| `Retriever` | Возвращает `RetrievalResult` |
| `Reranker` | Переоценивает и/или переупорядочивает кандидатов |
| `ContextBuilder` | Выбирает и форматирует доказательства для генерации |
| `Generator` | Возвращает `GenerationResult` |
| `SearchPresenter` | Формирует пользовательское представление поиска |
| `Evaluator` | Вычисляет метрики отдельно от runtime |

Граница «параметр или новый плагин» определяется изменением семантики, зависимостей и типов артефактов, а не размером изменения кода.

## 4. SystemSpec v0.1

### 4.1 Верхнеуровневая структура

```text
SystemSpec
├── spec_version = "0.1"
├── product
├── validation
├── components
├── indexes
├── pipelines
├── release (optional)
└── metadata (optional)
```

### 4.2 `product`

```json
{
  "name": "scientific-pdf-rag",
  "version": "0.1.0",
  "description": "Search and grounded question answering over scientific PDFs"
}
```

### 4.3 `validation`

```json
{
  "mode": "open"
}
```

Допустимые режимы: `open`, `strict`.

### 4.4 `components`

Именованный реестр экземпляров плагинов:

```json
{
  "embedder": {
    "plugin": "ollama-embedding",
    "version": "0.1.0",
    "config": {
      "model": "qwen3-embedding:4b"
    }
  }
}
```

Правила:

- идентификатор компонента уникален внутри `components`;
- `plugin` и `version` обязательны уже в разработке;
- `config` принадлежит плагину и проверяется его собственной схемой;
- секреты запрещены; допускаются ссылки вроде `api_key_env`;
- ядро хранит config и включает его в хеш сборки, не интерпретируя vendor-specific параметры.

Ссылка на компонент:

```json
{
  "component": "embedder"
}
```

### 4.5 `indexes`

```json
{
  "main": {
    "builder": {
      "component": "main_index_builder"
    },
    "artifact": {
      "kind": "dense-vector-index/v1",
      "params": {}
    }
  }
}
```

`kind` версионируется. Параметры, вычисляемые при построении, например embedding dimension, переносятся в `IndexManifest`, а не угадываются в исходной спецификации.

Ссылка на индекс:

```json
{
  "index": "main"
}
```

### 4.6 `pipelines`

Каждый pipeline сам является versioned plugin instance:

```json
{
  "query": {
    "plugin": "standard-query-pipeline",
    "version": "0.1.0",
    "config": {
      "index": {"index": "main"},
      "retriever": {"component": "query_retriever"},
      "reranker": {"component": "query_reranker"},
      "context_builder": {"component": "evidence_context"},
      "generator": {"component": "kimi_generator"}
    }
  }
}
```

Отключение reranker:

```json
{
  "reranker": null
}
```

Допускаются дополнительные pipeline names и реализации. Для первого продукта обязательны `search` и `query`.

### 4.7 `release`

```json
{
  "required_suites": [
    "scientific-contract-v1",
    "scientific-manual-25-v1"
  ]
}
```

Release содержит ссылки на требуемые проверки, но не встраивает Evaluation в runtime.

### 4.8 Что проверяет JSON Schema, а что компилятор

JSON Schema проверяет только структурный конверт. Компилятор дополнительно проверяет:

- существование component/index references;
- отсутствие ссылочных циклов там, где они запрещены;
- plugin contracts и versioned capabilities;
- plugin-specific config schemas;
- соответствие `IndexArtifact` требованиям retriever;
- соответствие evidence требованиям reranker/context/presenter;
- отсутствие секретов;
- требования release-наборов.

## 5. Доменные артефакты

Все артефакты имеют `kind`, `schema_version`, `artifact_id` и `created_at`. Содержимое хешируется; идентичность включает версию схемы и производящую конфигурацию.

| Артефакт | Обязательное содержимое и инварианты |
|---|---|
| `SourceDocument` | `source_id`, URI/path, content hash, source metadata |
| `ParsedDocumentArtifact` | Ссылка на source, parser identity/version/params, canonical content, provenance, plugin-specific raw artifact ref |
| `NormalizedDocument` | Каноническая структура, section tree, normalized metadata, ссылки на предыдущие артефакты |
| `ChunkArtifact` | `document_id`, `chunk_id`, content, section path, page range, source span/provenance, chunker fingerprint |
| `RepresentationArtifact` | Чанки или документы, model/provider identity, dimensions, normalization, model config hash |
| `IndexArtifact` | `index_id`, artifact kind, corpus/representation refs, backend, capabilities, embedding fingerprint, build config hash |
| `Query` | Текст, язык при наличии, пользовательские фильтры, requested mode |
| `Evidence` | `kind`, versioned payload, provenance, scores, relations, stable evidence id |
| `RetrievalResult` | Кандидаты, retriever identity, index id, query hash, retrieval diagnostics |
| `BuiltContext` | Текст/сообщения, evidence ids, selection policy, token budget, context hash |
| `GenerationResult` | Текст, model identity, generation params, usage, provider request metadata без секретов |
| `SearchResult` | Результаты, grouping/presentation policy, provenance, pipeline identity |
| `Answer` | Текст, citations, evidence refs, insufficiency status, pipeline identity |
| `RunManifest` | Run id, build id, pipeline id/version, resolved config hash, index ids, timings, artifact refs, diagnostics |
| `BuildManifest` | Build id, resolved spec, plugin lock, dependency/environment fingerprints, warnings, build hash |
| `EvaluationDataset` | Вопросы, gold anchors, rubrics, dataset version, source/license, document hashes |
| `EvaluationSuite` | Evaluators, versions, thresholds, pipelines, dataset ref, applicability |
| `EvaluationReport` | Значения метрик, run refs, suite/dataset/build hashes, limitations |
| `VerificationReport` | Build hash, закрываемые диагностики, тестовые доказательства, область действия |
| `ReleaseManifest` | Build hash, evidence set hash, release gate result, supported scope, known limitations |

### 5.1 Evidence как расширяемый конверт

```text
Evidence
├── kind: text_chunk/v1, graph_path/v1, ...
├── payload: данные соответствующей versioned schema
├── provenance
├── scores: retrieval_score/rank, rerank_score/rank, ...
└── relations
```

Ядро знает конверт. Плагины поставляют схемы новых `kind`. Потребители декларируют поддерживаемые kinds; непроверяемый `Any` не используется как универсальная семантика.

### 5.2 Provenance

Для научного текстового evidence минимально требуются:

```text
source document id
source PDF
stable chunk id
PDF page range
section path, если доступен
```

Печатный номер страницы статьи и номер страницы PDF не смешиваются. Извлечённые metadata отличаются от подтверждённых; при необходимости сохраняется `metadata_origin`.

### 5.3 Диагностика

```text
Diagnostic
├── code
├── severity: error | warning | info
├── spec_path / component / run span
├── message
├── reason
├── suggestions
├── status: open | resolved_by_change | resolved_by_evidence
└── evidence refs
```

`Unknown != Invalid`. `Conflict = Invalid`.

Фатальны: отсутствующие ссылки/ресурсы, несовместимые обязательные контракты, известный embedding/index conflict, невозможность материализовать сборку, секреты в спецификации.

Предупреждения допускают неизвестные сочетания и неполные метаданные. В release непринятые обязательные предупреждения запрещены; простое `accepted=true` их не закрывает.

## 6. Execution и наблюдаемость

`ExecutionContext` отделён от функциональных входов:

```text
run_id / build_id
tracer
 deadline / cancellation
artifact store
secret references
network policy
resource budgets
structured error reporter
```

Плагин может создавать вложенные spans, не раскрывая ядру обязательный внутренний граф. Событие содержит стандартный конверт и namespaced extension payload.

Различаются:

- `ContractError`;
- `DataError`;
- `ResourceUnavailable`;
- `RemoteServiceError`;
- `TimeoutExceeded`;
- `Cancelled`;
- `BudgetExceeded`;
- `NoResults` — корректный пустой результат;
- `InsufficientEvidence` — корректный доменный результат.

Молчаливые fallback запрещены. Каждый declared fallback попадает в trace. В POC плагины считаются доверенным кодом; network policy декларируется и тестируется, но не считается sandbox.

## 7. Evaluation

Evaluation запускается отдельно:

```text
Autonomous Build + EvaluationDataset + EvaluationSuite
    → EvaluationRunner → EvaluationReport
```

Зафиксированные данные POC:

1. Внешние/импортированные наборы для диагностики, если будут доступны.
2. Собственный ручной продуктовый набор из **25 вопросов** по смешанным PDF: математика, химия, физика, computer science.

Gold evidence привязывается к документу, странице, цитате/source span, а не временному chunk ID.

POC-метрики:

- Hit Rate@5;
- MRR;
- Recall@k только для случаев с несколькими обязательными доказательствами;
- citation validity;
- contract smoke tests;
- latency и ошибки как измеряемая диагностика.

Ручная рубрика `0/1/2`: groundedness, answer relevance, evidence use, abstention. RAGAS и LLM-as-judge подключаются позднее отдельными evaluator plugins.

`EvaluationReport` фиксирует измерения. `VerificationReport` доказывает закрытие конкретного требования для конкретной сборки и области применимости.

## 8. Структура автономной сборки

```text
build/
├── build-manifest.json
├── resolved-system-spec.json
├── plugins.lock.json
├── diagnostics.json
├── indexes/
│   └── main/
│       └── index-manifest.json
├── runtime/
└── runs/
    └── <run-id>/
        ├── run-manifest.json
        ├── events.jsonl
        └── result.json
```

`query` и `search` не вызывают компилятор и не разрешают плагины заново.

## 9. POC backlog

### P0.1 — Ядро спецификаций

- SystemSpec parser и JSON Schema;
- semantic reference validation;
- plugin descriptors и registry;
- versioned capabilities/artifact kinds;
- diagnostics open/strict;
- resolved spec и build hash.

### P0.2 — Домен и артефакты

- Базовые versioned artifacts;
- content hashing и artifact store;
- evidence/provenance;
- Build/Index/Run manifests;
- parsed-document cache по PDF hash + parser fingerprint.

### P0.3 — Execution

- `ExecutionContext`;
- вложенные spans и events;
- cancellation/deadline;
- структурированные ошибки;
- запрет секретов в событиях;
- отличие `NoResults` от сбоя.

### P0.4 — Стандартные pipelines

- Standard IndexBuilder;
- Standard SearchPipeline;
- Standard QueryPipeline;
- optional reranker;
- независимые retrieval-конфигурации search/query.

### P0.5 — Научный PDF профиль

- Filesystem PDF source;
- Docling parser adapter;
- Scientific normalizer с исключением bibliography;
- Section-aware chunker;
- page/section provenance;
- scientific context builder и deterministic citation rendering.

### P0.6 — Модели и хранилища

- Ollama embeddings, профили `qwen3-embedding:0.6b` и `4b`;
- Qdrant local persistent;
- Chroma persistent как вторая реализация того же backend-контракта;
- BGE reranker + deterministic test reranker + disabled mode;
- Kimi `kimi-k2.6` generator;
- FakeEmbedder/FakeGenerator для offline-тестов.

### P0.7 — CLI

```text
rag validate SYSTEM_SPEC
rag build SYSTEM_SPEC
rag index BUILD_DIR
rag search BUILD_DIR --question "..."
rag query BUILD_DIR --question "..."
rag inspect BUILD_DIR
rag eval run BUILD_DIR --dataset DATASET --suite SUITE
rag verify BUILD_DIR --suite SUITE
rag release BUILD_DIR --evidence EVIDENCE_SET
```

### P0.8 — Evaluation и release

- DatasetAdapter;
- ручной набор из 25 вопросов;
- простые retrieval/citation metrics;
- human rubric import;
- EvaluationReport;
- минимальный VerificationReport и release gate.

## 10. Приёмочные сценарии POC

1. Одна сборка с Qdrant выполняет PDF indexing, search и query.
2. Замена Qdrant на Chroma создаёт другой build/index без изменения ядра.
3. Reranker включается/отключается конфигурацией; исходные retrieval scores сохраняются.
4. Search и Query могут иметь разные top_k и результаты без скрытого общего состояния.
5. Известный embedding mismatch отклоняется до запроса.
6. Неизвестное сочетание допускается в open mode и оставляет машиночитаемое предупреждение.
7. Release gate не пропускает сборку с открытой обязательной диагностикой.
8. Соответствующий VerificationReport закрывает диагностику только для того же build hash.
9. Kimi заменяется FakeGenerator в автоматических тестах без изменения pipeline.
10. Каждый citation ID существует и ведёт к PDF, странице и chunk provenance.
11. Ошибка Kimi/БД не выдаётся за отсутствие доказательств.
12. Повторная смена embeddings или chunker повторно использует parsed documents, но создаёт новые downstream artifacts.
13. Runtime запускается из автономной директории без компилятора в query path.
14. Ручной набор из 25 вопросов сохраняется как версионируемый EvaluationDataset.

## 11. Вне POC

- универсальный DAG editor и визуальный UI;
- GraphRAG и multi-DB реализации;
- scanned PDF/OCR;
- полное понимание таблиц, формул, графиков и изображений;
- citation graph;
- RAGAS и LLM-as-judge;
- автоматический подбор архитектуры;
- hot swap;
- sandbox для недоверенных плагинов;
- обещание побитовой детерминированности внешних LLM.

## 12. Следующие архитектурные проверки после POC

1. GraphRAG как отдельные `IndexBuilder`, `Retriever`, evidence schema и context builder без изменения runtime.
2. Composite multi-DB как отдельные плагины с вложенной трассировкой.
3. PostgreSQL/pgvector как более сильный backend contract test.
4. RAGAS как отдельный evaluator plugin без изменения domain runtime.
5. Другой product profile без scientific-specific изменений ядра.
