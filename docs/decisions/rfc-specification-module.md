# RFC: Углубление слоя спецификации в `rag_constructor.specification`

## Проблема

«Что такое валидный SystemSpec» размазано по семи файлам и трём слоям, без единого дома:

- Пустой пакет `src/rag_constructor/specification/` — предусмотренный архитектурой дом, а код лежит в `compiler/`.
- Четыре независимых рекурсивных обходчика дерева спеки знают форму конверта ссылок `{"component": name}` / `{"index": name}`: `compiler/references.py:15-30`, `compiler/capabilities.py:48-64`, `compiler/secrets.py:22-45`, `compiler/resolved.py:35-54`. Изменение формы конверта требует правок в нескольких местах.
- Конвертация jsonschema→Diagnostic продублирована дважды с расходящимся форматированием путей: `compiler/compiler.py:46-59` (через `format_spec_path`) и `compiler/plugins_check.py:61-83` (ручной форматтер `$`-путей).
- Загрузчик схемы (`compiler.py:22,35-43`) карабкается вверх по директориям от `__file__` — ломается в установленном wheel; путь к схеме зашит ещё и в трёх тестовых файлах.
- Неявное упорядочивание: `capabilities.py:52-60` молча пропускает пайплайн с битыми ссылками, рассчитывая, что `validate_references` уже отработал, — межмодульная временная связность, которую ничто не фиксирует.
- Знание конфиг-ключей `"index"`/`"retriever"` зашито в ядре компилятора (`capabilities.py:50-51`).
- Парсера спеки нет: `compile_system_spec` принимает сырой `Mapping`, а восемь тестовых файлов дублируют `json.loads(EXAMPLE_PATH.read_text())` и танец `parents[2]`; smoke-тест `tests/smoke/test_scaffold.py:26-32` повторно реализует jsonschema-валидацию вручную — второй источник истины.

Швы с интеграционным риском: форма ref-конверта (меняется — ломаются четыре обходчика независимо), каноника `$`-путей (два форматтера дрейфуют), порядок проверок (молчаливый skip).

Заморожено и не меняется: `compile_system_spec(spec, registry) -> CompileResult`, тип `Diagnostic`, `spec_version`, семантика open/strict, диагностические коды шести invalid-фикстур, контракты в `contracts/`.

## Предлагаемый интерфейс

Гибрид вариантов: минимальная публичная поверхность (caller-optimized), внутренности по мотивам ports&adapters — без протокольной индирекции ради одной реализации. Правило-движок с requires-графом осознанно отвергнут (граничит с запретом AGENTS.md на универсальный DAG/workflow engine; потребителя расширяемости пока нет).

```
src/rag_constructor/specification/
├── __init__.py      # публичная поверхность: load_system_spec, system_spec_schema
├── loader.py        # SpecLoadError, load_system_spec
├── schema.py        # упакованная схема + единственный конвертер jsonschema→Diagnostic
├── refs.py          # SpecRef, collect_refs — ОДНО определение ref-конверта; iter_named_configs
├── bindings.py      # PIPELINE_BINDINGS — связи ролей pipeline-конфига как данные
├── index.py         # ReferenceIndex — явная граница фаз валидации
└── data/
    └── system-spec-v0.1.schema.json   # packaged resource
```

```python
# specification/loader.py
class SpecLoadError(Exception):
    """IO/JSON-сбой источника спеки (не диагностика валидации)."""
    def __init__(self, code: str, message: str, source: str) -> None: ...

def load_system_spec(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Mapping → deepcopy; str/Path → UTF-8 JSON.
    Всегда свежий dict — вызывающий может мутировать свободно.
    str означает путь, никогда JSON-текст."""

# specification/schema.py
@lru_cache(maxsize=1)
def system_spec_schema() -> Mapping[str, Any]:
    """Draft 2020-12 схема из importlib.resources — работает из wheel."""

def schema_diagnostics(document, *, schema, code, base_path="$") -> list[Diagnostic]:
    """ЕДИНСТВЕННАЯ точка конвертации jsonschema→Diagnostic
    (SCHEMA_VIOLATION и PLUGIN_CONFIG_VIOLATION проходят через неё)."""

# specification/index.py
@dataclass(frozen=True)
class ReferenceIndex:
    resolved: tuple[tuple[SpecRef, Mapping[str, Any]], ...]
    unresolved: tuple[SpecRef, ...]
    component_graph: Mapping[str, tuple[str, ...]]

def build_reference_index(spec: Mapping[str, Any]) -> ReferenceIndex: ...
```

Использование:

```python
# Тесты: 8 файлов с json.loads/parents[2] сжимаются до фикстуры
def test_valid_example_passes(example_spec) -> None:
    result = compile_system_spec(example_spec)   # замороженный вход, без изменений

# Будущий CLI
try:
    spec = load_system_spec(args.spec)
except SpecLoadError as exc:
    print(f"{exc.code}: {exc.message}", file=sys.stderr); raise SystemExit(2)
result = compile_system_spec(spec)
```

`compiler/compiler.py` становится тонким фасадом: оркестрация schema-gate → семантические проверки → resolve, сигнатура неизменна.

Скрытая сложность: одна форма ref-конверта и один обход секций вместо четырёх; одна конвертация ошибок схемы; загрузка и кэширование ресурса; `check_capabilities` требует `ReferenceIndex` аргументом конструктора — фазовое упорядочивание становится зависимостью данных, а «пропущено» и «отрапортовано» приходят из одного разбиения, молчаливый skip структурно невозможен; связи `"index"`/`"retriever"` — декларативные данные в `bindings.py`.

## Стратегия зависимостей

- **Процессная**: обходчики и проверки сливаются напрямую в один модуль, без новых зависимостей (`jsonschema` уже есть, `importlib.resources` — stdlib).
- **Локально заменяемая**: схема становится packaged resource; репозиторная копия `specs/system/system-spec-v0.1.schema.json` остаётся для читателей (AGENTS.md, docs), дрейф страхуется тестом byte-equality.
- В `pyproject.toml`: `[tool.setuptools.package-data]` для `specification/data/*.json`.

## Стратегия тестирования

**Новые граничные тесты:**
- `load_system_spec`: путь/mapping/ошибки IO и JSON → `SpecLoadError` с кодами; гарантия свежей копии.
- Byte-equality packaged resource ↔ `specs/system/*.schema.json` (anti-drift).
- `ReferenceIndex`: граница фаз — capabilities не видит неразрешённые ссылки; отсутствие молчаливого skip'а (позитивный и негативный сценарии).
- `tests/conftest.py`: фикстуры `example_spec`, `valid_fixture_path`, `invalid_fixture_path` (параметризованные).

**Удаляемые/переписываемые тесты:**
- Дублированные загрузчики в 8 unit-файлах → фикстура из conftest.
- Ручная jsonschema-валидация в `tests/smoke/test_scaffold.py:26-32` → вызов через `compile_system_spec`/`system_spec_schema`.

**Требования к окружению:** офлайн, без сети/GPU/Ollama/Kimi API — как и сейчас.

**Проверка перед завершением** (по AGENTS.md): `python -m compileall -q src tests`, `pytest -m smoke`, `pytest`; валидный пример и все `tests/fixtures/specs/invalid/*` должны давать те же коды.

## Руководство по внедрению

Ответственность модуля: отвечать на один вопрос — «валидна ли спека и каковы факты о её структуре». Скрывает: форму ref-конверта, обход секций, конвертацию ошибок схемы, расположение ресурсов, порядок фаз. Экспонирует: `load_system_spec`, `system_spec_schema`, и — через существующий фасад — `compile_system_spec`.

Порядок работ (каждый шаг — независимо зелёный прогон):

1. `specification/refs.py` + `loader.py` + `schema.py` + `data/` + строка package-data в `pyproject.toml`.
2. Перевод `compiler.py`, `references.py`, `secrets.py`, `plugins_check.py`, `capabilities.py` на общие хелперы; `ReferenceIndex` как граница фаз; `bindings.py` вместо зашитых ключей.
3. `tests/conftest.py` + переписывание 8 файлов и smoke-теста.
4. Полная проверка по чек-листу AGENTS.md; коды invalid-фикстур должны остаться нетронутыми.

Миграция вызывающих: только тесты и будущий CLI переходят на `load_system_spec`; публичный вход `compile_system_spec` не меняется, существующие импорты работают без правок.

Не входит в объём (отложено до реального потребителя / ADR): rule-engine с requires-графом и `ValidationReport`; диспатч по `spec_version`; entry-point discovery плагинов; перенос знания ролей в pipeline-дескрипторы.
