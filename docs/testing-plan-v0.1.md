# План тестирования POC v0.1

Статус: черновик, обновляется по ходу прогонов.  
Связанные этапы: P0.5–P0.8. Дата: 2026-12-25.

## 1. Уровни проверки (уже автоматизировано)

| Уровень | Команда | Покрытие |
|---|---|---|
| Unit/contract/architecture | `pytest` | 307 тестов, без сети и GPU |
| Smoke | `pytest -m smoke` | 7 тестов каркаса и спецификаций |
| Integration | `pytest -m integration` | требует Ollama / Kimi API key |

## 2. Прогон на реальном корпусе (end-to-end)

Предусловия: `qdrant-client` ✅ установлен; `docling` — устанавливается; локальный Ollama с `qwen3-embedding:4b`; `KIMI_API_KEY` для query-контура.

Шаги:

1. `rag build specs/system/examples/scientific-pdf.system.json --output builds/poc-1`
2. `rag index builds/poc-1` — индексация `corpus/` (10 PDF с arXiv).
3. `rag search builds/poc-1 --question "..."` — выборочная проверка выдачи.
4. `rag query builds/poc-1 --question "..."` — ответ с цитатами; каждый citation ведёт к PDF/странице/chunk (сценарий 10).
5. `rag eval run builds/poc-1 --dataset datasets/scientific_manual_25 --suite scientific-manual-25-v1`
6. `rag verify builds/poc-1 --suite scientific-contract-v1`
7. `rag release builds/poc-1 --evidence builds/poc-1`

Критерии приёмки:

- [ ] Индексация проходит без ContractError/DataError; все 10 документов в индексе.
- [ ] Hit Rate@5 ≥ 0.5 (порог suite), citation validity = 1.0.
- [ ] Вопросы q21/q22/q25 (unanswerable) дают `insufficiency != none` либо низкие скоры — поведение фиксируем, не «чиним» молча.
- [ ] Release gate проходит только при закрытых предупреждениях (сценарии 7–8).
- [ ] Latency по run-manifests зафиксирована как диагностика.

## 3. Известный риск: языковой разрыв

**Датасет на русском, корпус на английском.** Для dense retrieval (qwen3-embedding) это может сильно занизить Hit Rate@5 и MRR: эмбеддинги мультиязычны, но кросс-языковое сходство «вопрос RU ↔ текст EN» слабее одноязычного.

Варианты действий (по результатам первого прогона):

1. **Перевести вопросы датасета на английский** — дёшево, но снижает ценность датасета как продуктового (русскоязычный пользователь — реальный сценарий).
2. **Query-translation адаптер в retrieval**: новый плагин `query-translation` (RU→EN через Kimi/Ollama) между Query и Retriever. Архитектурно корректно: это отдельный versioned plugin внутри стандартных пайплайнов (конфигурация, не изменение ядра). Ядро не меняется — retriever получает уже переведённый запрос.
3. Гибрид: BM25/лексический канал поверх переведённых терминов.

Решение принять после измерения: если Hit Rate@5 < порога из-за языка — сначала вариант 2 (адаптер), датасет не переводить.

## 4. Отдельные проверки после первого прогона

- [ ] Замена Qdrant на Chroma → новый build/index без изменения ядра (сценарий 2).
- [ ] Reranker on/off конфигурацией, исходные retrieval scores сохраняются (сценарий 3).
- [ ] Embedding mismatch отклоняется до запроса (сценарий 5).
- [ ] Повторная смена chunker/embedder переиспользует parsed-cache (сценарий 12).
- [ ] Ошибка Kimi/Qdrant ≠ отсутствие доказательств (сценарий 11).
- [ ] Заполнить `human-rubric.json` по 25 ответам (0/1/2: groundedness, relevance, evidence use, abstention).

## 5. Лог прогонов

| Дата | Build | Результат | Заметки |
|---|---|---|---|
| — | — | — | Первый прогон не выполнялся |
