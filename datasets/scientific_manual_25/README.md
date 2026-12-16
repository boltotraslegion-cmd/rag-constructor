# Scientific Manual 25

Продуктовый набор из 25 вручную проверенных вопросов по научным PDF: математика, химия, физика и computer science.

Здесь фиксируются:

- `dataset.json` — вопросы, gold evidence anchors, answerability и рубрики;
- `manifest.json` — версия, источники, документы и их хеши;
- `human-rubric.json` — ручные оценки groundedness, relevance, evidence use и abstention.

Gold evidence привязывается к документу, странице, цитате или source span, а не временному chunk ID. Сами PDF хранятся в локальном `corpus/` и не коммитятся.
