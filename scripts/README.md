# Запуск анализа

Из корня репозитория:

```bash
python -m pip install -r requirements-eda.txt
python scripts/collect_arxiv.py
```

Данные сохраняются в `data/`. Проверка кеша без загрузки: `python scripts/collect_arxiv.py --offline`.

Затем открыть `EDA.ipynb` в Jupyter или VS Code и выполнить все ячейки.

## Сравнение поиска

```bash
python -m pip install -r requirements-retrieval.txt
python scripts/collect_arxiv.py --snapshot
python -m scripts.retrieval evaluate
```

Срез восстанавливается по версиям статей из `benchmarks/arxiv_versions.json` в `data/snapshot/`. Проверка без сети: `python scripts/collect_arxiv.py --snapshot --offline`.

Таблицы, график и выводы находятся в `Retrieval.ipynb`. Модели загружаются при первом запуске, расчеты сохраняются в `reports/retrieval/`.

Новая генерация вопросов: `python -m scripts.retrieval generate --count 300 --output tmp/questions.jsonl`. После проверки перенести разметку в `benchmarks/questions.jsonl`. В оценку входят строки с `review: accepted`.

Проверки: `python -m pytest -q`.
