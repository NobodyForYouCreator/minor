# Minor: анализ переводов «The Raven»

Проект считает набор ритмико‑лексических признаков по строфам для оригинала и переводов «The Raven», агрегирует их в метрику `HorrorIndex`, сравнивает перевод с оригиналом через `Similarity` и сохраняет результаты в `tables/<timestamp>/` и графики в `plots/<timestamp>/`

## Структура

- `texts/` - исходные тексты (оригинал и переводы)
- `scripts/` - код анализа и визуализации:
  - `scripts/run_analysis.py` - основной запуск пайплайна
  - `scripts/analisys.py` - расчёт признаков по строфам/тексту
  - `scripts/HorrorIndex.py` - расчёт `HorrorIndex`, генерация `tables/<timestamp>/general.csv` и `tables/<timestamp>/stanza_*.csv`
  - `scripts/CheckHypotyses.py` - расчёт статистик/гипотез, генерация `tables/<timestamp>/stats_summary.csv`
  - `scripts/visualise.py` - графики, генерация `plots/<timestamp>/*.png` и `tables/<timestamp>/h4_spearman.csv`
- `tables/<timestamp>/` - табличные результаты конкретного прогона
- `plots/<timestamp>/` - графики конкретного прогона

## Как запускать анализ

Запуск из корня проекта:

```bash
pip install -r requirements.txt
python scripts/run_analysis.py
```

На выходе появятся новые папки `tables/<timestamp>/` и `plots/<timestamp>/` с данными
