from exam1.scripts.analisys import PoemAnalysis

from exam1.scripts.HorrorIndex import run_horror_index_analysis
from exam1.scripts.CheckHypotyses import run_test_analysis
from exam1.scripts.visualise import run

from datetime import datetime

texts_for_analysis = [
    "Эдгар_Аллан_По",
    "Бальмонт_К!А!",
    "Брюсов_В!Я!",
    "Уманец_Л!И!",
    "Жаботинский_В!Е!",
    "Пальмин_Л!И!",
    "Мережковский_Д!С!"
]

data: dict[str, PoemAnalysis] = {}

time = datetime.now().strftime("%d.%m.%Y_%H:%M:%S")
for text in texts_for_analysis:
    with open(f"texts/{text}.txt", "r", encoding="utf-8") as f:
        content = f.read()
        is_russian = not text.startswith("Эдгар")
        poem_analysis = PoemAnalysis(content, is_russian)
        poem_analysis.analyze()
        text = text.replace("_", " ").replace("!",".")
        data[text] = poem_analysis

print("0/3")
r, p = run_horror_index_analysis(data, time)
print("1/3")
run_test_analysis(data, [r, p], time)
print("2/3")
run(time)
print("3/3")
