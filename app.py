"""AIEffect: вебінтерфейс.

Запуск:  python app.py   ->   відкрити у браузері http://127.0.0.1:5000
"""
import copy
import os

from flask import Flask, render_template, request

from aieffect import load_model, evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
# Модельний приклад з підрозділу 3.5 – значення за замовчуванням у формі
BASE = load_model(os.path.join(HERE, "data", "example.json"))

KIND_UA = {"stimulant": "стимулятор", "destimulant": "дестимулятор",
           "bounded": "шкала 0…max"}

app = Flask(__name__)


@app.template_filter("f")
def fmt(x, d=3):
    """Число з комою: 0.642 -> «0,642»."""
    return f"{x:.{d}f}".replace(".", ",")


@app.template_filter("num")
def num(x):
    """Значення для поля вводу без зайвих нулів: 10.0 -> «10», 0.95 -> «0,95»."""
    return f"{x:g}".replace(".", ",")


def parse(text, name):
    """Перетворення введеного тексту на число (приймає і кому, і крапку)."""
    try:
        return float(text.strip().replace(",", "."))
    except ValueError:
        raise ValueError(f"Показник «{name}»: введіть число, "
                         f"а не «{text}»") from None


@app.route("/", methods=["GET", "POST"])
def index():
    model = copy.deepcopy(BASE)   # щоразу беремо чисту копію прикладу
    result = error = None
    if request.method == "POST":
        try:
            # зчитуємо з форми значення «без ШІ» (x0) та «із ШІ» (x1)
            for i, ind in enumerate(model.indicators):
                ind.values = [parse(request.form[f"x0_{i}"], ind.name),
                              parse(request.form[f"x1_{i}"], ind.name)]
            result = evaluate(model)          # увесь розрахунок – у core.py
        except ValueError as e:
            error = str(e)
    return render_template("index.html", model=model, r=result,
                           error=error, kinds=KIND_UA)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8765, debug=False)
