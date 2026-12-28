"""AIEffect: вебінтерфейс.

Запуск:  python app.py   ->   відкрити у браузері http://127.0.0.1:8765
"""
import copy
import os

from flask import Flask, render_template, request

from aieffect import load_model, evaluate
from aieffect.core import OPS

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


def req_ok(req, model, a):
    """Чи виконано критичну вимогу req для сценарію a (0 – без ШІ, 1 – із ШІ)."""
    if req.indicator:
        ind = next(i for i in model.indicators if i.name == req.indicator)
        x = ind.values[a]
    else:
        x = req.values[a]
    return OPS[req.op](x, req.value)


def failing_value(req):
    """Значення, за якого вимога гарантовано порушена (для знятої галочки)."""
    if req.op in ("==", "<=", "<"):
        return req.value + 1
    return req.value - 1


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
            # вимоги без прив'язки до показника – галочки «виконано»
            for j, req in enumerate(model.requirements):
                if not req.indicator:
                    req.values = [req.value if f"req{j}_{a}" in request.form
                                  else failing_value(req) for a in (0, 1)]
            result = evaluate(model)          # увесь розрахунок – у core.py
        except ValueError as e:
            error = str(e)
    return render_template("index.html", model=model, r=result,
                           error=error, kinds=KIND_UA, req_ok=req_ok)


PORT = 8765   # порт 5000 у Windows часто зайнятий системою

if __name__ == "__main__":
    print(f"AIEffect запущено: відкрийте у браузері http://127.0.0.1:{PORT}")
    app.run(host="127.0.0.1", port=PORT, debug=False)
