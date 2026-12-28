"""Розрахункове ядро удосконаленого методу оцінювання (формули 3.1–3.13)."""
from __future__ import annotations

import json
import operator
from dataclasses import dataclass, field

KINDS = ("stimulant", "destimulant", "bounded")
OPS = {">=": operator.ge, "<=": operator.le, "==": operator.eq,
       ">": operator.gt, "<": operator.lt}


@dataclass
class Indicator:
    """Показник і його значення для сценаріїв 0 (без ШІ) та 1 (із ШІ)."""
    name: str
    group: str
    kind: str          # stimulant | destimulant | bounded
    weight: float      # w_kj – вага показника всередині групи
    values: list       # [x_0j, x_1j]
    ref: float = 0.0   # опорне значення x_j^ref
    max: float = 1.0   # максимум шкали x_j^max (для bounded)


@dataclass
class Requirement:
    """Критична вимога: значення має задовольняти умову «op value»."""
    name: str
    op: str
    value: float
    indicator: str | None = None  # назва показника, до якого належить
    values: list | None = None    # або власні значення [x_0, x_1]


@dataclass
class Model:
    indicators: list
    group_weights: dict                    # W_k
    requirements: list = field(default_factory=list)
    weight_sets: dict = field(default_factory=dict)  # набори W_k (t)


def normalize(x: float, ind: Indicator) -> float:
    """Нормалізація показника за формулами (3.3)–(3.5)."""
    if ind.kind == "stimulant":
        return x / (x + ind.ref)
    if ind.kind == "destimulant":
        return ind.ref / (x + ind.ref)
    return x / ind.max


def validate(model: Model) -> None:
    """Перевірка вхідних даних і умов нормування ваг (3.6)."""
    errors = []
    groups = {}
    for ind in model.indicators:
        if ind.kind not in KINDS:
            errors.append(f"{ind.name}: невідомий тип «{ind.kind}»")
        if len(ind.values) != 2 or any(v < 0 for v in ind.values):
            errors.append(f"{ind.name}: потрібно два невід’ємні значення")
        if ind.kind != "bounded" and ind.ref <= 0:
            errors.append(f"{ind.name}: опорне значення має бути > 0")
        if ind.kind == "bounded" and max(ind.values) > ind.max:
            errors.append(f"{ind.name}: значення перевищує максимум")
        groups[ind.group] = groups.get(ind.group, 0) + ind.weight
    for g, s in groups.items():
        if abs(s - 1) > 1e-6:
            errors.append(f"група «{g}»: сума ваг показників {s:.3f} ≠ 1")
    sets = {"основний": model.group_weights, **model.weight_sets}
    for name, weights in sets.items():
        if set(weights) != set(groups):
            errors.append(f"набір ваг «{name}»: групи не збігаються")
        elif abs(sum(weights.values()) - 1) > 1e-6:
            errors.append(f"набір ваг «{name}»: сума ваг груп ≠ 1")
    if errors:
        raise ValueError("Помилки у вхідних даних:\n  - "
                         + "\n  - ".join(errors))


def partial_scores(model: Model) -> dict:
    """Часткові оцінки Q_ak за групами критеріїв (3.7)."""
    q = {}
    for ind in model.indicators:
        pair = q.setdefault(ind.group, [0.0, 0.0])
        for a in (0, 1):
            pair[a] += ind.weight * normalize(ind.values[a], ind)
    return q


def integral(q: dict, weights: dict) -> list:
    """Інтегральні оцінки сценаріїв S_0, S_1 (3.8)."""
    return [sum(weights[g] * q[g][a] for g in q) for a in (0, 1)]


def acceptability(model: Model) -> list:
    """Індикатори допустимості G_0, G_1 (3.12) і порушені вимоги."""
    by_name = {ind.name: ind for ind in model.indicators}
    result = []
    for a in (0, 1):
        failed = []
        for r in model.requirements:
            if r.indicator:
                x = by_name[r.indicator].values[a]
            else:
                x = r.values[a]
            if not OPS[r.op](x, r.value):
                failed.append(r.name)
        result.append({"G": 0 if failed else 1, "failed": failed})
    return result


def evaluate(model: Model) -> dict:
    """Повний розрахунок за удосконаленим методом."""
    validate(model)
    q = partial_scores(model)
    s0, s1 = integral(q, model.group_weights)
    ds = s1 - s0                                          # ΔS (3.9)
    w = model.group_weights
    contrib = {g: w[g] * (q[g][1] - q[g][0]) for g in q}  # D_k (3.10)
    sens = {}
    for name, wt in model.weight_sets.items():            # ΔS^(t) (3.13)
        t0, t1 = integral(q, wt)
        sens[name] = {"S0": t0, "S1": t1, "dS": t1 - t0}
    g = acceptability(model)
    stable = all((v["dS"] > 0) == (ds > 0) for v in sens.values())
    if g[1]["G"] == 0:
        verdict = "Сценарій із ШІ неприйнятний: порушено критичні вимоги"
    elif ds > 0 and stable:
        verdict = "Застосування ШІ доцільне: висновок стійкий до зміни ваг"
    elif ds > 0:
        verdict = "Оцінка зросла, але висновок залежить від вибору ваг"
    else:
        verdict = "Застосування ШІ не підвищує ефективність виконання"
    norm = {ind.name: [normalize(v, ind) for v in ind.values]
            for ind in model.indicators}
    return {"normalized": norm, "Q": q, "S0": s0, "S1": s1, "dS": ds,
            "E": ds / s0 * 100,                           # E_S (3.11)
            "contributions": contrib, "acceptability": g,
            "sensitivity": sens, "stable": stable, "verdict": verdict}


def load_model(path: str) -> Model:
    """Завантаження вхідних даних із JSON-файлу."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return Model(
        indicators=[Indicator(**i) for i in d["indicators"]],
        group_weights=d["group_weights"],
        requirements=[Requirement(**r) for r in d.get("requirements", [])],
        weight_sets=d.get("weight_sets", {}),
    )
