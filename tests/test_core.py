"""Автоматизовані тести розрахункового ядра AIEffect."""
import copy

import pytest

from aieffect import load_model, evaluate
from aieffect.core import normalize, Indicator

MODEL = load_model("data/example.json")


def test_normalization_formulas():
    """ТК-1: нормалізація за формулами (3.3)–(3.5)."""
    stim = Indicator("t", "g", "stimulant", 1, [0, 0], ref=10)
    destim = Indicator("t", "g", "destimulant", 1, [0, 0], ref=10)
    bounded = Indicator("m", "g", "bounded", 1, [0, 0], max=5)
    assert normalize(10, stim) == pytest.approx(0.5)
    assert normalize(7, destim) == pytest.approx(10 / 17)
    assert normalize(3.5, bounded) == pytest.approx(0.7)


def test_model_example_results():
    """ТК-2: збіг із ручним розрахунком у підрозділі 3.5."""
    r = evaluate(MODEL)
    assert r["S0"] == pytest.approx(0.642, abs=5e-4)
    assert r["S1"] == pytest.approx(0.748, abs=5e-4)
    assert r["dS"] == pytest.approx(0.106, abs=5e-4)
    assert r["E"] == pytest.approx(16.52, abs=0.01)


def test_contributions_sum_to_delta():
    """ТК-3: сума внесків груп D_k дорівнює ΔS (3.9)."""
    r = evaluate(MODEL)
    assert sum(r["contributions"].values()) == pytest.approx(r["dS"])


def test_sensitivity_is_stable():
    """ТК-4: знак ΔS зберігається за всіх наборів ваг."""
    r = evaluate(MODEL)
    assert r["stable"]
    assert all(v["dS"] > 0 for v in r["sensitivity"].values())


def test_critical_requirement_rejects_scenario():
    """ТК-5: вища S, але варіант відхиляється через G = 0."""
    m = copy.deepcopy(MODEL)
    new = [5, 0.85, 3, 3.5, 1600, 2, 15, 0.85]  # варіант без перевірки
    for ind, x in zip(m.indicators, new):
        ind.values[1] = x
    m.requirements[1].values = [0, 1]  # критична вразливість не виправлена
    r = evaluate(m)
    assert r["S1"] == pytest.approx(0.691, abs=5e-4)
    assert r["S1"] > r["S0"]
    assert r["acceptability"][1]["G"] == 0
    assert len(r["acceptability"][1]["failed"]) == 2
    assert "неприйнятний" in r["verdict"]


def test_invalid_weights_are_reported():
    """ТК-6: некоректні ваги виявляються до розрахунку."""
    m = copy.deepcopy(MODEL)
    m.group_weights["Продуктивність"] = 0.5
    with pytest.raises(ValueError, match="сума ваг груп"):
        evaluate(m)
