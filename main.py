"""AIEffect: консольний запуск.  Приклад: python main.py data/example.json"""
import argparse
import json
import sys

from aieffect import load_model, evaluate


def f(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def report(r: dict) -> str:
    out = ["AIEffect – комплексне оцінювання ефективності застосування ШІ",
           "=" * 62, "Нормалізовані значення показників:",
           f"{'Показник':<34}{'без ШІ':>10}{'із ШІ':>10}"]
    for n, v in r["normalized"].items():
        out.append(f"{n:<34}{f(v[0]):>10}{f(v[1]):>10}")
    out += ["", "Часткові оцінки за групами та внески у зміну оцінки:",
            f"{'Група критеріїв':<30}{'Q0':>8}{'Q1':>8}{'D_k':>8}"
            f"{'частка':>9}"]
    for g, (q0, q1) in r["Q"].items():
        d = r["contributions"][g]
        share = f(d / r["dS"] * 100, 1) + " %"
        out.append(f"{g:<30}{f(q0):>8}{f(q1):>8}{f(d):>8}{share:>9}")
    out += ["", f"Інтегральна оцінка: S0 = {f(r['S0'])},"
                f"  S1 = {f(r['S1'])}",
            f"Зміна оцінки: ΔS = {f(r['dS'])},  E_S = {f(r['E'], 2)} %"]
    for a, g in enumerate(r["acceptability"]):
        failed = "; ".join(g["failed"])
        tail = f"  (порушено: {failed})" if failed else ""
        out.append(f"Індикатор допустимості G{a} = {g['G']}{tail}")
    if r["sensitivity"]:
        out += ["", "Аналіз чутливості до вагових коефіцієнтів:"]
        for n, v in r["sensitivity"].items():
            out.append(f"  {n:<26} S0 = {f(v['S0'])}  S1 = {f(v['S1'])}"
                       f"  ΔS = {f(v['dS'])}")
    out += ["", "ВИСНОВОК: " + r["verdict"]]
    return "\n".join(out)


def main() -> int:
    p = argparse.ArgumentParser(
        description="Комплексне оцінювання ефективності застосування ШІ")
    p.add_argument("data", help="JSON-файл із вихідними даними")
    p.add_argument("--json", help="зберегти результати у JSON-файл")
    a = p.parse_args()
    try:
        r = evaluate(load_model(a.data))
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(e, file=sys.stderr)
        return 1
    print(report(r))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as out:
            json.dump(r, out, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
