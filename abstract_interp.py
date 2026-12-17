from __future__ import annotations

import sys
from typing import Dict, Tuple


def process_signal(n: int) -> Tuple[int, Dict[str, int]]:
    acc = 2
    step = 2
    bias = -4
    i = 1
    while i < n:
        acc = acc + step
        i = i + 1
    delta = acc + bias
    if delta > 0:
        penalty = -2
        offset = 4
    else:
        penalty = -6
        offset = -4
    scaled = acc * penalty
    zero_chk = 0 * acc
    total = scaled + offset
    env = {
        "n": n,
        "acc": acc,
        "step": step,
        "bias": bias,
        "i": i,
        "delta": delta,
        "penalty": penalty,
        "offset": offset,
        "scaled": scaled,
        "zero_chk": zero_chk,
        "total": total,
    }
    return total, env


SIGN_BOT = "BOT"
SIGN_NEG = "-"
SIGN_ZERO = "0"
SIGN_POS = "+"
SIGN_TOP = "TOP"


def sign_alpha(v: int) -> str:
    if v < 0:
        return SIGN_NEG
    if v == 0:
        return SIGN_ZERO
    return SIGN_POS


def sign_join(a: str, b: str) -> str:
    if a == SIGN_BOT:
        return b
    if b == SIGN_BOT:
        return a
    return a if a == b else SIGN_TOP


def sign_add(a: str, b: str) -> str:
    if a == SIGN_BOT or b == SIGN_BOT:
        return SIGN_BOT
    if a == SIGN_ZERO:
        return b
    if b == SIGN_ZERO:
        return a
    if a == SIGN_TOP or b == SIGN_TOP:
        return SIGN_TOP
    return a if a == b else SIGN_TOP


def sign_mul(a: str, b: str) -> str:
    if a == SIGN_BOT or b == SIGN_BOT:
        return SIGN_BOT
    if a == SIGN_ZERO or b == SIGN_ZERO:
        return SIGN_ZERO
    if a == SIGN_TOP or b == SIGN_TOP:
        return SIGN_TOP
    return SIGN_POS if a == b else SIGN_NEG


def join_env(e1: Dict[str, str], e2: Dict[str, str]) -> Dict[str, str]:
    keys = set(e1.keys()) | set(e2.keys())
    return {k: sign_join(e1.get(k, SIGN_BOT), e2.get(k, SIGN_BOT)) for k in keys}


def analyze_sign(n_init: str = SIGN_POS) -> Tuple[Dict[str, str], list[Tuple[str, Dict[str, str]]]]:
    trace: list[Tuple[str, Dict[str, str]]] = []
    env: Dict[str, str] = {"n": n_init}
    env["acc"] = sign_alpha(2)
    env["step"] = sign_alpha(2)
    env["bias"] = sign_alpha(-4)
    env["i"] = sign_alpha(1)
    trace.append(("После строк 1-4 (до цикла)", dict(env)))

    loop_env = dict(env)
    iteration = 0
    while True:
        iteration += 1
        body = dict(loop_env)
        body["acc"] = sign_add(body["acc"], body["step"])
        body["i"] = sign_add(body["i"], sign_alpha(1))
        next_env = join_env(loop_env, body)
        trace.append((f"Цикл while (итерация {iteration})", dict(next_env)))
        if next_env == loop_env:
            break
        loop_env = next_env

    env = dict(loop_env)
    env["delta"] = sign_add(env["acc"], env["bias"])
    trace.append(("После строки 8 (delta = acc + bias)", dict(env)))

    then_env = dict(env)
    then_env["delta"] = SIGN_POS
    then_env["penalty"] = sign_alpha(-2)
    then_env["offset"] = sign_alpha(4)

    else_env = dict(env)
    else_env["delta"] = SIGN_TOP
    else_env["penalty"] = sign_alpha(-6)
    else_env["offset"] = sign_alpha(-4)

    env = join_env(then_env, else_env)
    trace.append(("После слияния if/else (строки 9-13)", dict(env)))

    env["scaled"] = sign_mul(env["acc"], env["penalty"])
    env["zero_chk"] = sign_mul(sign_alpha(0), env["acc"])
    env["total"] = sign_add(env["scaled"], env["offset"])
    trace.append(("Финал (после строк 14-16)", dict(env)))
    return env, trace


def check_soundness(sign_res: Dict[str, str]) -> None:
    for n in range(1, 25):
        _, concrete = process_signal(n)
        for var, val in concrete.items():
            s = sign_res[var]
            assert s == SIGN_TOP or s == sign_alpha(val), f"Некорректный знак для {var}={val}: {s}"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    sign_res, sign_trace = analyze_sign(SIGN_POS)
    check_soundness(sign_res)

    vars_order = ["n", "acc", "step", "bias", "i", "delta", "penalty", "offset", "scaled", "zero_chk", "total"]

    print("=== Пошаговая абстрактная интерпретация: Домен знаков (Sign) ===")
    for label, st in sign_trace:
        summary = ", ".join(f"{k}={st[k]}" for k in vars_order if k in st)
        print(f"  {label}: {summary}")

    print("\n=== Итоговые знаки всех переменных процедуры (n > 0) ===")
    print(f"{'Переменная':<12} | {'Знак (Sign)':^11} | n=1  | n=2  | n=5")
    print("-" * 48)
    _, c1 = process_signal(1)
    _, c2 = process_signal(2)
    _, c5 = process_signal(5)
    for v in vars_order:
        print(f"{v:<12} | {sign_res[v]:^11} | {c1[v]:>4} | {c2[v]:>4} | {c5[v]:>4}")
    print("\nПроверка корректности (soundness) на конкретных входах n = 1..24: ПРОЙДЕНА.")


if __name__ == "__main__":
    main()
