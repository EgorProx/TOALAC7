from __future__ import annotations

import argparse
import sys
from typing import Callable

Func = Callable[..., int]

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def Z(*args: int) -> int:
    return 0


def S(x: int) -> int:
    if x < 0:
        raise ValueError("Аргумент функции следования S должен принадлежать N_0")
    return x + 1


def I(n: int, k: int) -> Func:
    if not (1 <= k <= n):
        raise ValueError(f"Некорректная проекция I^{n}_{k}")

    def proj(*args: int) -> int:
        if len(args) != n:
            raise TypeError(f"I^{n}_{k} ожидает {n} аргумент(а/ов), получено {len(args)}")
        return args[k - 1]

    return proj


def C(g: Func, *hs: Func) -> Func:
    def composed(*args: int) -> int:
        return g(*(h(*args) for h in hs))

    return composed


def R(g: Func, h: Func) -> Func:
    def rec(*args: int) -> int:
        if not args:
            raise TypeError("Оператор R требует минимум 1 аргумент")
        prefix = args[:-1]
        y = args[-1]
        if y < 0:
            raise ValueError("Параметр примитивной рекурсии y должен принадлежать N_0")
        acc = g(*prefix)
        step = 0
        while step != y:
            acc = h(*prefix, step, acc)
            step = S(step)
        return acc

    return rec


def M(g: Func, max_steps: int = 100_000) -> Func:
    def minimized(*args: int) -> int:
        y = 0
        while y != max_steps:
            if g(*args, y) == 0:
                return y
            y = S(y)
        raise OverflowError(f"Оператор минимизации не нашёл корень за {max_steps} шагов")

    return minimized


ONE_0 = C(S, Z)
add = R(I(1, 1), C(S, I(3, 3)))
mul = R(Z, C(add, I(3, 1), I(3, 3)))
pred = R(Z, I(2, 1))
monus = R(I(1, 1), C(pred, I(3, 3)))
sg = R(Z, C(S, Z))
nsg = R(ONE_0, Z)

xor_bit = C(
    add,
    C(mul, I(2, 1), C(nsg, I(2, 2))),
    C(mul, C(nsg, I(2, 1)), I(2, 2)),
)

if_zero = C(
    add,
    C(mul, C(nsg, I(3, 1)), I(3, 2)),
    C(mul, C(sg, I(3, 1)), I(3, 3)),
)

f_nat = C(mul, I(2, 1), C(S, I(2, 2)))

succ_z_mag = C(if_zero, I(2, 1), C(S, I(2, 2)), C(pred, I(2, 2)))
succ_z_sign = C(if_zero, I(2, 1), Z, C(sg, C(pred, I(2, 2))))
f_int_mag = C(mul, I(4, 2), C(succ_z_mag, I(4, 3), I(4, 4)))
f_int_sign = C(
    mul,
    C(sg, f_int_mag),
    C(xor_bit, I(4, 1), C(succ_z_sign, I(4, 3), I(4, 4))),
)


def encode_int(n: int) -> tuple[int, int]:
    if n < 0:
        return (1, -n)
    return (0, n)


def decode_int(sign: int, mag: int) -> int:
    return -mag if sign == 1 and mag != 0 else mag


def _product_exceeds_int32(x: int, y: int) -> bool:
    if y == INT32_MAX:
        return True
    y1 = y + 1
    if x == 0 or y1 == 0:
        return False
    neg = (x < 0) != (y1 < 0)
    ax, ay = abs(x), abs(y1)
    limit = (1 << 31) if neg else INT32_MAX
    acc = 0
    shifted = ax
    rem = ay
    while rem > 0:
        if rem & 1:
            acc += shifted
            if acc > limit:
                return True
        rem >>= 1
        if rem > 0:
            shifted <<= 1
            if shifted > limit:
                return True
    return False


def compute_f(x: int, y: int, *, check_int32: bool = True) -> int:
    if check_int32:
        if not (INT32_MIN <= x <= INT32_MAX) or not (INT32_MIN <= y <= INT32_MAX):
            raise OverflowError(
                f"Аргументы ({x}, {y}) выходят за границы int32 [{INT32_MIN}, {INT32_MAX}]"
            )
        if _product_exceeds_int32(x, y):
            raise OverflowError(
                f"Переполнение int32 при вычислении f({x}, {y}) = {x} * ({y} + 1)"
            )

    sx, mx = encode_int(x)
    sy, my = encode_int(y)
    if sx == 0 and sy == 0:
        return f_nat(mx, my)
    mag = f_int_mag(sx, mx, sy, my)
    sign = f_int_sign(sx, mx, sy, my)
    return decode_int(sign, mag)


def run_self_tests() -> None:
    cases = [
        (0, 0, 0),
        (0, 7, 0),
        (5, 0, 5),
        (3, 4, 15),
        (12, 9, 120),
        (-3, 4, -15),
        (7, -1, 0),
        (-7, -1, 0),
        (4, -5, -16),
        (-4, -5, 16),
        (-1, -2, 1),
        (100, -101, -10000),
    ]
    print("Тестирование примитивно-рекурсивного вычислителя f(x, y) = x * (y + 1):")
    print(f"{'x':>6} | {'y':>6} | {'f(x, y)':>10} | {'Ожидалось':>10} | Статус")
    print("-" * 52)
    for x, y, expected in cases:
        actual = compute_f(x, y)
        assert actual == expected, f"Ошибка для ({x}, {y}): получено {actual}, ожидалось {expected}"
        print(f"{x:>6} | {y:>6} | {actual:>10} | {expected:>10} | OK")

    overflow_cases = [(100_000, 30_000), (1, INT32_MAX), (INT32_MIN, 1)]
    print("\nПроверка ограничений компьютерных чисел (int32):")
    for x, y in overflow_cases:
        try:
            compute_f(x, y, check_int32=True)
            raise AssertionError(f"Ожидалось переполнение для ({x}, {y})")
        except OverflowError as exc:
            print(f"  f({x}, {y}) -> OverflowError: {exc}")

    diff_f_target = C(
        add,
        C(monus, C(f_nat, I(3, 1), I(3, 3)), I(3, 2)),
        C(monus, I(3, 2), C(f_nat, I(3, 1), I(3, 3))),
    )
    find_y = M(diff_f_target, max_steps=1000)
    assert find_y(3, 15) == 4
    assert find_y(5, 5) == 0
    print("\nПроверка оператора минимизации mu (поиск y: x * (y + 1) = target):")
    print(f"  mu y [3 * (y + 1) = 15] = {find_y(3, 15)}")
    print(f"  mu y [5 * (y + 1) = 5]  = {find_y(5, 5)}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Вычислитель f(x, y) = x * (y + 1) средствами примитивной и частичной рекурсии (Вариант 3)."
    )
    parser.add_argument("x", nargs="?", type=int, help="Аргумент x")
    parser.add_argument("y", nargs="?", type=int, help="Аргумент y")
    parser.add_argument("--test", action="store_true", help="Запустить набор контрольных примеров")
    parser.add_argument("--no-int32-limit", action="store_true", help="Отключить ограничение int32")
    args = parser.parse_args()

    if args.test or (args.x is None and args.y is None):
        run_self_tests()
        return

    if args.x is None or args.y is None:
        parser.error("Необходимо указать оба аргумента x и y (или флаг --test)")

    try:
        res = compute_f(args.x, args.y, check_int32=not args.no_int32_limit)
        print(f"f({args.x}, {args.y}) = {res}")
    except OverflowError as exc:
        print(f"Ошибка области значений: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
