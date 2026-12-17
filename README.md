Министерство науки и высшего образования РФ

Федеральное государственное автономное образовательное учреждение высшего образования

**«СИБИРСКИЙ ФЕДЕРАЛЬНЫЙ УНИВЕРСИТЕТ»**

Институт космических и информационных технологий

Кафедра программной инженерии

---

# ОТЧЁТ №7

### по практической работе на тему «Исчисления и абстрактная интерпретация»

*(Теория автоматов, языков и вычислений)*

---

Преподаватель — В. Н. Мымликов

Студент — Е. М. Прохорович, гр. КИ24-16/1Б

Красноярск 2026

<!-- pagebreak -->

## 1 Цель работы и постановка задачи

**Цель работы** — исследование проблем вычислимости без использования абстрактной машины Тьюринга.

**Вариант задания — № 3.**

1. **Часть 1 (примитивная и частичная рекурсия):** произвести программную реализацию вычислителя заданной математической функции

$$f(x, y) = x \cdot (y + 1), \quad x, y \in \mathbb{Z}$$

   исключительно средствами примитивной и (или) частичной рекурсии с учётом ограничений компьютерных чисел (32-битный знаковый тип $[-2^{31},\; 2^{31} - 1]$) и привести примеры выполнения вычислений.

2. **Часть 2 (абстрактная интерпретация):** используя метод абстрактной интерпретации, для произвольной программной процедуры с количеством строк кода без учёта комментариев не менее 10 определить знаки всех переменных.

---

## 2 Исходный код программной реализации заданной функции

### 2.1 Формальное построение

В исчислении рекурсивных функций над $\mathbb{N}_0 = \{0, 1, 2, \dots\}$ примитивно-рекурсивные функции строятся из трёх базисных функций — нулевой $Z(x_1, \dots, x_n) = 0$, следования $S(x) = x + 1$ и проекций $I^n_k(x_1, \dots, x_n) = x_k$ — с помощью операторов суперпозиции $C(g, h_1, \dots, h_m)$ и примитивной рекурсии $R(g, h)$:

$$f(\vec{x}, 0) = g(\vec{x}), \qquad f(\vec{x}, y + 1) = h(\vec{x}, y, f(\vec{x}, y)).$$

Для частичной рекурсии дополнительно реализован оператор минимизации $M(g)(\vec{x}) = \mu y\,[g(\vec{x}, y) = 0]$.

Через базисные функции и операторы $C, R$ определены:

1. $\mathrm{add} = R(I^1_1,\; C(S, I^3_3))$ — сложение $x + y$;
2. $\mathrm{mul} = R(Z,\; C(\mathrm{add}, I^3_1, I^3_3))$ — умножение $x \cdot y$;
3. $\mathrm{pred} = R(Z, I^2_1)$, $\mathrm{monus} = R(I^1_1,\; C(\mathrm{pred}, I^3_3))$ — предшественник и усечённое вычитание;
4. $\mathrm{sg} = R(Z, C(S, Z))$, $\overline{\mathrm{sg}} = R(C(S, Z), Z)$, $\mathrm{xor}$, $\mathrm{if\_zero}$ — вспомогательные предикаты;
5. $f_{\mathbb{N}}(x, y) = x \cdot (y + 1) = C(\mathrm{mul},\; I^2_1,\; C(S, I^2_2))$ — целевая функция на $\mathbb{N}_0$.

Для работы со всеми целыми числами $\mathbb{Z}$ каждое число кодируется парой $(s, m) \in \{0, 1\} \times \mathbb{N}_0$, где $s = 0$ при $z \ge 0$, $s = 1$ при $z < 0$, $m = |z|$ (для нуля $(0, 0)$). Тогда прибавление единицы к $(s_y, m_y)$ и вычисление знака и модуля $x \cdot (y + 1)$ задаются примитивно-рекурсивно:

$$\mathrm{succ}_{\mathbb{Z}}^{\mathrm{mag}}(s_y, m_y) = \mathrm{if\_zero}(s_y,\; S(m_y),\; \mathrm{pred}(m_y)), \qquad \mathrm{succ}_{\mathbb{Z}}^{\mathrm{sign}}(s_y, m_y) = \mathrm{if\_zero}(s_y,\; 0,\; \mathrm{sg}(\mathrm{pred}(m_y))),$$

$$m_{\mathrm{res}} = \mathrm{mul}(m_x,\; \mathrm{succ}_{\mathbb{Z}}^{\mathrm{mag}}(s_y, m_y)), \qquad s_{\mathrm{res}} = \mathrm{mul}(\mathrm{sg}(m_{\mathrm{res}}),\; \mathrm{xor}(s_x,\; \mathrm{succ}_{\mathbb{Z}}^{\mathrm{sign}}(s_y, m_y))).$$

Над 32-битным компьютерным типом `int32` ($[-2^{31}, 2^{31} - 1]$) функция становится частичной: при выходе аргументов или результата за допустимые границы возбуждается исключение `OverflowError`.

### 2.2 Полный исходный код (`pr_functions.py`)

```python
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
```

---

## 3 Примеры работы программной реализации

Результаты запуска `python pr_functions.py --test` и одиночных вызовов из командной строки:

| $x$ | $y$ | $f(x, y) = x \cdot (y + 1)$ | Пояснение | Статус |
| ---: | ---: | ---: | --- | :---: |
| `0` | `0` | `0` | граничный случай $0 \cdot 1$ | OK |
| `0` | `7` | `0` | нулевое основание $x = 0$ | OK |
| `5` | `0` | `5` | $y = 0 \Rightarrow f(x, 0) = x$ | OK |
| `3` | `4` | `15` | положительные аргументы ($f_{\mathbb{N}}$) | OK |
| `12` | `9` | `120` | положительные аргументы ($f_{\mathbb{N}}$) | OK |
| `-3` | `4` | `-15` | отрицательный $x$, положительный $y$ | OK |
| `7` | `-1` | `0` | $y = -1 \Rightarrow y + 1 = 0$ | OK |
| `-7` | `-1` | `0` | отрицательный $x$ при $y = -1$ | OK |
| `4` | `-5` | `-16` | положительный $x$, $y + 1 = -4 < 0$ | OK |
| `-4` | `-5` | `16` | произведение отрицательных: $(-4) \cdot (-4)$ | OK |
| `-1` | `-2` | `1` | минимальное произведение отрицательных | OK |
| `100` | `-101` | `-10000` | $100 \cdot (-100)$ | OK |
| `100000` | `30000` | `OverflowError` | выход за `INT32_MAX` ($3{,}0001 \cdot 10^9 > 2^{31} - 1$) | OK |
| `1` | `2147483647` | `OverflowError` | переполнение при $y + 1$ в `int32` | OK |
| `-2147483648` | `1` | `OverflowError` | выход за `INT32_MIN` ($-2^{32} < -2^{31}$) | OK |

Также проверена работа оператора минимизации $M$ для обратной задачи поиска $y$ по заданным $x$ и значению функции: $\mu y\,[3 \cdot (y + 1) = 15] = 4$ и $\mu y\,[5 \cdot (y + 1) = 5] = 0$.

![Результаты работы вычислителя (часть 1)](screenshots/part1_run.png)

---

## 4 Результаты применения метода абстрактной интерпретации к программной процедуре

### 4.1 Анализируемая программная процедура

Для статического анализа выбрана процедура `process_signal(n)` (18 строк кода без комментариев, при минимальном требовании 10 строк). По условию на вход подаётся произвольное целое положительное число $n > 0$ (то есть точное число неизвестно, известен только его знак `+`):

```python
def process_signal(n: int) -> int:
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
    return total
```

В процедуре используются все основные конструкции императивной программы: начальные присваивания, цикл `while` с неизвестным числом повторений, условный оператор `if / else` и арифметические выражения со сложением и умножением.

### 4.2 Абстрактный домен знаков и правила вычисления

Метод абстрактной интерпретации позволяет определить знаки всех переменных **без запуска программы на всех возможных входах**. Вместо конкретных чисел каждой переменной сопоставляется одно из пяти абстрактных значений домена знаков:

| Обозначение в отчёте и коде | Смысл | Какие реальные числа этому соответствуют |
| :---: | --- | --- |
| `BOT` ($\bot$) | Не определено | Переменная ещё не получила значение (или ветка кода недостижима) |
| `-` | Строго отрицательное | Любое целое число $< 0$ |
| `0` | Ноль | Только число `0` |
| `+` | Строго положительное | Любое целое число $> 0$ |
| `TOP` ($\top$) | Знак неизвестен | Может быть любым целым числом (`-`, `0` или `+`) |

Арифметические операции над знаками задаются следующими правилами.

**Правило 1 — сложение двух знаков (`a + b`):**

| Первый \ Второй | `-` | `0` | `+` | `TOP` |
| :---: | :---: | :---: | :---: | :---: |
| **`-`** | `-` | `-` | `TOP` | `TOP` |
| **`0`** | `-` | `0` | `+` | `TOP` |
| **`+`** | `TOP` | `+` | `+` | `TOP` |
| **`TOP`** | `TOP` | `TOP` | `TOP` | `TOP` |

Если складываются числа одинакового знака, знак сохраняется (`+` + `+` = `+`, `-` + `-` = `-`). Прибавление `0` не меняет знак. Если складываются `+` и `-` (или участвует `TOP`), знак результата предсказать нельзя, поэтому ставится `TOP`.

**Правило 2 — умножение двух знаков (`a * b`):**

| Первый \ Второй | `-` | `0` | `+` | `TOP` |
| :---: | :---: | :---: | :---: | :---: |
| **`-`** | `+` | `0` | `-` | `TOP` |
| **`0`** | `0` | `0` | `0` | `0` |
| **`+`** | `-` | `0` | `+` | `TOP` |
| **`TOP`** | `TOP` | `0` | `TOP` | `TOP` |

Умножение на `0` всегда даёт `0` (даже если второй множитель `TOP`). Одинаковые знаки дают `+`, разные дают `-`.

**Правило 3 — объединение двух веток выполнения (join):**
Когда к одной точке программы можно прийти двумя путями (после `if` и `else`, либо на входе в цикл `while` — до первой итерации и после выполнения тела цикла), знаки одной и той же переменной из обеих веток объединяются по простому правилу:
- если в обеих ветках знак **совпадает** (например, `-` и `-`), остаётся этот же знак (`-`);
- если знаки **разные** (например, `+` и `-`), результатом становится `TOP` (знак неизвестен);
- если в одной ветке переменная не определена (`BOT`), берётся знак из второй ветки.

### 4.3 Пошаговая трассировка абстрактной интерпретации

Ниже показано, как меняются абстрактные знаки всех переменных от начала до конца процедуры. Символ `—` означает, что переменная на данном шаге ещё не объявлена (`BOT`).

| Этап выполнения | `n` | `acc` | `step` | `bias` | `i` | `delta` | `penalty` | `offset` | `scaled` | `zero_chk` | `total` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Вход (`n > 0`) | `+` | — | — | — | — | — | — | — | — | — | — |
| После инициализации (`acc=2, step=2, bias=-4, i=1`) | `+` | `+` | `+` | `-` | `+` | — | — | — | — | — | — |
| Тело цикла `while` (итерация 1: `acc+step`, `i+1`) | `+` | `+` | `+` | `-` | `+` | — | — | — | — | — | — |
| Объединение входа цикла и итерации 1 (неподвижная точка) | `+` | `+` | `+` | `-` | `+` | — | — | — | — | — | — |
| После `delta = acc + bias` | `+` | `+` | `+` | `-` | `+` | `TOP` | — | — | — | — | — |
| Ветка `if delta > 0` (`penalty=-2, offset=4`) | `+` | `+` | `+` | `-` | `+` | `+` | `-` | `+` | — | — | — |
| Ветка `else` (`penalty=-6, offset=-4`) | `+` | `+` | `+` | `-` | `+` | `TOP` | `-` | `-` | — | — | — |
| После слияния веток `if` и `else` | `+` | `+` | `+` | `-` | `+` | `TOP` | `-` | `TOP` | — | — | — |
| После `scaled = acc * penalty` | `+` | `+` | `+` | `-` | `+` | `TOP` | `-` | `TOP` | `-` | — | — |
| После `zero_chk = 0 * acc` | `+` | `+` | `+` | `-` | `+` | `TOP` | `-` | `TOP` | `-` | `0` | — |
| После `total = scaled + offset` (итог) | `+` | `+` | `+` | `-` | `+` | `TOP` | `-` | `TOP` | `-` | `0` | `TOP` |

### 4.4 Подробный разбор знака каждой переменной

1. **Переменная `n` → итоговый знак `+`:**
   Входной параметр процедуры. По предусловию $n > 0$ (строго положительное число). Внутри процедуры `n` не изменяется, поэтому её знак остаётся `+` на всём протяжении работы программы.

2. **Переменная `step` → итоговый знак `+`:**
   Инициализируется положительной константой `2` (`+`) и больше нигде не перезаписывается.

3. **Переменная `bias` → итоговый знак `-`:**
   Инициализируется отрицательной константой `-4` (`-`) и далее используется только на чтение.

4. **Переменная `acc` → итоговый знак `+`:**
   До цикла получает значение `2` (`+`). Внутри цикла `while i < n` выполняется `acc = acc + step`. Так как до цикла `acc = +` и `step = +`, после одной итерации получаем `+` + `+` = `+`. Объединяем состояние до цикла (`+`) и после итерации (`+`) — снова получается `+`. Поскольку состояние не изменилось, достигнута **неподвижная точка**: сколько бы итераций цикла ни выполнилось (0, 1 или 1000), `acc` гарантированно останется строго положительной.

5. **Переменная `i` → итоговый знак `+`:**
   До цикла получает значение `1` (`+`). Внутри цикла выполняется `i = i + 1` (`+` + `+` = `+`). После объединения со значением до цикла (`+` и `+`) знак не меняется — неподвижная точка достигнута за 1 итерацию, итоговый знак `+`.

6. **Переменная `delta` → итоговый знак `TOP` (неизвестен):**
   Вычисляется по формуле `delta = acc + bias`. Поскольку `acc = +`, а `bias = -`, мы складываем положительное и отрицательное числа. По таблице сложения `+` + `-` = `TOP`. Это полностью подтверждается конкретными запусками: при `n = 1` получаем `delta = -2` (минус), при `n = 2` получаем `delta = 0` (ноль), при `n = 5` получаем `delta = 6` (плюс). Поэтому единого знака у `delta` нет.

7. **Переменная `penalty` → итоговый знак `-`:**
   Присваивается внутри условного оператора `if delta > 0 / else`. Так как `delta = TOP`, заранее неизвестно, какая ветка выполнится, поэтому анализируются обе:
   - в ветке `if`: `penalty = -2` → знак `-`;
   - в ветке `else`: `penalty = -6` → знак `-`.
   При слиянии обеих веток знаки совпадают (`-` и `-`), следовательно, после выхода из `if / else` переменная `penalty` гарантированно строго отрицательна (`-`).

8. **Переменная `offset` → итоговый знак `TOP` (неизвестен):**
   Также присваивается в обеих ветках `if / else`:
   - в ветке `if`: `offset = 4` → знак `+`;
   - в ветке `else`: `offset = -4` → знак `-`.
   При слиянии веток знаки различаются (`+` и `-`), поэтому после `if / else` итоговый знак равен `TOP`. На практике при `n = 1` и `n = 2` получается `-4` (минус), а при `n = 5` получается `+4` (плюс).

9. **Переменная `scaled` → итоговый знак `-`:**
   Вычисляется как произведение `scaled = acc * penalty`. К этой строке известно, что `acc = +`, а `penalty = -`. По правилу умножения знаков `+` * `-` = `-`. Таким образом, `scaled` всегда строго отрицательна при любом `n > 0` (например, `-12`, `-24`, `-20`).

10. **Переменная `zero_chk` → итоговый знак `0`:**
    Вычисляется как `zero_chk = 0 * acc`. Умножение константы `0` на любое значение (`+`) по правилам домена знаков всегда даёт ровно `0`.

11. **Переменная `total` → итоговый знак `TOP` (неизвестен):**
    Вычисляется как `total = scaled + offset`, где `scaled = -`, а `offset = TOP`. В домене знаков сумма отрицательного числа с числом неизвестного знака (`-` + `TOP`) даёт `TOP`. При реальных запусках (`n = 1..24`) значения `total` оказываются отрицательными (`-16`, `-28`, `-16`), но домен знаков не хранит модули чисел и потому не может доказать, что `|scaled| > |offset|` — вместо этого он выдаёт безопасную (консервативную) оценку `TOP`, не нарушая корректность (*soundness*).

### 4.5 Сводная таблица результатов и проверка на конкретных входах

| Переменная | Итоговый знак | Формула / источник знака | Значение при `n = 1` | Значение при `n = 2` | Значение при `n = 5` |
| --- | :---: | --- | ---: | ---: | ---: |
| `n` | `+` | предусловие `n > 0` | `1` (`+`) | `2` (`+`) | `5` (`+`) |
| `acc` | `+` | неподвижная точка цикла: `+` + `+` = `+` | `2` (`+`) | `4` (`+`) | `10` (`+`) |
| `step` | `+` | константа `2` | `2` (`+`) | `2` (`+`) | `2` (`+`) |
| `bias` | `-` | константа `-4` | `-4` (`-`) | `-4` (`-`) | `-4` (`-`) |
| `i` | `+` | неподвижная точка цикла: `+` + `+` = `+` | `1` (`+`) | `2` (`+`) | `5` (`+`) |
| `delta` | `TOP` | `acc + bias` = `+` + `-` = `TOP` | `-2` (`-`) | `0` (`0`) | `6` (`+`) |
| `penalty` | `-` | слияние `if` (`-`) и `else` (`-`) = `-` | `-6` (`-`) | `-6` (`-`) | `-2` (`-`) |
| `offset` | `TOP` | слияние `if` (`+`) и `else` (`-`) = `TOP` | `-4` (`-`) | `-4` (`-`) | `4` (`+`) |
| `scaled` | `-` | `acc * penalty` = `+` * `-` = `-` | `-12` (`-`) | `-24` (`-`) | `-20` (`-`) |
| `zero_chk` | `0` | `0 * acc` = `0` * `+` = `0` | `0` (`0`) | `0` (`0`) | `0` (`0`) |
| `total` | `TOP` | `scaled + offset` = `-` + `TOP` = `TOP` | `-16` (`-`) | `-28` (`-`) | `-16` (`-`) |

Для всех 24 проверочных запусков (`n = 1..24`) в функции `check_soundness` подтверждено, что реальный знак каждой переменной полностью согласуется с вычисленным абстрактным знаком.

### 4.6 Исходный код анализатора (`abstract_interp.py`)

```python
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
```

![Результаты абстрактной интерпретации (часть 2)](screenshots/part2_run.png)

---

## 5 Заключение

В ходе практической работы № 7 исследованы вычислимость в исчислении рекурсивных функций и статический анализ программ методом абстрактной интерпретации:

1. Для варианта № 3 реализован вычислитель $f(x, y) = x \cdot (y + 1)$ (`pr_functions.py`) исключительно средствами примитивной и частичной рекурсии ($Z, S, I^n_k, C, R, M$) с поддержкой целых чисел $\mathbb{Z}$ через представление `(sign, magnitude)` и контролем границ 32-битного компьютерного целого `int32`.
2. Для процедуры `process_signal(n)` (18 строк кода без комментариев) выполнен анализ в домене знаков (`abstract_interp.py`): определены точные знаки 8 из 11 переменных (`+`, `-`, `0`) и безопасная оценка `TOP` для 3 переменных (`delta`, `offset`, `total`). Корректность (*soundness*) подтверждена на конкретных запусках $n = 1, \dots, 24$.
