"""Numerical integration core: parsing + the integration methods.

No Streamlit code lives here, so everything can be unit-tested on its own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

X = sp.Symbol("x")

# --------------------------------------------------------------------------
# Safe expression parsing
# --------------------------------------------------------------------------
_LOCALS = {
    "x": X, "e": sp.E, "pi": sp.pi,
    "exp": sp.exp, "ln": sp.log, "log": sp.log,
    "log10": lambda t: sp.log(t, 10), "log2": lambda t: sp.log(t, 2),
    "sqrt": sp.sqrt, "cbrt": sp.cbrt, "abs": sp.Abs,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "sec": sp.sec, "csc": sp.csc, "cot": sp.cot,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "asinh": sp.asinh, "acosh": sp.acosh, "atanh": sp.atanh,
}
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_CHARS_OK = re.compile(r"^[0-9A-Za-z_+\-*/^().,\s]*$")
_NUMBER = re.compile(r"\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+")
_NAME = re.compile(r"[A-Za-z_]\w*")


def parse_expression(text: str, allow_x: bool = True) -> sp.Expr:
    """Turn user text such as ``e^(-x^2)`` or ``x*ln(x)`` into a SymPy expression.

    Only whitelisted names are accepted (the app may be public, and SymPy's
    parser uses ``eval`` internally).
    """
    s = (text or "").strip()
    if not s:
        raise ValueError("Please enter an expression.")
    if not _CHARS_OK.match(s) or re.search(r"(?<!\d)\.(?!\d)", s):
        raise ValueError("The expression contains unsupported characters.")
    unknown = sorted({n for n in _NAME.findall(_NUMBER.sub(" ", s)) if n not in _LOCALS})
    if unknown:
        raise ValueError(f"Unknown name(s): {', '.join(unknown)}. Use x, e, pi, exp, ln, sin, sqrt, ...")
    try:
        expr = parse_expr(s, local_dict=dict(_LOCALS), transformations=_TRANSFORMS)
        expr = sp.sympify(expr)
    except Exception as exc:  # SyntaxError, TypeError, TokenError ...
        raise ValueError(f"Could not read the expression ({exc.__class__.__name__}). Check brackets and operators.") from None
    extra = expr.free_symbols - ({X} if allow_x else set())
    if extra:
        raise ValueError("Only the variable x is allowed in f(x); limits must be numbers (e.g. 0.5, pi/2).")
    return expr


def parse_bound(text: str) -> float:
    """Parse an integration limit such as ``0.5``, ``1/3`` or ``pi/2``."""
    val = complex(sp.N(parse_expression(text, allow_x=False)))
    if abs(val.imag) > 0 or not np.isfinite(val.real):
        raise ValueError(f"'{text}' is not a finite real number.")
    return float(val.real)


def make_function(expr: sp.Expr):
    """Vectorised, checked numeric function f(x) built from a SymPy expression."""
    raw = sp.lambdify(X, expr, modules="numpy")

    def f(x):
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            y = np.asarray(raw(x))
        if np.iscomplexobj(y):
            if np.all(np.abs(y.imag) <= 1e-12 * (1 + np.abs(y.real))):
                y = y.real
            else:
                bad = x[np.argmax(np.abs(y.imag))] if x.ndim else x
                raise ValueError(f"f(x) is not real-valued at x = {float(bad):.6g}.")
        y = np.array(np.broadcast_to(y.astype(float), x.shape))
        bad = ~np.isfinite(y)
        if bad.any():
            raise ValueError(
                f"f(x) is undefined or infinite at x = {float(x[bad][0]):.6g}. "
                "Closed Newton-Cotes rules and Romberg evaluate the end-points; "
                "for end-point singularities try Gauss-Legendre."
            )
        return y

    return f


def reference_value(expr: sp.Expr, a: float, b: float) -> float | None:
    """High-precision reference (mpmath adaptive quadrature) used to check results."""
    try:
        import mpmath

        mpmath.mp.dps = 30
        g = sp.lambdify(X, expr, modules="mpmath")
        return float(mpmath.quad(lambda t: g(t), [a, b]))
    except Exception:
        return None


# --------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------
@dataclass
class Result:
    value: float
    method: str
    n: int | None = None
    h: float | None = None
    table: pd.DataFrame | None = None
    segments: pd.DataFrame | None = None
    converged: bool | None = None
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Composite Newton-Cotes rules
# --------------------------------------------------------------------------
def _coef_trap(n: int) -> np.ndarray:
    c = np.full(n + 1, 2.0)
    c[[0, -1]] = 1
    return c


def _coef_s13(n: int) -> np.ndarray:  # n even
    c = np.empty(n + 1)
    c[0::2], c[1::2] = 2, 4
    c[[0, -1]] = 1
    return c


def _coef_s38(n: int) -> np.ndarray:  # n multiple of 3
    c = np.full(n + 1, 3.0)
    c[0::3] = 2
    c[[0, -1]] = 1
    return c


def _check_n(n: int, minimum: int = 1) -> int:
    if int(n) != n or n < minimum:
        raise ValueError(f"n must be an integer >= {minimum}.")
    return int(n)


def _composite(name, f, a, b, n, parts) -> tuple[Result, np.ndarray, np.ndarray, float]:
    """parts = [(column label, factor of h, coefficient array)]."""
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    fx = f(x)
    w = sum(fac * h * c for _, fac, c in parts)
    contrib = w * fx
    data = {"i": np.arange(n + 1), "x_i": x, "f(x_i)": fx}
    for label, _, c in parts:
        data[label] = c.astype(int)
    data["Contribution w_i·f(x_i)"] = contrib
    return Result(float(np.sum(contrib)), name, n, h, pd.DataFrame(data)), x, fx, h


def trapezoidal(f, a, b, n) -> Result:
    n = _check_n(n)
    return _composite("Composite Trapezoidal", f, a, b, n, [("Coefficient", 1 / 2, _coef_trap(n))])[0]


def simpson13(f, a, b, n) -> Result:
    n = _check_n(n, 2)
    if n % 2:
        raise ValueError("Simpson 1/3 needs an even n. Use the 'Mixed Simpson' method for odd n.")
    return _composite("Composite Simpson 1/3", f, a, b, n, [("Coefficient", 1 / 3, _coef_s13(n))])[0]


def simpson38(f, a, b, n) -> Result:
    n = _check_n(n, 3)
    if n % 3:
        raise ValueError("Simpson 3/8 needs n to be a multiple of 3. Use the 'Mixed Simpson' method for other n.")
    return _composite("Composite Simpson 3/8", f, a, b, n, [("Coefficient", 3 / 8, _coef_s38(n))])[0]


def mixed_simpson(f, a, b, n, block: str = "last") -> Result:
    """Simpson 1/3 on as many pairs as possible, plus ONE Simpson 3/8 block when n is odd.

    n even -> pure 1/3.  n odd (>=3) -> 3 sub-intervals use 3/8, the other n-3 use 1/3.
    ``block`` = "last" (3/8 on the last three sub-intervals, as in the lecture example)
    or "first".
    """
    n = _check_n(n, 2)
    if n % 2 == 0:
        segs = [(0, n, "1/3")]
    elif n == 3:
        segs = [(0, 3, "3/8")]
    elif block == "first":
        segs = [(0, 3, "3/8"), (3, n, "1/3")]
    else:
        segs = [(0, n - 3, "1/3"), (n - 3, n, "3/8")]

    c13, c38 = np.zeros(n + 1), np.zeros(n + 1)
    for s, e, rule in segs:
        if rule == "1/3":
            c13[s : e + 1] += _coef_s13(e - s)
        else:
            c38[s : e + 1] += _coef_s38(e - s)

    parts = []
    if c13.any():
        parts.append(("Coef (1/3 rule)", 1 / 3, c13))
    if c38.any():
        parts.append(("Coef (3/8 rule)", 3 / 8, c38))
    res, x, fx, h = _composite("Mixed Simpson (1/3 + 3/8)", f, a, b, n, parts)

    rows = []
    for s, e, rule in segs:
        fac, c = (1 / 3, _coef_s13(e - s)) if rule == "1/3" else (3 / 8, _coef_s38(e - s))
        rows.append({
            "Rule": f"Simpson {rule}", "From i": s, "To i": e, "x from": x[s], "x to": x[e],
            "Sub-intervals": e - s, "Partial integral": float(fac * h * np.dot(c, fx[s : e + 1])),
        })
    res.segments = pd.DataFrame(rows)
    if n % 2:
        res.notes.append(f"n = {n} is odd, so one Simpson 3/8 block (3 sub-intervals) is combined with Simpson 1/3.")
    else:
        res.notes.append(f"n = {n} is even, so Simpson 1/3 alone covers every sub-interval.")
    return res


# --------------------------------------------------------------------------
# Gauss-Legendre
# --------------------------------------------------------------------------
def gauss_legendre(f, a, b, m: int) -> Result:
    m = _check_n(m, 1)
    t, w = np.polynomial.legendre.leggauss(m)
    x = 0.5 * (b - a) * t + 0.5 * (a + b)
    fx = f(x)
    contrib = 0.5 * (b - a) * w * fx
    table = pd.DataFrame({"k": np.arange(1, m + 1), "t_k": t, "Weight w_k": w, "x_k": x,
                          "f(x_k)": fx, "Contribution": contrib})
    return Result(float(np.sum(contrib)), f"Gauss-Legendre ({m}-point)", table=table)


# --------------------------------------------------------------------------
# Romberg
# --------------------------------------------------------------------------
def romberg(f, a, b, accuracy: int = 3, max_iter: int = 10) -> Result:
    """Romberg integration with Richardson extrapolation.

    R(k,0) = trapezoid with 2^k sub-intervals;
    R(k,j) = R(k,j-1) + (R(k,j-1) - R(k-1,j-1)) / (4^j - 1).
    Stops when |R(k,k) - R(k-1,k-1)| < 10^-accuracy.
    """
    if accuracy < 1 or max_iter < 1:
        raise ValueError("accuracy and max iterations must be >= 1.")
    tol = 10.0 ** (-accuracy)
    ends = f(np.array([a, b]))
    R = [[0.5 * (b - a) * (ends[0] + ends[1])]]
    errors: list[float | None] = [None]
    status = [""]
    converged = False
    for k in range(1, max_iter + 1):
        h = (b - a) / 2**k
        mids = a + h * (2 * np.arange(1, 2 ** (k - 1) + 1) - 1)
        row = [0.5 * R[k - 1][0] + h * float(np.sum(f(mids)))]
        for j in range(1, k + 1):
            row.append(row[j - 1] + (row[j - 1] - R[k - 1][j - 1]) / (4**j - 1))
        R.append(row)
        err = abs(row[k] - R[k - 1][k - 1])
        errors.append(err)
        if err < tol:
            status.append(f"✔ error < 10^-{accuracy}: stop")
            converged = True
            break
        status.append("")

    kmax = len(R) - 1
    rows = []
    for k, row in enumerate(R):
        d = {"k": k, "Intervals (2^k)": 2**k, "h": (b - a) / 2**k}
        for j in range(kmax + 1):
            d[f"R(k,{j})"] = row[j] if j < len(row) else np.nan
        d["Error |R(k,k) - R(k-1,k-1)|"] = np.nan if errors[k] is None else errors[k]
        d["Status"] = status[k]
        rows.append(d)
    res = Result(float(R[-1][-1]), "Romberg", n=2**kmax, h=(b - a) / 2**kmax,
                 table=pd.DataFrame(rows), converged=converged)
    res.notes.append(
        f"Target accuracy 10^-{accuracy} reached after k = {kmax} step(s) ({2**kmax} sub-intervals)." if converged
        else f"Maximum of {max_iter} iterations reached before error < 10^-{accuracy}."
    )
    return res
