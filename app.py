import pandas as pd
import streamlit as st
import sympy as sp

from numerics import (gauss_legendre, make_function, mixed_simpson, parse_bound, parse_expression,
                      reference_value, romberg, simpson13, simpson38, trapezoidal)

st.set_page_config(page_title="Numerical Integration Solver", page_icon="∫", layout="wide")

TRAP, ROMB, S13, S38, MIXED, GAUSS = (
    "Composite Trapezoidal", "Romberg", "Composite Simpson 1/3",
    "Composite Simpson 3/8", "Mixed Simpson (1/3 + 3/8)", "Gauss-Legendre quadrature",
)

FORMULAS = {
    TRAP: r"I \approx \frac{h}{2}\Big[f_0 + 2\sum_{i=1}^{n-1} f_i + f_n\Big],\quad h=\frac{b-a}{n}",
    S13: r"I \approx \frac{h}{3}\Big[f_0 + 4\!\!\sum_{i\ \mathrm{odd}}\! f_i + 2\!\!\sum_{i\ \mathrm{even}}\! f_i + f_n\Big]"
         r"\quad (n\ \text{even})",
    S38: r"I \approx \frac{3h}{8}\Big[f_0 + 3\!\!\sum_{i\not\equiv 0\,(3)}\! f_i + 2\!\!\sum_{i\equiv 0\,(3)}\! f_i + f_n\Big]"
         r"\quad (n\ \text{multiple of }3)",
    MIXED: r"I \approx \frac{h}{3}\big[f_0+4f_1+2f_2+\dots+f_{m}\big] + \frac{3h}{8}\big[f_m+3f_{m+1}+3f_{m+2}+f_{n}\big]"
           r"\quad (n=m+3\ \text{odd})",
    GAUSS: r"I \approx \frac{b-a}{2}\sum_{k=1}^{m} w_k\, f\!\Big(\tfrac{b-a}{2}t_k+\tfrac{a+b}{2}\Big)",
    ROMB: r"R_{k,0}=T(2^k),\qquad R_{k,j}=R_{k,j-1}+\frac{R_{k,j-1}-R_{k-1,j-1}}{4^j-1},"
          r"\qquad \text{stop when } |R_{k,k}-R_{k-1,k-1}|<10^{-d}",
}


def show_table(df: pd.DataFrame, decimals: int):
    fmt = {}
    for c in df.columns:
        if df[c].dtype.kind == "f":
            fmt[c] = "{:.3e}" if c.startswith("Error") else f"{{:.{decimals}f}}"
    st.dataframe(df.style.format(fmt, na_rep="—"), hide_index=True)


# ------------------------------------------------------------------ header
st.title("∫ Numerical Integration Solver")
st.caption("Enter a definite integral, pick a method, and the solution appears below.")

with st.sidebar:
    st.header("Method")
    method = st.selectbox("Choose a method", [TRAP, ROMB, S13, S38, MIXED, GAUSS], index=4)
    decimals = st.slider("Decimals shown", 4, 12, 8)
    show_ref = st.checkbox("Compare with a high-precision reference", value=True)
    with st.expander("Input tips"):
        st.markdown(
            "- Powers: `x^2` or `x**2`; multiplication: `2*x` or `2x`\n"
            "- `e^(-x^2)`, `exp(-x^2)`, `ln(x)` (natural log), `log10(x)`, `sqrt(x)`, `abs(x)`\n"
            "- `sin`, `cos`, `tan`, `asin`, `sinh`, … and the constants `pi`, `e`\n"
            "- Limits can be expressions too: `pi/2`, `1/3`"
        )

c1, c2, c3 = st.columns([3, 1, 1])
fx_text = c1.text_input("f(x)", value="e^(-x^2)")
a_text = c2.text_input("Lower limit a", value="0")
b_text = c3.text_input("Upper limit b", value="0.5")

# ------------------------------------------------------------------ parse inputs
try:
    expr = parse_expression(fx_text)
    a, b = parse_bound(a_text), parse_bound(b_text)
    if a == b:
        raise ValueError("The limits a and b must be different.")
    f = make_function(expr)
except ValueError as err:
    st.error(str(err))
    st.stop()

lo, hi = (sp.latex(parse_expression(t, allow_x=False)) for t in (a_text, b_text))
st.latex(rf"\int_{{{lo}}}^{{{hi}}} {sp.latex(expr)}\,dx")

# ------------------------------------------------------------------ method parameters
st.subheader(method)
n = m = None
block = "last"
accuracy, max_iter = 3, 10

if method in (TRAP, S13, S38, MIXED):
    cols = st.columns(2)
    n = int(cols[0].number_input("Number of sub-intervals n", min_value=1, max_value=1_000_000, value=6, step=1))
    if method == MIXED:
        choice = cols[1].radio("When n is odd, put the Simpson 3/8 block on the…",
                               ["last 3 sub-intervals", "first 3 sub-intervals"], horizontal=True)
        block = "last" if choice.startswith("last") else "first"
elif method == GAUSS:
    m = int(st.selectbox("Number of Gauss points", list(range(2, 11)), index=1))
elif method == ROMB:
    cols = st.columns(2)
    accuracy = int(cols[0].number_input("Accuracy: stop when error < 10^-d, d =", min_value=1, max_value=12, value=3, step=1))
    max_iter = int(cols[1].number_input("Maximum iterations", min_value=1, max_value=20, value=10, step=1))
    st.caption(f"Target error: {10.0 ** -accuracy:g}")

st.latex(FORMULAS[method])

# ------------------------------------------------------------------ solve
try:
    if method == TRAP:
        res = trapezoidal(f, a, b, n)
    elif method == S13:
        res = simpson13(f, a, b, n)
    elif method == S38:
        res = simpson38(f, a, b, n)
    elif method == MIXED:
        res = mixed_simpson(f, a, b, n, block)
    elif method == GAUSS:
        res = gauss_legendre(f, a, b, m)
    else:
        res = romberg(f, a, b, accuracy, max_iter)
except ValueError as err:
    st.error(str(err))
    st.stop()

st.divider()
st.subheader("Solution")
ref = reference_value(expr, a, b) if show_ref else None
k1, k2, k3 = st.columns(3)
k1.metric("Approximate value of the integral", f"{res.value:.{decimals}f}")
if ref is not None:
    k2.metric("Reference value (mpmath)", f"{ref:.{decimals}f}")
    k3.metric("Absolute error vs reference", f"{abs(res.value - ref):.3e}")
elif show_ref:
    st.caption("A reference value could not be computed for this integral.")

if res.h is not None and method != ROMB:
    st.write(f"**n** = {res.n},  **h** = (b − a)/n = {res.h:.10g}")
for note in res.notes:
    (st.warning if res.converged is False else st.info)(note)

if res.segments is not None:
    st.markdown("**How the interval is split**")
    show_table(res.segments, decimals)

if method == ROMB:
    st.markdown("**Romberg table (one row per step, with the error at every step)**")
    show_table(res.table, decimals)
elif method == GAUSS:
    st.markdown("**Nodes, weights and contributions**")
    show_table(res.table, decimals)
else:
    st.markdown("**Nodes, coefficients and contributions** (the contributions add up to the result)")
    if res.n <= 2000:
        show_table(res.table, decimals)
    else:
        st.caption("Table hidden for n > 2000 to keep the page fast; the result above is still exact for this n.")
