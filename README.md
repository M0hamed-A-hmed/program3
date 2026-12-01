# ∫ Numerical Integration Solver (Streamlit)

Type a definite integral, choose a method, and the solution appears with its full working table.

| Method | Notes |
|---|---|
| Composite Trapezoidal | any n ≥ 1 |
| Composite Simpson 1/3 | n must be even |
| Composite Simpson 3/8 | n must be a multiple of 3 |
| **Mixed Simpson (1/3 + 3/8)** | any n ≥ 2. Even n → 1/3 only. Odd n → one 3/8 block (3 sub-intervals, first or last) + 1/3 on the rest |
| Gauss-Legendre | 2 – 10 points |
| Romberg | accuracy field (stop when error < 10^-d), max iterations, full R(k,j) table with the error at every step |

Each result is compared with a high-precision mpmath reference value (can be switched off in the sidebar).

 
