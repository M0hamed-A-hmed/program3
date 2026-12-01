import math as mt
import sympy as sp


def romberg_integration(f, a, b, max_iter=10, accuracy=3):
    # Transform integral from [a, b] to [0, 1]
    g = lambda t: (b - a) * f(a + (b - a) * t)

    t0 = 0.5 * (g(0) + g(1))
    print(f"T0 = {t0:.6f}")

    now = t0
    i = 1

    while i <= max_iter:
        sum_y = 0.0
        num_terms = int(mt.pow(2, i - 1))

        for j in range(num_terms):
            t_mid = (2 * (j + 1) - 1) / mt.pow(2, i)
            sum_y += g(t_mid)

        expression = (mt.pow(2, i - 1) * now + sum_y) / mt.pow(2, i)
        error = abs(expression - now)
        print(f"T{i} = {expression:.6f}  |  error = {error:.6f}")

        if error < mt.pow(10, -accuracy):
            return expression

        now = expression
        i += 1

    print("Warning: Max iterations reached before hitting target accuracy.")
    return now


if __name__ == "__main__":
    expr_str = input("Enter f(x) (e.g., exp(-x^2), x*ln(x), 2/(x^2+4)): ").replace("^", "**")
    a = float(input("Enter lower limit a: "))
    b = float(input("Enter upper limit b: "))
    max_iter = int(input("Enter max iterations (e.g., 10): "))
    accuracy = int(input("Enter accuracy digits (e.g., 3 for 10^-3): "))

    x = sp.Symbol("x")
    # Map 'e' to Euler's number so expressions like e^(-x^2) work alongside exp(-x^2)
    expr = sp.sympify(expr_str, locals={"e": sp.E})
    f = sp.lambdify(x, expr, modules=["math"])

    result = romberg_integration(f, a, b, max_iter, accuracy)
    print(f"\nThe value of the integral is: {result:.6f}")