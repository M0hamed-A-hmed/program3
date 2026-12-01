import math as mt
import sympy as sp

global a,b
 
def quadrature(t) :
  
  T=((b-a)*(t+1)*.5)+a
  x = sp.Symbol("x")
  f = sp.lambdify(x, sp.sympify(expr_str, locals={"e": sp.E}), modules=["math"])
  return .5*(b-a)*f(T)
expr_str = input("Enter f(x):Enter f(x) (e.g., exp(-x^2), x*ln(x), 2/(x^2+4)) ").replace("^", "**")

a=float(input("a :"))
b=float(input("b :"))

ans=(1/9)*(5*quadrature(mt.sqrt(.6))+5*quadrature(-mt.sqrt(.6))+(8*quadrature(0)))
print(ans)