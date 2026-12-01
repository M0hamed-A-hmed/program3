
import math as mt
import sympy as sp

global a,b
 
def quadrature(t) :
  
  T=((b-a)*(t+1)*.5)+a
  x = sp.Symbol("x")
  f = sp.lambdify(x, sp.sympify(expr_str, locals={"e": sp.E}), modules=["math"])
  return .5*(b-a)*f(T)
expr_str = input("Enter f(x): ").replace("^", "**")

a=float(input("a :"))
b=float(input("b :"))

ans=(quadrature(1/mt.sqrt(3))+quadrature(-1/mt.sqrt(3)))
print(ans)

