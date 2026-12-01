import math as mt
import sympy as sp

global a,b,h,n
 
def inside(y) :
  t=y
  x = sp.Symbol("x")
  f = sp.lambdify(x, sp.sympify(expr_str, locals={"e": sp.E}), modules=["math"])
  return f(t)

def sums():
  ans=0.0
  st=1
  x=a
  while((x)<(b-h)) :
     x=a+st*h
     if(st%2==0):
      ans+=(2*inside(x))
     else:
       ans+=(4*inside(x))
     st+=1
  return ans
    
 
 
expr_str = input("Enter f(x):Enter f(x) (e.g., exp(-x^2), x*ln(x), 2/(x^2+4)) ").replace("^", "**")
a=float(input("a :"))
b=float(input(" b :"))
n=int(input(" n :"))
h=(b-a)/n
ans=h*(1/3)*(sums()+inside(a)+inside(b))
print(ans)