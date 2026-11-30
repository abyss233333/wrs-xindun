import math

a = math.acos((12*12+62.08*62.08-56.11*56.11)/2/12/62.08)
b = math.acos((37*37+62.08*62.08-61.08*61.08)/2/37/62.08)
deg = math.degrees(b)-math.degrees(a)
print(deg)