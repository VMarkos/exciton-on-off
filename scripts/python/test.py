# test.py

import sympy as sp

# Symbols
t = sp.Symbol("t")
t0 = sp.Symbol("t0")
v = sp.Symbol("v")
h = sp.Symbol("h")
omega = sp.Symbol("omega")

M = sp.Matrix(
    [
        [0, -1, -v],
        [1, 0, 0],
        [v, 0, 0],
    ]
)

print(M)

substitutions = {
    sp.sqrt(1 + v**2): omega,
    sp.sqrt(-1 - v**2): -sp.I * omega,
    1 + v**2: omega**2,
    v**2 + 1: omega**2,
    -1 - v**2: -(omega**2),
    -(v**2) - 1: -(omega**2),
}

expM = sp.exp(t * M).subs(substitutions)
expM = sp.simplify(expM.subs(substitutions))
expM = expM.subs(substitutions)
expM = sp.simplify(expM).rewrite(sp.cos, sp.sin)
print("\n".join(map(str, expM)))

Z = sp.Matrix(
    [
        [0, -1, 0],
        [1, 0, 0],
        [0, 0, 0],
    ]
)

print(Z)
expZ = sp.exp(t0 * Z)
expZ = sp.simplify(expZ)

s0 = sp.Matrix([[0], [0], [1]])

print("\n".join(map(str, expZ)))

s12 = sp.simplify(expZ * expM * s0).rewrite(sp.cos, sp.sin)

print(s12)
