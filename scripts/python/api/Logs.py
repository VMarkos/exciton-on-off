# api/Logs.py

from sympy import sympify

class Logs:
    def __init__(self, path: str) -> None:
        with open(path, 'r') as file:
            logs = file.readlines()
        self.expressions = dict()
        self.values = dict()
        for line in logs:
            key, val = line.split(' | ')
            try:
                k = float(key)
                self.values[k] = sympify(val)
            except ValueError:
                self.expressions[key] = sympify(val)
