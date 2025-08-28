# api/Logs.py

from sympy import sympify
import itertools as it


class Logs:
    def __init__(self) -> None:
        self.expressions = dict()
        self.values = dict()

    @classmethod
    def from_file(cls, path: str) -> None:
        instance = cls.__new__()
        with open(path, "r") as file:
            logs = file.readlines()
        for line in logs:
            key, val = line.split(" | ")
            try:
                k = float(key)
                instance.values[k] = sympify(val)
            except ValueError:
                instance.expressions[key] = sympify(val)
        return instance

    def log(self, k, v, is_expression: bool = True) -> None:
        (self.expressions if is_expression else self.values)[k] = v

    def write(self, target_path: str) -> None:
        with open(target_path, "w") as file:
            file.write(
                "\n".join(
                    f"{k} | {v}"
                    for k, v in it.chain(self.expressions.items(), self.values.items())
                )
            )
