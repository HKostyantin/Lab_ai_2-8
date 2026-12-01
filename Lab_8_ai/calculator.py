import ast
import operator
import math

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
       ast.FloorDiv: operator.floordiv}
FUNCS = {'avg': lambda xs: sum(xs) / len(xs), 'sum': sum, 'min': min, 'max': max}


def calculate(expression):
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 300:
        raise ValueError('Вираз порожній або занадто довгий')
    tree = ast.parse(expression, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError('Занадто складний вираз')

    def checked(value):
        if type(value) not in (int, float) or abs(value) > 10**100 or not math.isfinite(value):
            raise ValueError('Результат виходить за допустимі межі')
        return value

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return checked(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            return checked(visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1))
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > 100:
                raise ValueError('Завеликий показник степеня')
            return checked(OPS[type(node.op)](a, b))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in FUNCS and node.args and not node.keywords):
            return checked(FUNCS[node.func.id]([visit(arg) for arg in node.args]))
        raise ValueError('Недозволена операція або функція')

    try:
        return visit(tree.body)
    except ZeroDivisionError as error:
        raise ValueError('Ділення на нуль неможливе') from error

