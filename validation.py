import ast
import math
from typing import Any, Callable, Dict, List, Optional, Tuple


ALLOWED_MATH_NAMES: Dict[str, Any] = {
    "x": 0.0,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "abs": abs,
    "pow": pow,
    "pi": math.pi,
    "e": math.e,
}


def validate_float(raw: Any, label: str = "value") -> float:
    if isinstance(raw, bool):
        raise ValueError(f"'{raw}' is not a valid number for {label}.")
    txt = str(raw).strip() if raw is not None else ""
    if not txt:
        raise ValueError(f"Please enter a value for {label}.")
    try:
        val = float(txt)
    except (TypeError, ValueError):
        raise ValueError(f"'{txt}' is not a valid number for {label}.")
    if not math.isfinite(val):
        raise ValueError(f"'{txt}' must be a finite number for {label}.")
    return val


def validate_positive_float(raw: Any, label: str = "value", strictly_positive: bool = True) -> float:
    val = validate_float(raw, label)
    if strictly_positive and val <= 0.0:
        raise ValueError(f"{label} must be greater than 0.")
    if not strictly_positive and val < 0.0:
        raise ValueError(f"{label} cannot be negative.")
    return val


def validate_int(raw: Any, label: str = "integer", min_val: int = 1) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"'{raw}' is not a valid integer for {label}.")
    txt = str(raw).strip() if raw is not None else ""
    if not txt:
        raise ValueError(f"Please enter an integer for {label}.")
    try:
        val = int(txt)
    except (TypeError, ValueError):
        raise ValueError(f"'{txt}' is not a valid integer for {label}.")
    if val < min_val:
        raise ValueError(f"{label} must be at least {min_val}.")
    return val


def compile_math_expr(expr: str, label: str = "expression") -> Tuple[str, Callable[[float], float]]:
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError(f"Please enter {label}.")

    cleaned = expr.strip().replace("^", "**")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid syntax in {label}: {exc.msg}.")

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in ALLOWED_MATH_NAMES:
            raise ValueError(f"Unsupported symbol '{node.id}' in {label}.")
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in ALLOWED_MATH_NAMES
                or node.func.id == "x"
            ):
                raise ValueError(f"Unsupported function call in {label}.")
        if isinstance(
            node,
            (ast.Attribute, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
        ):
            raise ValueError(f"Unsupported construct in {label}.")

    code_obj = compile(tree, "<validation_expr>", "eval")

    def _eval_x(x_val: float) -> float:
        x_num = validate_float(x_val, "x")
        env = dict(ALLOWED_MATH_NAMES)
        env["x"] = x_num
        y = eval(code_obj, {"__builtins__": {}}, env)
        y_float = float(y)
        if not math.isfinite(y_float):
            raise ValueError(f"{label} evaluated to a non-finite value at x = {x_num}.")
        return y_float

    return cleaned, _eval_x


def validate_bracket_interval(xl: float, xu: float) -> Tuple[float, float]:
    a = validate_float(xl, "Lower xl")
    b = validate_float(xu, "Upper xu")
    if a >= b:
        raise ValueError("Lower bound 'xl' must be strictly less than upper bound 'xu'.")
    return a, b


def validate_distinct_guesses(x0: float, x1: float) -> Tuple[float, float]:
    g0 = validate_float(x0, "Initial x0")
    g1 = validate_float(x1, "Initial x1")
    if abs(g1 - g0) == 0.0:
        raise ValueError("Initial guesses 'x0' and 'x1' must be distinct.")
    return g0, g1


def validate_linear_system(A: List[List[float]], b: List[float]) -> Tuple[List[List[float]], List[float]]:
    if not isinstance(A, list) or not A:
        raise ValueError("Coefficient matrix A must be a non-empty 2D list.")
    n = len(A)
    clean_A: List[List[float]] = []
    for r_idx, row in enumerate(A):
        if not isinstance(row, list) or len(row) != n:
            raise ValueError(f"Row {r_idx + 1} of matrix A must have {n} elements.")
        clean_row = [validate_float(val, f"A[{r_idx + 1},{c_idx + 1}]") for c_idx, val in enumerate(row)]
        clean_A.append(clean_row)

    if not isinstance(b, list) or len(b) != n:
        raise ValueError(f"Vector b must have {n} elements.")
    clean_b = [validate_float(val, f"b[{idx + 1}]") for idx, val in enumerate(b)]
    return clean_A, clean_b


def validate_initial_vector(raw_items: List[str], n: int) -> Optional[List[float]]:
    non_empty = [item.strip() for item in raw_items if item.strip() != ""]
    if not non_empty:
        return None
    if len(non_empty) != n:
        raise ValueError(f"Fill all {n} initial guess entries (x0) or leave all of them empty.")
    return [validate_float(item, f"x0[{idx + 1}]") for idx, item in enumerate(raw_items)]


def validate_tridiagonal_matrix(A: List[List[float]], tol: float = 1e-12) -> None:
    n = len(A)
    for r in range(n):
        for c in range(n):
            if abs(r - c) > 1 and abs(A[r][c]) > tol:
                raise ValueError(
                    f"Matrix is not tridiagonal: non-zero entry at A[{r + 1},{c + 1}] = {A[r][c]}."
                )