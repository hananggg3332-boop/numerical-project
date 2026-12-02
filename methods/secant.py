import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union


SAFE_MATH_ENV: Dict[str, Any] = {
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
    "fabs": math.fabs,
    "abs": abs,
    "pow": pow,
    "pi": math.pi,
    "e": math.e,
}


def _to_float(val: Any) -> Optional[float]:
    if isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _build_callable(func: Union[str, Callable[[float], float]]) -> Callable[[float], float]:
    if callable(func):
        return func
    if not isinstance(func, str) or not func.strip():
        raise ValueError("Function expression must be a non-empty string or callable.")

    expr = func.strip().replace("^", "**")
    code = compile(expr, "<secant_expr>", "eval")

    for name in code.co_names:
        if name not in SAFE_MATH_ENV and name != "x":
            raise ValueError(f"Unsupported identifier '{name}' in function expression.")

    def _f(x: float) -> float:
        local_env = dict(SAFE_MATH_ENV)
        local_env["x"] = x
        val = eval(code, {"__builtins__": {}}, local_env)
        num = _to_float(val)
        if num is None:
            raise ValueError(f"Function evaluated to non-finite value at x = {x}.")
        return num

    return _f


def solve_secant(
    func: Union[str, Callable[[float], float]],
    x0: float,
    x1: float,
    tol: float = 1e-6,
    max_iter: int = 50,
) -> Tuple[Optional[float], List[Dict[str, Any]]]:
    """
    Approximate a root of f(x) = 0 using the Secant method.

    Returns:
        (root, iterations): approximate root and list of iteration dictionaries.
    """
    f = _build_callable(func)

    x_prev = _to_float(x0)
    x_curr = _to_float(x1)
    tolerance = _to_float(tol)

    if x_prev is None or x_curr is None:
        raise ValueError("Initial guesses x0 and x1 must be valid finite numbers.")
    if tolerance is None or tolerance <= 0:
        raise ValueError("Tolerance must be a positive finite number.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer.")

    f_prev = f(x_prev)
    f_curr = f(x_curr)

    iterations: List[Dict[str, Any]] = []
    root: Optional[float] = x_curr

    for k in range(1, max_iter + 1):
        denom = f_curr - f_prev
        if denom == 0.0:
            raise ZeroDivisionError(
                f"Secant method encountered zero denominator f(x_{k}) - f(x_{k-1}) = 0 at iteration {k}."
            )

        x_next = x_curr - f_curr * (x_curr - x_prev) / denom
        f_next = f(x_next)
        error_est = abs(x_next - x_curr)

        iterations.append(
            {
                "iter": k,
                "x_prev": x_prev,
                "x_curr": x_curr,
                "x_next": x_next,
                "f_next": f_next,
                "error_est": error_est,
                "message": (
                    f"Iteration {k}: x_next = {x_next:.6f}, f(x_next) = {f_next:.6e}, "
                    f"error = {error_est:.6e}"
                ),
            }
        )

        root = x_next
        if error_est < tolerance or abs(f_next) < tolerance:
            break

        x_prev, f_prev = x_curr, f_curr
        x_curr, f_curr = x_next, f_next

    return root, iterations