"""Solver layer shared by the desktop app (main.py) and the web app (web_app.py). No Tkinter here."""
import ast
import importlib.util
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from methods.bisection import solve_bisection
from methods.doolittle import doolittle_lu
from methods.gauss_seidel import solve_gauss_seidel
from methods.jacobi import jacobi_method


def _load_function(
    rel_path: str,
    func_name: str,
    fallback_file: Optional[str] = None,
) -> Optional[Callable[..., Any]]:
    base = Path(__file__).resolve().parent
    path = base / rel_path
    if not path.exists() and fallback_file:
        alt = base / fallback_file
        if alt.exists():
            path = alt
    if not path.exists():
        return None
    try:
        mod_name = f"num_mod_{path.stem.replace(' ', '_').replace('-', '_').replace('.', '_')}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, func_name, None)
        return fn if callable(fn) else None
    except Exception:
        return None


false_position_fn = _load_function("methods/false-position.py", "false_position")
fixed_point_fn = _load_function("methods/fixed_point.py", "fixed_point")
newton_fn = _load_function("methods/newton.py", "solve_newton", fallback_file="methods/newton_raphson.py")
secant_fn = _load_function("methods/secant.py", "solve_secant")
thomas_fn = _load_function("methods/thomas.py", "thomas_algorithm")


def _compile_expr(expr: str) -> Callable[[float], float]:
    allowed_names: Dict[str, Any] = {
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
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in allowed_names:
            raise ValueError(f"Unsupported symbol '{node.id}' in expression.")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in allowed_names or node.func.id == "x":
                raise ValueError("Only standard math functions (like sin, cos, exp, log, sqrt) are allowed.")
        if isinstance(
            node,
            (ast.Attribute, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
        ):
            raise ValueError("Unsupported construct in math expression.")
    code_obj = compile(tree, "<expr>", "eval")

    def _eval_x(x_val: float) -> float:
        env = dict(allowed_names)
        env["x"] = float(x_val)
        y = eval(code_obj, {"__builtins__": {}}, env)
        y_float = float(y)
        if math.isnan(y_float) or math.isinf(y_float):
            raise ValueError(f"Expression evaluated to non-finite value at x = {x_val}.")
        return y_float

    return _eval_x


def _numerical_derivative(f: Callable[[float], float], h: float = 1e-7) -> Callable[[float], float]:
    def _df(x_val: float) -> float:
        step = h * max(1.0, abs(x_val))
        return (f(x_val + step) - f(x_val - step)) / (2.0 * step)

    return _df


def _normalize_solver_output(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        if "ok" in raw:
            return raw
        if "error" in raw and raw["error"]:
            return {"ok": False, "error": str(raw["error"])}
        result = raw.get("result", raw.get("root", raw.get("solution", raw.get("x"))))
        steps = raw.get("steps", raw.get("history", raw.get("iterations", [])))
        if not isinstance(steps, list):
            steps = [steps] if steps is not None else []
        return {"ok": True, "result": result, "steps": steps}

    if isinstance(raw, tuple) and len(raw) == 2:
        first, second = raw
        if isinstance(second, list):
            return {"ok": True, "result": first, "steps": second}
        if isinstance(first, list):
            return {"ok": True, "result": second, "steps": first}
        return {"ok": True, "result": first, "steps": [str(second)]}

    return {"ok": True, "result": raw, "steps": []}


def _format_step_item(step: Any, idx: int) -> str:
    if isinstance(step, dict):
        parts: List[str] = []
        it_val = step.get("iter", step.get("iteration", step.get("k", idx)))
        parts.append(f"Iter {it_val}")
        for key in ("x_old", "x_prev", "x", "x_new", "x_next", "approx", "error", "err", "error_est", "tol"):
            if key in step and step[key] is not None:
                val = step[key]
                if isinstance(val, float):
                    parts.append(f"{key}={val:.6g}")
                else:
                    parts.append(f"{key}={val}")
        if "message" in step and step["message"]:
            parts.append(str(step["message"]))
        elif "summary" in step and step["summary"]:
            parts.append(str(step["summary"]))
        extra_keys = [
            k
            for k in step.keys()
            if k
            not in {
                "iter",
                "iteration",
                "k",
                "x_old",
                "x_prev",
                "x",
                "x_new",
                "x_next",
                "approx",
                "error",
                "err",
                "error_est",
                "tol",
                "message",
                "summary",
            }
        ]
        for k in extra_keys:
            parts.append(f"{k}={step[k]}")
        return " | ".join(parts)
    return str(step)


def _run_false_position(func_expr: str, xl: float, xu: float, tol: float, max_iter: int) -> Dict[str, Any]:
    if false_position_fn is None:
        return {"ok": False, "error": "false_position function was not found in methods/false-position.py."}
    callable_f = _compile_expr(func_expr)
    try:
        out = false_position_fn(callable_f, xl, xu, tol, max_iter)
    except TypeError:
        out = false_position_fn(func_expr, xl, xu, tol, max_iter)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    return _normalize_solver_output(out)


def _run_fixed_point(g_expr: str, x0: float, tolerance: float, max_iterations: int) -> Dict[str, Any]:
    if fixed_point_fn is None:
        return {"ok": False, "error": "fixed_point function was not found in methods/fixed_point.py."}
    callable_g = _compile_expr(g_expr)
    try:
        out = fixed_point_fn(callable_g, x0, tolerance, max_iterations)
    except TypeError:
        out = fixed_point_fn(g_expr, x0, tolerance, max_iterations)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    return _normalize_solver_output(out)


def _run_newton(
    func_expr: str,
    x0: float,
    dfunc_expr: Optional[str],
    tol: float,
    max_iter: int,
) -> Dict[str, Any]:
    if newton_fn is None:
        return {"ok": False, "error": "solve_newton function was not found in methods/newton.py."}
    callable_f = _compile_expr(func_expr)
    if dfunc_expr and dfunc_expr.strip():
        callable_df: Optional[Callable[[float], float]] = _compile_expr(dfunc_expr.strip())
    else:
        callable_df = _numerical_derivative(callable_f)

    try:
        out = newton_fn(callable_f, x0, callable_df, tol, max_iter)
    except TypeError:
        try:
            out = newton_fn(func_expr, x0, dfunc_expr, tol, max_iter)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    return _normalize_solver_output(out)


def _run_secant(func_expr: str, x0: float, x1: float, tol: float, max_iter: int) -> Dict[str, Any]:
    if secant_fn is None:
        return {"ok": False, "error": "solve_secant function was not found in methods/secant.py."}
    callable_f = _compile_expr(func_expr)
    try:
        out = secant_fn(callable_f, x0, x1, tol, max_iter)
    except TypeError:
        out = secant_fn(func_expr, x0, x1, tol, max_iter)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    return _normalize_solver_output(out)


def _solve_lu_with_rhs(L: List[List[float]], U: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    y = [0.0] * n
    for i in range(n):
        s = sum(L[i][j] * y[j] for j in range(i))
        diag_l = L[i][i] if abs(L[i][i]) > 1e-15 else 1.0
        y[i] = (b[i] - s) / diag_l

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        if abs(U[i][i]) <= 1e-15:
            raise ZeroDivisionError(f"Zero pivot encountered in U[{i+1},{i+1}] during back-substitution.")
        s = sum(U[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (y[i] - s) / U[i][i]
    return x


def _run_doolittle(A: List[List[float]], b: List[float]) -> Dict[str, Any]:
    try:
        raw = doolittle_lu(A)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    if isinstance(raw, dict):
        norm = _normalize_solver_output(raw)
        factors = norm.get("result")
        if norm.get("ok") and isinstance(factors, dict) and "L" in factors and "U" in factors:
            try:
                solution = _solve_lu_with_rhs(factors["L"], factors["U"], b)
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            steps = list(norm.get("steps") or [])
            steps.append(f"Solve L*y = b, then U*x = y: x = {[round(v, 6) for v in solution]}")
            return {"ok": True, "error": None, "result": solution, "steps": steps, "L": factors["L"], "U": factors["U"]}
        return norm

    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], list) and isinstance(raw[1], list):
        L, U = raw
        try:
            sol = _solve_lu_with_rhs(L, U, b)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        steps = [
            f"L = {[[round(v, 6) for v in row] for row in L]}",
            f"U = {[[round(v, 6) for v in row] for row in U]}",
        ]
        return {"ok": True, "result": sol, "steps": steps}

    return _normalize_solver_output(raw)


def _run_thomas(A: List[List[float]], b: List[float]) -> Dict[str, Any]:
    if thomas_fn is None:
        return {"ok": False, "error": "thomas_algorithm function was not found in methods/thomas.py."}
    n = len(A)
    if n < 2:
        return {"ok": False, "error": "Matrix size n must be at least 2 for Thomas Algorithm."}

    a_sub: List[float] = [A[i][i - 1] for i in range(1, n)]
    b_diag: List[float] = [A[i][i] for i in range(n)]
    c_sup: List[float] = [A[i][i + 1] for i in range(n - 1)]
    d_rhs: List[float] = list(b)

    for r in range(n):
        for c in range(n):
            if abs(r - c) > 1 and abs(A[r][c]) > 1e-12:
                return {
                    "ok": False,
                    "error": f"Matrix is not tridiagonal: non-zero entry A[{r+1},{c+1}] = {A[r][c]} outside the three main diagonals.",
                }

    try:
        out = thomas_fn(a_sub, b_diag, c_sup, d_rhs)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    norm = _normalize_solver_output(out)
    if norm.get("ok") and not norm.get("steps"):
        norm["steps"] = [
            f"Lower diagonal a = {[round(v, 6) for v in a_sub]}",
            f"Main diagonal  b = {[round(v, 6) for v in b_diag]}",
            f"Upper diagonal c = {[round(v, 6) for v in c_sup]}",
            f"RHS vector     d = {[round(v, 6) for v in d_rhs]}",
        ]
    return norm


def _run_jacobi(
    A: List[List[float]], b: List[float], x0: Optional[List[float]], tol: float, max_iter: int
) -> Dict[str, Any]:
    start = x0 if x0 is not None else [0.0] * len(b)
    return jacobi_method(A, b, start, tol, max_iter)


METHODS: Dict[str, Dict[str, Any]] = {
    "Bisection Method": {
        "tag": "Bracketing · Nonlinear Root",
        "kind": "bracket",
        "solver": solve_bisection,
        "uses_iterations": True,
        "desc": "Find a root of f(x) = 0 on interval [a, b] using bisection.",
    },
    "False Position Method": {
        "tag": "Bracketing · Nonlinear Root",
        "kind": "bracket",
        "solver": lambda func, a, b, tol, max_iter: _run_false_position(func, a, b, tol, max_iter),
        "uses_iterations": True,
        "desc": "Find a root of f(x) = 0 on [xl, xu] using linear interpolation.",
    },
    "Fixed Point Iteration": {
        "tag": "Iterative · Nonlinear Root",
        "kind": "fixed_point",
        "solver": (
            (lambda g, x0, tolerance, max_iterations: _run_fixed_point(g, x0, tolerance, max_iterations))
            if fixed_point_fn is not None
            else None
        ),
        "uses_iterations": True,
        "desc": "Find a root x = g(x) starting from initial guess x0.",
    },
    "Newton-Raphson Method": {
        "tag": "Open · Nonlinear Root",
        "kind": "newton",
        "solver": (
            (lambda f, x0, df, tol, max_iter: _run_newton(f, x0, df, tol, max_iter))
            if newton_fn is not None
            else None
        ),
        "uses_iterations": True,
        "desc": "Find a root of f(x) = 0 using Newton-Raphson iteration from initial guess x0.",
    },
    "Secant Method": {
        "tag": "Open · Nonlinear Root",
        "kind": "secant",
        "solver": (
            (lambda f, x0, x1, tol, max_iter: _run_secant(f, x0, x1, tol, max_iter))
            if secant_fn is not None
            else None
        ),
        "uses_iterations": True,
        "desc": "Approximate a root of f(x) = 0 iteratively using two initial guesses x0 and x1.",
    },
    "Doolittle's Method": {
        "tag": "Direct · LU Decomposition",
        "kind": "linear",
        "solver": _run_doolittle,
        "uses_iterations": False,
        "desc": "Solve the linear system A·x = b using Doolittle LU decomposition.",
    },
    "Jacobi's Method": {
        "tag": "Iterative · Linear System",
        "kind": "linear",
        "solver": _run_jacobi,
        "uses_iterations": True,
        "desc": "Solve the linear system A·x = b iteratively using Jacobi's method.",
    },
    "Gauss-Seidel Method": {
        "tag": "Iterative · Linear System",
        "kind": "linear",
        "solver": solve_gauss_seidel,
        "uses_iterations": True,
        "desc": "Solve the linear system A·x = b iteratively using updated entries immediately.",
    },
    "Thomas Algorithm": {
        "tag": "Direct · Tridiagonal System",
        "kind": "linear",
        "solver": _run_thomas,
        "uses_iterations": False,
        "desc": "Solve a tridiagonal linear system A·x = b using Thomas algorithm.",
    },
}
