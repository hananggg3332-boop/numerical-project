import ast
import importlib.util
import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, scrolledtext, ttk
from typing import Any, Callable, Dict, List, Optional

try:
    import winsound
except ImportError:
    winsound = None

from methods.bisection import solve_bisection
from methods.doolittle import doolittle_lu
from methods.gauss_seidel import solve_gauss_seidel
from methods.jacobi import jacobi_method


THEME: Dict[str, str] = {
    "bg_cream": "#F4EFE6",
    "bg_cream_alt": "#EAE2D3",
    "ink_dark": "#231F20",
    "ink_muted": "#5C5552",
    "card_dark": "#262D2B",
    "card_border": "#D6CBB8",
    "emerald": "#2A6F5E",
    "emerald_hover": "#1F5648",
    "lavender": "#C7B9E8",
    "terracotta": "#C86D51",
    "err_bg": "#FDE2E1",
    "err_fg": "#991B1B",
    "white": "#FAF8F5",
}


def _play_alert_sound(root: Optional[tk.Tk] = None) -> None:
    try:
        if winsound is not None:
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            return
    except Exception:
        pass
    try:
        if root is not None:
            root.bell()
    except Exception:
        pass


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


def _pick_font(root: tk.Tk, names: List[str], fallback: str) -> str:
    installed = set(tkfont.families(root))
    for n in names:
        if n in installed:
            return n
    return fallback


def _set_invalid(widget: Optional[tk.Widget], bad: bool, normal_bg: str) -> None:
    if widget is None:
        return
    try:
        widget.config(bg=THEME["err_bg"] if bad else normal_bg)
    except tk.TclError:
        pass


def _parse_float(
    raw: str,
    label: str,
    widget: Optional[tk.Widget] = None,
    normal_bg: str = THEME["white"],
) -> float:
    txt = raw.strip()
    if not txt:
        _set_invalid(widget, True, normal_bg)
        raise ValueError(f"Please enter a value for {label}.")
    try:
        val = float(txt)
    except ValueError:
        _set_invalid(widget, True, normal_bg)
        raise ValueError(f"'{txt}' is not a valid number for {label}.")
    if math.isnan(val) or math.isinf(val):
        _set_invalid(widget, True, normal_bg)
        raise ValueError(f"'{txt}' must be a finite number for {label}.")
    _set_invalid(widget, False, normal_bg)
    return val


def _parse_int(
    raw: str,
    label: str,
    widget: Optional[tk.Widget] = None,
    min_val: int = 1,
    normal_bg: str = THEME["white"],
) -> int:
    txt = raw.strip()
    if not txt:
        _set_invalid(widget, True, normal_bg)
        raise ValueError(f"Please enter an integer for {label}.")
    try:
        val = int(txt)
    except ValueError:
        _set_invalid(widget, True, normal_bg)
        raise ValueError(f"'{txt}' is not a valid integer for {label}.")
    if val < min_val:
        _set_invalid(widget, True, normal_bg)
        raise ValueError(f"{label} must be at least {min_val}.")
    _set_invalid(widget, False, normal_bg)
    return val


def _parse_expr(
    raw: str,
    label: str,
    widget: Optional[tk.Widget] = None,
    normal_bg: str = THEME["white"],
) -> str:
    txt = raw.strip()
    if not txt:
        _set_invalid(widget, True, normal_bg)
        raise ValueError(f"Please enter {label}.")
    try:
        _compile_expr(txt)
    except ValueError as exc:
        _set_invalid(widget, True, normal_bg)
        raise ValueError(f"Invalid {label}: {exc}")
    _set_invalid(widget, False, normal_bg)
    return txt


def launch_app() -> None:
    root = tk.Tk()
    root.title("NUMERICAL STUDIO · CALCULATOR")
    root.geometry("1040x780")
    root.minsize(880, 680)
    root.configure(bg=THEME["bg_cream"])

    ui_font = _pick_font(root, ["Segoe UI", "Calibri", "Tahoma", "Arial"], "TkDefaultFont")
    mono_font = _pick_font(root, ["Consolas", "Cascadia Code", "Courier New"], "TkFixedFont")

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(
        "Method.TCombobox",
        fieldbackground=THEME["white"],
        background=THEME["emerald"],
        foreground=THEME["ink_dark"],
        arrowcolor=THEME["ink_dark"],
        bordercolor=THEME["card_border"],
        lightcolor=THEME["bg_cream"],
        darkcolor=THEME["bg_cream"],
        padding=6,
        font=(ui_font, 10, "bold"),
    )
    style.map(
        "Method.TCombobox",
        fieldbackground=[("readonly", THEME["white"])],
        foreground=[("readonly", THEME["ink_dark"])],
        selectbackground=[("readonly", THEME["lavender"])],
        selectforeground=[("readonly", THEME["ink_dark"])],
    )

    f_brand = (ui_font, 11, "bold")
    f_h1 = (ui_font, 18, "bold")
    f_desc = (ui_font, 9)
    f_sec = (ui_font, 9, "bold")
    f_lbl = (ui_font, 10, "bold")
    f_cell = (mono_font, 12, "bold")
    f_res = (mono_font, 13, "bold")
    f_steps = (mono_font, 10)
    f_btn = (ui_font, 9, "bold")

    available_methods = [name for name, m in METHODS.items() if m["solver"] is not None]
    initial_method = available_methods[0] if available_methods else list(METHODS.keys())[0]

    current_method_var = tk.StringVar(value=initial_method)
    matrix_size_var = tk.IntVar(value=3)
    tol_var = tk.StringVar(value="1e-6")
    max_iter_var = tk.StringVar(value="50")
    selected_iter_var = tk.StringVar(value="1")

    func_var = tk.StringVar(value="x**3 - x - 2")
    dfunc_var = tk.StringVar(value="3*x**2 - 1")
    a_var = tk.StringVar(value="1")
    b_var = tk.StringVar(value="2")
    x1_var = tk.StringVar(value="2")

    last_steps: List[Any] = []
    last_inputs_text: str = ""
    steps_visible = tk.BooleanVar(value=True)

    top_strip = tk.Frame(root, bg=THEME["ink_dark"], padx=18, pady=8)
    top_strip.pack(fill="x")

    tk.Label(
        top_strip,
        text="NUMERICAL STUDIO",
        bg=THEME["ink_dark"],
        fg=THEME["white"],
        font=f_brand,
    ).pack(side="left")

    tk.Label(
        top_strip,
        text=f" {len(available_methods)}/{len(METHODS)} METHODS READY ",
        bg=THEME["lavender"],
        fg=THEME["ink_dark"],
        font=(ui_font, 8, "bold"),
        padx=6,
        pady=2,
    ).pack(side="right")

    container = tk.Frame(root, bg=THEME["bg_cream"], padx=22, pady=14)
    container.pack(fill="both", expand=True)

    selector_card = tk.Frame(
        container,
        bg=THEME["bg_cream_alt"],
        highlightbackground=THEME["card_border"],
        highlightthickness=1,
        padx=14,
        pady=10,
    )
    selector_card.pack(fill="x", pady=(0, 10))

    tk.Label(
        selector_card,
        text="METHOD",
        bg=THEME["ink_dark"],
        fg=THEME["white"],
        font=(ui_font, 8, "bold"),
        padx=8,
        pady=3,
    ).pack(side="left", padx=(0, 10))

    method_combo = ttk.Combobox(
        selector_card,
        textvariable=current_method_var,
        values=available_methods if available_methods else list(METHODS.keys()),
        state="readonly",
        style="Method.TCombobox",
        width=30,
    )
    method_combo.pack(side="left")

    lbl_method_tag = tk.Label(
        selector_card,
        text="",
        bg=THEME["lavender"],
        fg=THEME["ink_dark"],
        font=(ui_font, 8, "bold"),
        padx=8,
        pady=3,
    )
    lbl_method_tag.pack(side="left", padx=(10, 0))

    header_right_opts = tk.Frame(selector_card, bg=THEME["bg_cream_alt"])
    header_right_opts.pack(side="right")

    title_block = tk.Frame(container, bg=THEME["bg_cream"])
    title_block.pack(fill="x", pady=(0, 8))

    lbl_title = tk.Label(
        title_block,
        text="",
        bg=THEME["bg_cream"],
        fg=THEME["ink_dark"],
        font=f_h1,
        anchor="w",
    )
    lbl_title.pack(fill="x")

    lbl_desc = tk.Label(
        title_block,
        text="",
        bg=THEME["bg_cream"],
        fg=THEME["ink_muted"],
        font=f_desc,
        anchor="w",
    )
    lbl_desc.pack(fill="x")

    dynamic_area = tk.Frame(container, bg=THEME["bg_cream"])
    dynamic_area.pack(fill="both", expand=True)

    error_banner = tk.Label(
        container,
        text="",
        bg=THEME["err_bg"],
        fg=THEME["err_fg"],
        highlightbackground=THEME["terracotta"],
        highlightthickness=1,
        font=(ui_font, 9, "bold"),
        padx=12,
        pady=6,
        anchor="w",
        wraplength=920,
        justify="left",
    )

    matrix_cells: List[List[tk.Entry]] = []
    b_cells: List[tk.Entry] = []
    x0_cells: List[tk.Entry] = []
    result_labels: List[tk.Label] = []
    ui_refs: Dict[str, Any] = {}
    inputs_map: Dict[str, tk.Entry] = {}

    default_tri_A = [["4", "-1", "0"], ["-1", "4", "-1"], ["0", "-1", "4"]]
    default_tri_b = ["15", "10", "10"]

    def show_alert(msg: str, is_error: bool = False) -> None:
        _play_alert_sound(root)
        prefix = "Error: " if is_error else "Warning: "
        error_banner.config(text=f"{prefix}{msg}")
        error_banner.pack(fill="x", pady=(0, 8), before=dynamic_area)
        if is_error:
            messagebox.showerror("Solver Error", msg)
        else:
            messagebox.showwarning("Invalid Input", msg)

    def clear_alert() -> None:
        error_banner.pack_forget()

    def var_labels(n: int) -> List[str]:
        if n == 2:
            return ["x", "y"]
        if n == 3:
            return ["x", "y", "z"]
        return [f"x{i+1}" for i in range(n)]

    def render_iteration(idx_str: str) -> None:
        txt = ui_refs.get("steps_txt")
        ihdr = ui_refs.get("iter_hdr")
        rtitle = ui_refs.get("res_title")
        if txt is None:
            return
        txt.delete("1.0", tk.END)
        if not last_steps:
            txt.insert(tk.END, "Press '=  SOLVE' to compute and inspect steps.")
            return
        try:
            pos = int(idx_str) - 1
        except ValueError:
            pos = len(last_steps) - 1
        pos = max(0, min(pos, len(last_steps) - 1))
        step_item = last_steps[pos]
        if ihdr is not None:
            ihdr.config(text=f"Steps of iteration {pos + 1} of {len(last_steps)}")
        if rtitle is not None:
            rtitle.config(text=f"3 · RESULT · ITERATION {pos + 1}")
        if isinstance(step_item, dict):
            txt.insert(tk.END, _format_step_item(step_item, pos + 1) + "\n")
            vec = step_item.get("x") or step_item.get("values") or step_item.get("approx")
            if isinstance(vec, (list, tuple)) and len(vec) == len(result_labels):
                for lbl, val in zip(result_labels, vec):
                    try:
                        lbl.config(text=f"{float(val):.6g}")
                    except Exception:
                        lbl.config(text=str(val))
        else:
            txt.insert(tk.END, str(step_item))

    def rebuild_workspace() -> None:
        nonlocal matrix_cells, b_cells, x0_cells, result_labels, ui_refs, inputs_map
        for w in dynamic_area.winfo_children():
            w.destroy()
        for w in header_right_opts.winfo_children():
            w.destroy()
        clear_alert()

        m_name = current_method_var.get()
        info = METHODS[m_name]
        lbl_title.config(text=m_name)
        lbl_desc.config(text=info["desc"])
        lbl_method_tag.config(text=info["tag"])

        matrix_cells = []
        b_cells = []
        x0_cells = []
        result_labels = []
        ui_refs = {}
        inputs_map = {}

        kind = info["kind"]
        if kind == "fixed_point" and func_var.get().strip() == "x**3 - x - 2":
            func_var.set("(x + 2)**(1/3)")
            if a_var.get().strip() in ("", "1"):
                a_var.set("0")
        elif kind in ("bracket", "newton", "secant") and func_var.get().strip() == "(x + 2)**(1/3)":
            func_var.set("x**3 - x - 2")
            a_var.set("1")
            b_var.set("2")

        if kind == "linear":
            tk.Label(
                header_right_opts,
                text="Size n",
                bg=THEME["bg_cream_alt"],
                fg=THEME["ink_dark"],
                font=f_lbl,
            ).pack(side="left", padx=(0, 6))
            sp_n = tk.Spinbox(
                header_right_opts,
                from_=2,
                to=5,
                width=3,
                textvariable=matrix_size_var,
                command=rebuild_workspace,
                bg=THEME["white"],
                fg=THEME["ink_dark"],
                buttonbackground=THEME["bg_cream"],
                relief="flat",
                font=f_cell,
                justify="center",
            )
            sp_n.pack(side="left", ipady=2)

            n = max(2, min(5, int(matrix_size_var.get())))
            names = var_labels(n)

            c1 = tk.Frame(
                dynamic_area,
                bg=THEME["card_dark"],
                highlightbackground=THEME["card_border"],
                highlightthickness=1,
                padx=14,
                pady=9,
            )
            c1.pack(fill="x", pady=(0, 8))
            c1_top = tk.Frame(c1, bg=THEME["card_dark"])
            c1_top.pack(fill="x", pady=(0, 4))
            tk.Label(
                c1_top,
                text="1 · COEFFICIENTS (A·x = b)",
                bg=THEME["card_dark"],
                fg=THEME["lavender"],
                font=f_sec,
            ).pack(side="left")

            if info["uses_iterations"]:
                pbox = tk.Frame(c1_top, bg=THEME["card_dark"])
                pbox.pack(side="right")
                tk.Label(pbox, text="tol:", bg=THEME["card_dark"], fg=THEME["bg_cream_alt"], font=f_desc).pack(
                    side="left"
                )
                etol = tk.Entry(
                    pbox,
                    textvariable=tol_var,
                    width=8,
                    bg=THEME["white"],
                    fg=THEME["ink_dark"],
                    relief="flat",
                    font=(mono_font, 9, "bold"),
                    justify="center",
                )
                etol.pack(side="left", padx=(4, 10), ipady=1)
                inputs_map["tol"] = etol

                tk.Label(pbox, text="max_iter:", bg=THEME["card_dark"], fg=THEME["bg_cream_alt"], font=f_desc).pack(
                    side="left"
                )
                emax = tk.Entry(
                    pbox,
                    textvariable=max_iter_var,
                    width=5,
                    bg=THEME["white"],
                    fg=THEME["ink_dark"],
                    relief="flat",
                    font=(mono_font, 9, "bold"),
                    justify="center",
                )
                emax.pack(side="left", padx=(4, 0), ipady=1)
                inputs_map["max_iter"] = emax

            grid = tk.Frame(c1, bg=THEME["card_dark"])
            grid.pack(fill="x")
            for idx_c, vname in enumerate(names):
                grid.columnconfigure(idx_c, weight=1)
                tk.Label(grid, text=vname, bg=THEME["card_dark"], fg=THEME["white"], font=f_lbl).grid(
                    row=0, column=idx_c, pady=(0, 2)
                )
            tk.Label(grid, text="", bg=THEME["card_dark"], width=3).grid(row=0, column=n)
            grid.columnconfigure(n + 1, weight=1)
            tk.Label(grid, text="b", bg=THEME["card_dark"], fg=THEME["lavender"], font=f_lbl).grid(
                row=0, column=n + 1, pady=(0, 2)
            )

            if info["uses_iterations"]:
                grid.columnconfigure(n + 2, weight=1)
                tk.Label(
                    grid,
                    text="x0 (opt)",
                    bg=THEME["card_dark"],
                    fg=THEME["bg_cream_alt"],
                    font=f_desc,
                ).grid(row=0, column=n + 2, pady=(0, 2))

            for r in range(n):
                row_e: List[tk.Entry] = []
                for c in range(n):
                    ent = tk.Entry(
                        grid,
                        bg=THEME["white"],
                        fg=THEME["ink_dark"],
                        insertbackground=THEME["ink_dark"],
                        relief="flat",
                        font=f_cell,
                        justify="center",
                    )
                    ent.grid(row=r + 1, column=c, sticky="ew", padx=4, pady=3, ipady=4)
                    if n == 3:
                        ent.insert(0, default_tri_A[r][c])
                    else:
                        ent.insert(0, "4" if r == c else ("-1" if abs(r - c) == 1 else "0"))
                    row_e.append(ent)
                matrix_cells.append(row_e)

                tk.Label(grid, text="=", bg=THEME["card_dark"], fg=THEME["lavender"], font=f_lbl).grid(
                    row=r + 1, column=n, padx=4
                )

                eb = tk.Entry(
                    grid,
                    bg=THEME["bg_cream"],
                    fg=THEME["ink_dark"],
                    insertbackground=THEME["ink_dark"],
                    relief="flat",
                    font=f_cell,
                    justify="center",
                )
                eb.grid(row=r + 1, column=n + 1, sticky="ew", padx=4, pady=3, ipady=4)
                eb.insert(0, default_tri_b[r] if n == 3 else "10")
                b_cells.append(eb)

                if info["uses_iterations"]:
                    ex0 = tk.Entry(
                        grid,
                        bg=THEME["white"],
                        fg=THEME["ink_dark"],
                        insertbackground=THEME["ink_dark"],
                        relief="flat",
                        font=f_cell,
                        justify="center",
                    )
                    ex0.grid(row=r + 1, column=n + 2, sticky="ew", padx=(8, 4), pady=3, ipady=4)
                    x0_cells.append(ex0)

            c2 = tk.Frame(
                dynamic_area,
                bg=THEME["card_dark"],
                highlightbackground=THEME["card_border"],
                highlightthickness=1,
                padx=14,
                pady=8,
            )
            c2.pack(fill="both", expand=True, pady=(0, 8))
            c2_top = tk.Frame(c2, bg=THEME["card_dark"])
            c2_top.pack(fill="x", pady=(0, 4))

            left_c2 = tk.Frame(c2_top, bg=THEME["card_dark"])
            left_c2.pack(side="left", fill="x", expand=True)
            tk.Label(
                left_c2,
                text="2 · STEPS & TRACE",
                bg=THEME["card_dark"],
                fg=THEME["lavender"],
                font=f_sec,
                anchor="w",
            ).pack(fill="x")
            ihdr = tk.Label(
                left_c2,
                text="Detailed steps will appear here after solving.",
                bg=THEME["card_dark"],
                fg=THEME["bg_cream_alt"],
                font=f_desc,
                anchor="w",
            )
            ihdr.pack(fill="x")
            ui_refs["iter_hdr"] = ihdr

            if info["uses_iterations"]:
                ipick = tk.Frame(c2_top, bg=THEME["card_dark"])
                ipick.pack(side="right")
                tk.Label(ipick, text="Iteration k =", bg=THEME["card_dark"], fg=THEME["white"], font=f_lbl).pack(
                    side="left", padx=(0, 6)
                )
                sp_k = tk.Spinbox(
                    ipick,
                    from_=1,
                    to=200,
                    width=4,
                    textvariable=selected_iter_var,
                    command=lambda: render_iteration(selected_iter_var.get()),
                    bg=THEME["white"],
                    fg=THEME["ink_dark"],
                    relief="flat",
                    font=f_cell,
                    justify="center",
                )
                sp_k.pack(side="left", ipady=1)

            stxt = scrolledtext.ScrolledText(
                c2,
                height=3,
                bg=THEME["white"],
                fg=THEME["ink_dark"],
                insertbackground=THEME["ink_dark"],
                relief="flat",
                font=f_steps,
                padx=8,
                pady=5,
            )
            stxt.pack(fill="both", expand=True)
            ui_refs["steps_txt"] = stxt

            c3 = tk.Frame(
                dynamic_area,
                bg=THEME["card_dark"],
                highlightbackground=THEME["card_border"],
                highlightthickness=1,
                padx=14,
                pady=8,
            )
            c3.pack(fill="x")
            rtitle = tk.Label(
                c3,
                text="3 · RESULT",
                bg=THEME["card_dark"],
                fg=THEME["lavender"],
                font=f_sec,
                anchor="w",
            )
            rtitle.pack(fill="x", pady=(0, 4))
            ui_refs["res_title"] = rtitle

            rgrid = tk.Frame(c3, bg=THEME["card_dark"])
            rgrid.pack(fill="x")
            for idx_v, vname in enumerate(names):
                rgrid.columnconfigure(idx_v, weight=1)
                wrap = tk.Frame(rgrid, bg=THEME["card_dark"])
                wrap.grid(row=0, column=idx_v, sticky="ew", padx=5)
                tk.Label(wrap, text=f"{vname} =", bg=THEME["card_dark"], fg=THEME["white"], font=f_lbl).pack(
                    side="left", padx=(0, 6)
                )
                rlbl = tk.Label(wrap, text="-", bg=THEME["white"], fg=THEME["ink_dark"], font=f_res, pady=4)
                rlbl.pack(side="left", fill="x", expand=True)
                result_labels.append(rlbl)

        else:
            c1 = tk.Frame(
                dynamic_area,
                bg=THEME["card_dark"],
                highlightbackground=THEME["card_border"],
                highlightthickness=1,
                padx=14,
                pady=10,
            )
            c1.pack(fill="x", pady=(0, 8))

            if kind == "fixed_point":
                sec_header = "1 · FIXED POINT g(x) & GUESS x0"
                weights = [3, 1, 1, 1]
            elif kind == "newton":
                sec_header = "1 · EQUATION f(x), DERIVATIVE f'(x) & GUESS x0"
                weights = [3, 2, 1, 1, 1]
            elif kind == "secant":
                sec_header = "1 · EQUATION f(x) & INITIAL POINTS [x0, x1]"
                weights = [3, 1, 1, 1, 1]
            else:
                sec_header = "1 · EQUATION f(x) & INTERVAL [xl, xu]"
                weights = [3, 1, 1, 1, 1]

            tk.Label(
                c1,
                text=sec_header,
                bg=THEME["card_dark"],
                fg=THEME["lavender"],
                font=f_sec,
                anchor="w",
            ).pack(fill="x", pady=(0, 6))

            row_eq = tk.Frame(c1, bg=THEME["card_dark"])
            row_eq.pack(fill="x")
            for col_i, w_i in enumerate(weights):
                row_eq.columnconfigure(col_i, weight=w_i)

            def _add_box(col: int, key: str, title: str, var: tk.StringVar) -> None:
                box = tk.Frame(row_eq, bg=THEME["card_dark"])
                box.grid(row=0, column=col, sticky="ew", padx=4)
                tk.Label(box, text=title, bg=THEME["card_dark"], fg=THEME["white"], font=f_desc, anchor="w").pack(
                    fill="x"
                )
                ent = tk.Entry(
                    box,
                    textvariable=var,
                    bg=THEME["white"],
                    fg=THEME["ink_dark"],
                    insertbackground=THEME["ink_dark"],
                    relief="flat",
                    font=f_cell,
                    justify="center",
                )
                ent.pack(fill="x", pady=(3, 0), ipady=5)
                inputs_map[key] = ent

            if kind == "fixed_point":
                _add_box(0, "func", "Function g(x)", func_var)
                _add_box(1, "a", "Initial x0", a_var)
                _add_box(2, "tol", "Tolerance", tol_var)
                _add_box(3, "max_iter", "Max Iter", max_iter_var)
            elif kind == "newton":
                _add_box(0, "func", "Function f(x)", func_var)
                _add_box(1, "dfunc", "Derivative f'(x) (opt)", dfunc_var)
                _add_box(2, "a", "Initial x0", a_var)
                _add_box(3, "tol", "Tolerance", tol_var)
                _add_box(4, "max_iter", "Max Iter", max_iter_var)
            elif kind == "secant":
                _add_box(0, "func", "Function f(x)", func_var)
                _add_box(1, "a", "Initial x0", a_var)
                _add_box(2, "x1", "Initial x1", x1_var)
                _add_box(3, "tol", "Tolerance", tol_var)
                _add_box(4, "max_iter", "Max Iter", max_iter_var)
            else:
                _add_box(0, "func", "Function f(x)", func_var)
                _add_box(1, "a", "Lower xl", a_var)
                _add_box(2, "b", "Upper xu", b_var)
                _add_box(3, "tol", "Tolerance", tol_var)
                _add_box(4, "max_iter", "Max Iter", max_iter_var)

            c2 = tk.Frame(
                dynamic_area,
                bg=THEME["card_dark"],
                highlightbackground=THEME["card_border"],
                highlightthickness=1,
                padx=14,
                pady=8,
            )
            c2.pack(fill="both", expand=True, pady=(0, 8))
            tk.Label(
                c2,
                text="2 · ITERATIONS",
                bg=THEME["card_dark"],
                fg=THEME["lavender"],
                font=f_sec,
                anchor="w",
            ).pack(fill="x", pady=(0, 4))
            stxt = scrolledtext.ScrolledText(
                c2,
                height=5,
                bg=THEME["white"],
                fg=THEME["ink_dark"],
                insertbackground=THEME["ink_dark"],
                relief="flat",
                font=f_steps,
                padx=8,
                pady=5,
            )
            stxt.pack(fill="both", expand=True)
            ui_refs["steps_txt"] = stxt

            c3 = tk.Frame(
                dynamic_area,
                bg=THEME["card_dark"],
                highlightbackground=THEME["card_border"],
                highlightthickness=1,
                padx=14,
                pady=8,
            )
            c3.pack(fill="x")
            tk.Label(
                c3,
                text="3 · APPROXIMATE ROOT",
                bg=THEME["card_dark"],
                fg=THEME["lavender"],
                font=f_sec,
                anchor="w",
            ).pack(fill="x", pady=(0, 4))
            rrow = tk.Frame(c3, bg=THEME["card_dark"])
            rrow.pack(fill="x")
            tk.Label(rrow, text="root x =", bg=THEME["card_dark"], fg=THEME["white"], font=f_lbl).pack(
                side="left", padx=(0, 10)
            )
            rlbl = tk.Label(rrow, text="-", bg=THEME["white"], fg=THEME["ink_dark"], font=f_res, pady=4)
            rlbl.pack(side="left", fill="x", expand=True)
            result_labels.append(rlbl)

    method_combo.bind("<<ComboboxSelected>>", lambda _e: rebuild_workspace())

    bottom_bar = tk.Frame(container, bg=THEME["bg_cream"])
    bottom_bar.pack(fill="x", pady=(6, 2))
    for i, w in enumerate([3, 1, 1, 1]):
        bottom_bar.columnconfigure(i, weight=w)

    def on_solve() -> None:
        nonlocal last_steps, last_inputs_text
        clear_alert()
        m_name = current_method_var.get()
        info = METHODS[m_name]
        solver = info["solver"]
        if solver is None:
            show_alert(f"Solver for '{m_name}' is not available.")
            return

        try:
            kind = info["kind"]
            if kind == "linear":
                n = len(matrix_cells)
                A_vals: List[List[float]] = []
                for r in range(n):
                    row_v: List[float] = []
                    for c in range(n):
                        cell = matrix_cells[r][c]
                        row_v.append(_parse_float(cell.get(), f"A[{r+1},{c+1}]", cell, THEME["white"]))
                    A_vals.append(row_v)

                b_vals: List[float] = []
                for r in range(n):
                    b_cell = b_cells[r]
                    b_vals.append(_parse_float(b_cell.get(), f"b[{r+1}]", b_cell, THEME["bg_cream"]))

                lines = [f"n = {n}", f"A = {A_vals}", f"b = {b_vals}"]
                if info["uses_iterations"]:
                    tol_v = _parse_float(tol_var.get(), "tol", inputs_map.get("tol"), THEME["white"])
                    max_v = _parse_int(max_iter_var.get(), "max_iter", inputs_map.get("max_iter"), 1, THEME["white"])
                    if tol_v <= 0:
                        _set_invalid(inputs_map.get("tol"), True, THEME["white"])
                        raise ValueError("Tolerance (tol) must be greater than 0.")

                    x0_vals: Optional[List[float]] = None
                    raw_x0 = [c.get().strip() for c in x0_cells]
                    if any(raw_x0):
                        parsed_x0: List[float] = []
                        for idx_x, (raw_item, cell) in enumerate(zip(raw_x0, x0_cells)):
                            if not raw_item:
                                _set_invalid(cell, True, THEME["white"])
                                raise ValueError(
                                    f"Fill all initial guess cells or leave all x0 empty (missing x0[{idx_x+1}])."
                                )
                            parsed_x0.append(_parse_float(raw_item, f"x0[{idx_x+1}]", cell, THEME["white"]))
                        x0_vals = parsed_x0
                    else:
                        for cell in x0_cells:
                            _set_invalid(cell, False, THEME["white"])

                    lines.append(f"tol = {tol_v}, max_iter = {max_v}")
                    if x0_vals is not None:
                        lines.append(f"x0 = {x0_vals}")
                    last_inputs_text = "\n".join(lines)
                    res = solver(A_vals, b_vals, x0_vals, tol_v, max_v)
                else:
                    last_inputs_text = "\n".join(lines)
                    res = solver(A_vals, b_vals)

            elif kind == "fixed_point":
                g_str = _parse_expr(func_var.get(), "g(x)", inputs_map.get("func"))
                x0_v = _parse_float(a_var.get(), "Initial x0", inputs_map.get("a"))
                tol_v = _parse_float(tol_var.get(), "Tolerance", inputs_map.get("tol"))
                max_v = _parse_int(max_iter_var.get(), "Max Iter", inputs_map.get("max_iter"), 1)
                if tol_v <= 0:
                    _set_invalid(inputs_map.get("tol"), True, THEME["white"])
                    raise ValueError("Tolerance must be greater than 0.")
                last_inputs_text = f"g(x) = {g_str}\nx0 = {x0_v}, tolerance = {tol_v}, max_iterations = {max_v}"
                res = solver(g_str, x0_v, tol_v, max_v)

            elif kind == "newton":
                f_str = _parse_expr(func_var.get(), "f(x)", inputs_map.get("func"))
                raw_df = dfunc_var.get().strip()
                df_str: Optional[str] = None
                if raw_df:
                    df_str = _parse_expr(raw_df, "f'(x)", inputs_map.get("dfunc"))
                else:
                    _set_invalid(inputs_map.get("dfunc"), False, THEME["white"])
                x0_v = _parse_float(a_var.get(), "Initial x0", inputs_map.get("a"))
                tol_v = _parse_float(tol_var.get(), "Tolerance", inputs_map.get("tol"))
                max_v = _parse_int(max_iter_var.get(), "Max Iter", inputs_map.get("max_iter"), 1)
                if tol_v <= 0:
                    _set_invalid(inputs_map.get("tol"), True, THEME["white"])
                    raise ValueError("Tolerance must be greater than 0.")
                df_line = f"f'(x) = {df_str}\n" if df_str else "f'(x) = numerical approximation\n"
                last_inputs_text = f"f(x) = {f_str}\n{df_line}x0 = {x0_v}, tol = {tol_v}, max_iter = {max_v}"
                res = solver(f_str, x0_v, df_str, tol_v, max_v)

            elif kind == "secant":
                f_str = _parse_expr(func_var.get(), "f(x)", inputs_map.get("func"))
                x0_v = _parse_float(a_var.get(), "Initial x0", inputs_map.get("a"))
                x1_v = _parse_float(x1_var.get(), "Initial x1", inputs_map.get("x1"))
                tol_v = _parse_float(tol_var.get(), "Tolerance", inputs_map.get("tol"))
                max_v = _parse_int(max_iter_var.get(), "Max Iter", inputs_map.get("max_iter"), 1)
                if abs(x1_v - x0_v) == 0.0:
                    _set_invalid(inputs_map.get("a"), True, THEME["white"])
                    _set_invalid(inputs_map.get("x1"), True, THEME["white"])
                    raise ValueError("Initial guesses 'x0' and 'x1' must be distinct.")
                if tol_v <= 0:
                    _set_invalid(inputs_map.get("tol"), True, THEME["white"])
                    raise ValueError("Tolerance must be greater than 0.")
                last_inputs_text = f"f(x) = {f_str}\nx0 = {x0_v}, x1 = {x1_v}, tol = {tol_v}, max_iter = {max_v}"
                res = solver(f_str, x0_v, x1_v, tol_v, max_v)

            else:
                f_str = _parse_expr(func_var.get(), "f(x)", inputs_map.get("func"))
                xl_v = _parse_float(a_var.get(), "Lower xl", inputs_map.get("a"))
                xu_v = _parse_float(b_var.get(), "Upper xu", inputs_map.get("b"))
                tol_v = _parse_float(tol_var.get(), "Tolerance", inputs_map.get("tol"))
                max_v = _parse_int(max_iter_var.get(), "Max Iter", inputs_map.get("max_iter"), 1)
                if xl_v >= xu_v:
                    _set_invalid(inputs_map.get("a"), True, THEME["white"])
                    _set_invalid(inputs_map.get("b"), True, THEME["white"])
                    raise ValueError("Lower bound 'xl' must be strictly less than upper bound 'xu'.")
                if tol_v <= 0:
                    _set_invalid(inputs_map.get("tol"), True, THEME["white"])
                    raise ValueError("Tolerance must be greater than 0.")
                last_inputs_text = f"f(x) = {f_str}\nxl = {xl_v}, xu = {xu_v}, tol = {tol_v}, max_iter = {max_v}"
                res = solver(f_str, xl_v, xu_v, tol_v, max_v)

        except ValueError as err:
            show_alert(str(err), is_error=False)
            return
        except Exception as err:
            show_alert(f"Invalid input: {err}", is_error=False)
            return

        if not res.get("ok"):
            err_msg = res.get("error") or "Solver returned an error."
            show_alert(err_msg, is_error=True)
            return

        last_steps = res.get("steps", []) or []
        stxt = ui_refs.get("steps_txt")
        if stxt is not None:
            stxt.delete("1.0", tk.END)
            for idx_s, s in enumerate(last_steps, start=1):
                stxt.insert(tk.END, _format_step_item(s, idx_s) + "\n")

        final_val = res.get("result")
        if isinstance(final_val, (list, tuple)) and len(final_val) == len(result_labels):
            for lbl, val in zip(result_labels, final_val):
                try:
                    lbl.config(text=f"{float(val):.6g}")
                except Exception:
                    lbl.config(text=str(val))
        elif result_labels:
            try:
                result_labels[0].config(text=f"{float(final_val):.8g}")
            except Exception:
                result_labels[0].config(text=str(final_val))

        if last_steps:
            selected_iter_var.set(str(len(last_steps)))

    def on_clear() -> None:
        nonlocal last_steps, last_inputs_text
        last_steps = []
        last_inputs_text = ""
        clear_alert()
        for row in matrix_cells:
            for cell in row:
                _set_invalid(cell, False, THEME["white"])
        for cell in b_cells:
            _set_invalid(cell, False, THEME["bg_cream"])
        for cell in x0_cells:
            _set_invalid(cell, False, THEME["white"])
        for widget in inputs_map.values():
            _set_invalid(widget, False, THEME["white"])
        for lbl in result_labels:
            lbl.config(text="-")
        stxt = ui_refs.get("steps_txt")
        if stxt is not None:
            stxt.delete("1.0", tk.END)

    def on_toggle_steps() -> None:
        stxt = ui_refs.get("steps_txt")
        if stxt is None:
            return
        if steps_visible.get():
            stxt.pack_forget()
            steps_visible.set(False)
        else:
            stxt.pack(fill="both", expand=True)
            steps_visible.set(True)

    def on_export_pdf() -> None:
        has_out = any(lbl.cget("text") not in ("", "-") for lbl in result_labels)
        if not has_out:
            _play_alert_sound(root)
            messagebox.showwarning("No Solution", "Solve a problem first before exporting to PDF.")
            return

        suggested = f"{current_method_var.get().lower().replace(' ', '_').replace(chr(39), '')}_solution.pdf"
        out_path = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF Files", "*.pdf")],
            initialfile=suggested,
        )
        if not out_path:
            return

        try:
            from fpdf import FPDF
        except ImportError:
            _play_alert_sound(root)
            messagebox.showerror("Missing Package", "Install fpdf2 first:\npip install fpdf2")
            return

        def _safe(s: str) -> str:
            return s.encode("latin-1", errors="replace").decode("latin-1")

        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)

        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 10, "Numerical Methods Solution Report", ln=True)

        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, _safe(f"Method: {current_method_var.get()}"), ln=True)

        if last_inputs_text:
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 7, "Inputs:", ln=True)
            pdf.set_font("Courier", "", 9)
            pdf.multi_cell(0, 5, _safe(last_inputs_text))

        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 7, "Final Result:", ln=True)
        pdf.set_font("Helvetica", "", 11)
        res_txt = " , ".join(lbl.cget("text") for lbl in result_labels)
        pdf.multi_cell(0, 7, _safe(res_txt))

        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 7, "Steps & Trace:", ln=True)
        pdf.set_font("Courier", "", 9)
        stxt = ui_refs.get("steps_txt")
        steps_str = stxt.get("1.0", tk.END).strip() if stxt else ""
        pdf.multi_cell(0, 5, _safe(steps_str or "No steps recorded."))

        pdf.output(out_path)
        messagebox.showinfo("PDF Exported", f"Report saved to:\n{out_path}")

    tk.Button(
        bottom_bar,
        text="=  SOLVE",
        command=on_solve,
        bg=THEME["emerald"],
        fg=THEME["white"],
        activebackground=THEME["emerald_hover"],
        activeforeground=THEME["white"],
        relief="flat",
        font=f_btn,
        pady=9,
        cursor="hand2",
    ).grid(row=0, column=0, sticky="ew", padx=(0, 6))

    tk.Button(
        bottom_bar,
        text="CLEAR",
        command=on_clear,
        bg=THEME["bg_cream_alt"],
        fg=THEME["ink_dark"],
        activebackground=THEME["card_border"],
        activeforeground=THEME["ink_dark"],
        relief="flat",
        font=f_btn,
        pady=9,
        cursor="hand2",
    ).grid(row=0, column=1, sticky="ew", padx=4)

    tk.Button(
        bottom_bar,
        text="STEPS",
        command=on_toggle_steps,
        bg=THEME["bg_cream_alt"],
        fg=THEME["ink_dark"],
        activebackground=THEME["card_border"],
        activeforeground=THEME["ink_dark"],
        relief="flat",
        font=f_btn,
        pady=9,
        cursor="hand2",
    ).grid(row=0, column=2, sticky="ew", padx=4)

    tk.Button(
        bottom_bar,
        text="EXPORT PDF",
        command=on_export_pdf,
        bg=THEME["ink_dark"],
        fg=THEME["white"],
        activebackground=THEME["emerald_hover"],
        activeforeground=THEME["white"],
        relief="flat",
        font=f_btn,
        pady=9,
        cursor="hand2",
    ).grid(row=0, column=3, sticky="ew", padx=(6, 0))

    rebuild_workspace()
    root.mainloop()


if __name__ == "__main__":
    launch_app()