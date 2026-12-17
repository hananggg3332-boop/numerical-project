"""Numerical Studio in the browser. Run:  streamlit run web_app.py"""
import ast
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from solvers import METHODS, _compile_expr

INK, CARD, EMERALD, LAVENDER, TERRACOTTA = "#231F20", "#262D2B", "#2A6F5E", "#C7B9E8", "#C86D51"
PAPER = "#FAF8F5"

st.set_page_config(page_title="Numerical Studio", page_icon="📐", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Familjen+Grotesk:wght@500;700&family=Sometype+Mono:wght@500;700&display=swap');
h1, h2, h3 { font-family: 'Familjen Grotesk', sans-serif !important; letter-spacing: -.02em; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1240px; }
.answer { background: #262D2B; color: #FAF8F5; border-radius: 6px; padding: 18px 22px; margin-bottom: 14px; }
.answer span { color: #C7B9E8; font-size: .95rem; }
.answer b { display: block; font: 700 clamp(1.3rem, 2.6vw, 2.1rem)/1.3 'Sometype Mono', monospace; overflow-wrap: anywhere; }
.stTextInput input, .stNumberInput input { font-family: 'Sometype Mono', monospace !important; }
</style>""", unsafe_allow_html=True)

ROOT = {
    "Bisection": ("Bisection Method", "Halves the interval and keeps the half where the sign changes."),
    "False Position": ("False Position Method", "Draws a straight line between the two ends and moves to where it crosses zero."),
    "Fixed Point": ("Fixed Point Iteration", "Rewrites the equation as x = g(x) and feeds each answer back in."),
    "Newton-Raphson": ("Newton-Raphson Method", "Follows the tangent line down to zero."),
    "Secant": ("Secant Method", "Like Newton, with a line through the last two points instead of a derivative."),
}
LINEAR = {
    "Doolittle": ("Doolittle's Method", "Splits A into L and U, then solves in two easy passes."),
    "Thomas": ("Thomas Algorithm", "A fast elimination for matrices with three diagonals."),
    "Jacobi": ("Jacobi's Method", "Updates every unknown using the values of the previous round."),
    "Gauss-Seidel": ("Gauss-Seidel Method", "Like Jacobi, and uses each new value as soon as it is ready."),
}


def check_expression(text):
    """Returns a function of x, or raises ValueError with a message for the person."""
    if not text.strip():
        raise ValueError("Write an equation first, for example x**3 - x - 2.")
    if len(text) > 150:
        raise ValueError("Use an equation shorter than 150 characters.")
    try:
        tree = ast.parse(text.strip().replace("^", "**"), mode="eval")
    except SyntaxError:
        raise ValueError("The equation is not complete. Use * for multiplication, for example 2*x.") from None
    for node in ast.walk(tree):
        # 9**9**9 would keep the server busy for hours
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            uses_x = any(isinstance(n, ast.Name) and n.id == "x" for n in ast.walk(node.right))
            power = node.right.operand if isinstance(node.right, ast.UnaryOp) else node.right
            plain = isinstance(power, ast.Constant) and isinstance(power.value, (int, float)) and power.value <= 50
            if not uses_x and not plain:
                raise ValueError("Use a number up to 50 as the power.")
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "pow":
            raise ValueError("Use ** for powers, for example x**3.")
    return _compile_expr(text)


def estimate(step):
    return next((step[k] for k in ("c", "xr", "x_next", "x_new") if k in step), None)


def curve(f, lo, hi):
    xs = np.linspace(lo, hi, 400)
    ys = []
    for x in xs:
        try:
            ys.append(f(float(x)))
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            ys.append(None)
    return xs, ys


def style(fig, height, x_title, y_title):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor=PAPER, plot_bgcolor=PAPER,
                      font=dict(color=INK, size=14), showlegend=False, xaxis_title=x_title, yaxis_title=y_title)
    fig.update_xaxes(gridcolor="#E3DCCF", zeroline=False)
    fig.update_yaxes(gridcolor="#E3DCCF", zeroline=False)
    return fig


def answer(label, text):
    st.markdown(f'<div class="answer"><span>{label}</span><b>{text}</b></div>', unsafe_allow_html=True)


def error_chart(errors):
    fig = go.Figure(go.Scatter(x=list(range(1, len(errors) + 1)), y=errors, mode="lines+markers",
                               line=dict(color=EMERALD, width=3), marker=dict(size=8)))
    fig.update_yaxes(type="log", exponentformat="power")
    st.plotly_chart(style(fig, 300, "Iteration", "Change from the last step"), width="stretch", config={"displayModeBar": False})


def root_page():
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        name = st.radio("Method", list(ROOT), horizontal=True, key="root_method")
        key, about = ROOT[name]
        st.caption(about)
        fixed = name == "Fixed Point"
        text = st.text_input("g(x), from x = g(x)" if fixed else "f(x) = 0", "cos(x)" if fixed else "x**3 - x - 2",
                             key="g" if fixed else "f", help="sin, cos, tan, exp, log, log10, sqrt, pi and e all work.")
        a, b = st.columns(2)
        if name in ("Bisection", "False Position"):
            args = [a.number_input("From", value=1.0, format="%g"), b.number_input("To", value=2.0, format="%g")]
        elif name == "Secant":
            args = [a.number_input("First guess", value=1.0, format="%g"), b.number_input("Second guess", value=2.0, format="%g")]
        else:
            args = [a.number_input("Starting guess", value=1.0 if fixed else 1.5, format="%g")]
        derivative = st.text_input("f'(x), optional", "", help="Left empty, it is estimated for you.") if name == "Newton-Raphson" else ""
        a, b = st.columns(2)
        tol = a.number_input("Tolerance (%)" if name == "False Position" else "Tolerance", value=1e-6, min_value=1e-14, format="%.0e")
        limit = b.number_input("Most iterations", 1, 500, 50)

    with right:
        try:
            f = check_expression(text)
            extra = [derivative] if name == "Newton-Raphson" else []
            if derivative.strip():
                check_expression(derivative)
            out = METHODS[key]["solver"](text, *args, *extra, float(tol), int(limit))
        except (ValueError, ZeroDivisionError, OverflowError, TypeError) as e:
            st.error(str(e))
            return
        steps = out.get("steps") or []
        if not out["ok"]:
            st.error(out["error"])
            if "opposite signs" in str(out["error"]):
                st.write("The curve has to cross zero between the two ends. Look at the curve and move them.")
        found = estimate(steps[-1]) if steps else out.get("result")
        if out["ok"]:
            last = (steps[-1].get("error_%") if name == "False Position" else steps[-1].get("error_est")) if steps else 0
            reached = last is not None and last <= tol or not steps or len(steps) < limit
            answer(f"Root after {len(steps)} iterations" + ("" if reached else ". The limit came before the tolerance"), f"x = {out['result']:.10g}")

        shown = steps[-1] if steps else None
        if len(steps) > 1:
            n = st.slider("Iteration", 1, len(steps), min(3, len(steps)), key=f"n_{name}_{len(steps)}")
            shown = steps[n - 1]

        points = [p for p in [*args, found if out["ok"] else None] if p is not None and math.isfinite(p)]
        lo, hi = min(points), max(points)
        pad = max((hi - lo) * .25, .5)
        lo, hi = lo - pad, hi + pad
        xs, ys = curve(f, lo, hi)
        fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=CARD, width=3), hovertemplate="x %{x:.4f}<br>y %{y:.4f}<extra></extra>"))
        if fixed:
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#8C8378", dash="dash"), hoverinfo="skip"))
        else:
            fig.add_hline(y=0, line_color="#8C8378")
        if shown:
            x_now = estimate(shown)
            if "c" in shown or "xr" in shown:
                fig.add_vrect(x0=shown.get("a", shown.get("xl")), x1=shown.get("b", shown.get("xu")), fillcolor=LAVENDER, opacity=.45, line_width=0)
            if name == "False Position":
                fig.add_trace(go.Scatter(x=[shown["xl"], shown["xu"]], y=[shown["f(xl)"], shown["f(xu)"]], mode="lines", line=dict(color=TERRACOTTA, width=2)))
            if name == "Newton-Raphson":
                fig.add_trace(go.Scatter(x=[shown["x"], x_now], y=[shown["fx"], 0], mode="lines", line=dict(color=TERRACOTTA, width=2)))
            if name == "Secant":
                fig.add_trace(go.Scatter(x=[shown["x_prev"], shown["x_curr"], x_now], y=[f(shown["x_prev"]), f(shown["x_curr"]), 0],
                                         mode="lines+markers", line=dict(color=TERRACOTTA, width=2)))
            if fixed:
                path = [args[0]] + [estimate(s) for s in steps[:steps.index(shown) + 1]]
                wx, wy = [path[0]], [path[0]]
                for before, after in zip(path, path[1:]):
                    wx += [before, after]
                    wy += [after, after]
                fig.add_trace(go.Scatter(x=wx, y=wy, mode="lines", line=dict(color=TERRACOTTA, width=2)))
            if lo <= x_now <= hi:
                fig.add_trace(go.Scatter(x=[x_now], y=[x_now if fixed else 0], mode="markers", marker=dict(size=15, color=TERRACOTTA, line=dict(color="white", width=2)),
                                         hovertemplate="estimate %{x:.8f}<extra></extra>"))
        fig.update_xaxes(range=[lo, hi])
        st.plotly_chart(style(fig, 430, "x", "g(x)" if fixed else "f(x)"), width="stretch", config={"displayModeBar": False})

    if steps:
        table = pd.DataFrame(steps).drop(columns=["summary", "details", "message"], errors="ignore").rename(columns={"iteration": "iter"})
        errors = [s.get("error_%", s.get("error_est")) for s in steps]
        one, two = st.columns([1.5, 1], gap="large")
        with one:
            st.subheader("Every step")
            st.dataframe(table, hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.8g") for c in table if c != "iter"})
            st.download_button("Download steps as CSV", table.to_csv(index=False), "steps.csv", "text/csv")
        with two:
            st.subheader("How fast it settles")
            error_chart([e if e else None for e in errors])


def linear_page():
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        name = st.radio("Method", list(LINEAR), horizontal=True, key="linear_method")
        key, about = LINEAR[name]
        st.caption(about)
        n = st.number_input("Number of unknowns", 2, 8, 3)
        cols = [f"x{i + 1}" for i in range(n)]
        start = pd.DataFrame([[4.0 if i == j else -1.0 if abs(i - j) == 1 else 0.0 for j in range(n)] for i in range(n)], columns=cols)
        start["b"] = [15.0] + [10.0] * (n - 1)
        st.write("One equation per row. The last column is the right-hand side.")
        grid = st.data_editor(start, hide_index=True, width="stretch", key=f"grid_{n}", num_rows="fixed",
                              column_config={c: st.column_config.NumberColumn(format="%g", required=True) for c in start})
        repeats = METHODS[key]["uses_iterations"]
        if repeats:
            a, b = st.columns(2)
            tol = a.number_input("Tolerance", value=1e-6, min_value=1e-14, format="%.0e", key="ltol")
            limit = b.number_input("Most iterations", 1, 500, 50, key="llimit")
    if grid.isna().any().any():
        right.error("Fill every cell. Write 0 where an unknown is missing.")
        return
    A, rhs = grid[cols].astype(float).values.tolist(), grid["b"].astype(float).tolist()
    with right:
        try:
            out = METHODS[key]["solver"](A, rhs, None, float(tol), int(limit)) if repeats else METHODS[key]["solver"](A, rhs)
        except (ValueError, ZeroDivisionError, OverflowError) as e:
            st.error(str(e))
            return
        steps = out.get("steps") or []
        if not out["ok"]:
            st.error(out["error"])
            if repeats:
                st.write("These methods settle when each diagonal number is larger than the rest of its row added together. Try reordering the equations, or use Doolittle.")
        else:
            x = out["result"]
            answer(f"Solution after {len(steps)} iterations" if repeats else "Solution", "<br>".join(f"{c} = {v:.8g}" for c, v in zip(cols, x)))
            worst = max(abs(sum(p * q for p, q in zip(r, x)) - t) for r, t in zip(A, rhs))
            st.caption(f"Put back into the equations, the largest difference is {worst:.1e}.")
        if repeats and steps:
            error_chart([s["error_est"] or None for s in steps])
    if out["ok"] and "L" in out:
        a, b = st.columns(2, gap="large")
        for box, letter in ((a, "L"), (b, "U")):
            box.subheader(letter)
            box.dataframe(pd.DataFrame(out[letter], columns=cols), hide_index=True, width="stretch")
    elif repeats and steps:
        st.subheader("Every step")
        st.dataframe(pd.DataFrame([[s["iteration"], *s["values"], s["error_est"]] for s in steps], columns=["iter", *cols, "change"]), hide_index=True, width="stretch")
    elif steps:
        with st.expander("Every step"):
            st.dataframe(pd.DataFrame(steps), hide_index=True, width="stretch")


st.title("Numerical Studio")
st.write("Solve an equation or a system, and watch each method close in on the answer.")
roots, systems = st.tabs(["Find a root", "Solve a system"])
with roots:
    root_page()
with systems:
    linear_page()
st.caption("University team project, Numerical Computing, Delta University.")
