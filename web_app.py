"""Numerical Studio in the browser. Run:  streamlit run web_app.py"""
import ast
import math
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lang import is_ar, rtl_chart, setup, t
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
AR_FONT = "Rubik"
setup(AR_FONT, ".answer b { direction: ltr; text-align: right; } [data-testid=stTextInput] input, [data-testid=stNumberInput] input { direction: ltr; }", keep=("root_method", "linear_method"))

ROOT = {
    "Bisection": ("Bisection Method", t("Halves the interval and keeps the half where the sign changes.", "تقسم الفترة إلى نصفين وتحتفظ بالنصف الذي تتغير فيه الإشارة.")),
    "False Position": ("False Position Method", t("Draws a straight line between the two ends and moves to where it crosses zero.", "ترسم خطًا مستقيمًا بين الطرفين وتنتقل إلى نقطة تقاطعه مع الصفر.")),
    "Fixed Point": ("Fixed Point Iteration", t("Rewrites the equation as x = g(x) and feeds each answer back in.", "تكتب المعادلة على صورة x = g(x) وتعيد إدخال كل ناتج من جديد.")),
    "Newton-Raphson": ("Newton-Raphson Method", t("Follows the tangent line down to zero.", "تتبع خط المماس حتى الصفر.")),
    "Secant": ("Secant Method", t("Like Newton, with a line through the last two points instead of a derivative.", "مثل نيوتن، لكن بخط يمر بآخر نقطتين بدل المشتقة.")),
}
LINEAR = {
    "Doolittle": ("Doolittle's Method", t("Splits A into L and U, then solves in two easy passes.", "تحلل A إلى L وU ثم تحل في خطوتين سهلتين.")),
    "Thomas": ("Thomas Algorithm", t("A fast elimination for matrices with three diagonals.", "حذف سريع للمصفوفات ثلاثية الأقطار.")),
    "Jacobi": ("Jacobi's Method", t("Updates every unknown using the values of the previous round.", "تحدّث كل مجهول باستخدام قيم الدورة السابقة.")),
    "Gauss-Seidel": ("Gauss-Seidel Method", t("Like Jacobi, and uses each new value as soon as it is ready.", "مثل جاكوبي، لكنها تستخدم كل قيمة جديدة فور حسابها.")),
}

AR_METHODS = {"Bisection": "التنصيف", "False Position": "الموضع الزائف", "Fixed Point": "النقطة الثابتة", "Newton-Raphson": "نيوتن-رافسون", "Secant": "القاطع",
              "Doolittle": "دوليتل", "Thomas": "توماس", "Jacobi": "جاكوبي", "Gauss-Seidel": "جاوس-سايدل"}
# The methods answer in English. Each pattern is followed by what the Arabic page shows instead.
AR_ERRORS = [
    (r"opposite signs", "الفترة غير مناسبة: يجب أن تكون إشارتا f عند الطرفين مختلفتين."),
    (r"strictly less|must be less than", "يجب أن يكون بداية الفترة أصغر من نهايتها."),
    (r"Unsupported (?:symbol|identifier)[^']*'(.+?)'", r"الرمز \1 غير مدعوم في المعادلة."),
    (r"standard math functions", "الدوال المسموحة هي الدوال الرياضية المعروفة مثل sin وcos وexp وlog وsqrt."),
    (r"Unsupported construct", "المعادلة تحتوي على صيغة غير مدعومة."),
    (r"Derivative is zero.*iteration (\d+)", r"المشتقة تساوي صفرًا أو قريبة منه في التكرار \1، ولا يمكن القسمة على صفر. جرّب قيمة ابتدائية أخرى."),
    (r"zero denominator|Division by zero \(f", "المقام يساوي صفرًا، فلا يمكن حساب الخطوة التالية. جرّب قيمًا ابتدائية أخرى."),
    (r"not tridiagonal", "المصفوفة ليست ثلاثية الأقطار. هذه الطريقة تحتاج أصفارًا خارج الأقطار الثلاثة الوسطى."),
    (r"pivot|diagonal element|Division by zero", "يوجد صفر على القطر الرئيسي، ولا يمكن القسمة عليه. جرّب تبديل ترتيب المعادلات."),
    (r"not converge|diverg|overflow|out of range", "الطريقة لم تصل إلى حل خلال عدد التكرارات المسموح."),
    (r"math domain|non-finite|invalid value|evaluating|evaluation", "لا يمكن حساب الدالة عند إحدى النقاط، مثل لوغاريتم رقم سالب أو القسمة على صفر."),
]


def error_text(message):
    message = str(message)
    if not is_ar() or re.search("[\u0600-\u06ff]", message):
        return message
    for pattern, arabic in AR_ERRORS:
        found = re.search(pattern, message)
        if found:
            return found.expand(arabic)
    return "تعذر الحساب. " + message


def method_name(name):
    return t(name, f"{AR_METHODS.get(name)} ({name})")


def check_expression(text):
    """Returns a function of x, or raises ValueError with a message for the person."""
    if not text.strip():
        raise ValueError(t("Write an equation first, for example x**3 - x - 2.", "اكتب معادلة أولًا، مثل x**3 - x - 2."))
    if len(text) > 150:
        raise ValueError(t("Use an equation shorter than 150 characters.", "استخدم معادلة أقصر من 150 حرفًا."))
    try:
        tree = ast.parse(text.strip().replace("^", "**"), mode="eval")
    except SyntaxError:
        raise ValueError(t("The equation is not complete. Use * for multiplication, for example 2*x.", "المعادلة غير مكتملة. استخدم * للضرب، مثل 2*x.")) from None
    for node in ast.walk(tree):
        # 9**9**9 would keep the server busy for hours
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            uses_x = any(isinstance(n, ast.Name) and n.id == "x" for n in ast.walk(node.right))
            power = node.right.operand if isinstance(node.right, ast.UnaryOp) else node.right
            plain = isinstance(power, ast.Constant) and isinstance(power.value, (int, float)) and power.value <= 50
            if not uses_x and not plain:
                raise ValueError(t("Use a number up to 50 as the power.", "استخدم رقمًا لا يزيد عن 50 للأس."))
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "pow":
            raise ValueError(t("Use ** for powers, for example x**3.", "استخدم ** للأس، مثل x**3."))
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
    return rtl_chart(fig, AR_FONT)


def answer(label, text):
    st.markdown(f'<div class="answer"><span>{label}</span><b>{text}</b></div>', unsafe_allow_html=True)


def error_chart(errors):
    fig = go.Figure(go.Scatter(x=list(range(1, len(errors) + 1)), y=errors, mode="lines+markers",
                               line=dict(color=EMERALD, width=3), marker=dict(size=8)))
    fig.update_yaxes(type="log", exponentformat="power")
    st.plotly_chart(style(fig, 300, t("Iteration", "التكرار"), t("Change from the last step", "التغير عن الخطوة السابقة")), width="stretch", config={"displayModeBar": False})


def root_page():
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        name = st.radio(t("Method", "الطريقة"), list(ROOT), format_func=method_name, horizontal=True, key="root_method")
        key, about = ROOT[name]
        st.caption(about)
        fixed = name == "Fixed Point"
        text = st.text_input(t("g(x), from x = g(x)", "g(x) من x = g(x)") if fixed else "f(x) = 0", "cos(x)" if fixed else "x**3 - x - 2",
                             key="g" if fixed else "f", help=t("sin, cos, tan, exp, log, log10, sqrt, pi and e all work.", "يمكن استخدام sin وcos وtan وexp وlog وlog10 وsqrt وpi وe."))
        a, b = st.columns(2)
        if name in ("Bisection", "False Position"):
            args = [a.number_input(t("From", "من"), key="r_from", value=1.0, format="%g"), b.number_input(t("To", "إلى"), key="r_to", value=2.0, format="%g")]
        elif name == "Secant":
            args = [a.number_input(t("First guess", "القيمة الأولى"), key="r_first", value=1.0, format="%g"), b.number_input(t("Second guess", "القيمة الثانية"), key="r_second", value=2.0, format="%g")]
        else:
            args = [a.number_input(t("Starting guess", "القيمة الابتدائية"), key=f"r_start_{name}", value=1.0 if fixed else 1.5, format="%g")]
        derivative = st.text_input(t("f'(x), optional", "f'(x)، اختياري"), "", key="df", help=t("Left empty, it is estimated for you.", "إذا تركتها فارغة ستُحسب تقريبيًا.")) if name == "Newton-Raphson" else ""
        a, b = st.columns(2)
        tol = a.number_input(key="rtol", label=t("Tolerance (%)", "الدقة المطلوبة (%)") if name == "False Position" else t("Tolerance", "الدقة المطلوبة"), value=1e-6, min_value=1e-14, format="%.0e")
        limit = b.number_input(t("Most iterations", "أقصى عدد تكرارات"), 1, 500, 50, key="rlimit")

    with right:
        try:
            f = check_expression(text)
            extra = [derivative] if name == "Newton-Raphson" else []
            if derivative.strip():
                check_expression(derivative)
            out = METHODS[key]["solver"](text, *args, *extra, float(tol), int(limit))
        except (ValueError, ZeroDivisionError, OverflowError, TypeError) as e:
            st.error(error_text(e))
            return
        steps = out.get("steps") or []
        if not out["ok"]:
            st.error(error_text(out["error"]))
            if "opposite signs" in str(out["error"]):
                st.write(t("The curve has to cross zero between the two ends. Look at the curve and move them.", "يجب أن يقطع المنحنى الصفر بين الطرفين. انظر إلى الرسم وغيّر مكانهما."))
        found = estimate(steps[-1]) if steps else out.get("result")
        if out["ok"]:
            last = (steps[-1].get("error_%") if name == "False Position" else steps[-1].get("error_est")) if steps else 0
            reached = last is not None and last <= tol or not steps or len(steps) < limit
            answer(t(f"Root after {len(steps)} iterations", f"الجذر، عدد التكرارات {len(steps)}") + ("" if reached else t(". The limit came before the tolerance", ". انتهى عدد التكرارات قبل الوصول إلى الدقة")), f"x = {out['result']:.10g}")

        shown = steps[-1] if steps else None
        if len(steps) > 1:
            n = st.slider(t("Iteration", "التكرار"), 1, len(steps), min(3, len(steps)), key=f"n_{name}_{len(steps)}")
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
                                         hovertemplate=t("estimate %{x:.8f}<extra></extra>", "التقدير %{x:.8f}<extra></extra>")))
        fig.update_xaxes(range=[lo, hi])
        st.plotly_chart(style(fig, 430, "x", "g(x)" if fixed else "f(x)"), width="stretch", config={"displayModeBar": False})

    if steps:
        table = pd.DataFrame(steps).drop(columns=["summary", "details", "message"], errors="ignore").rename(columns={"iteration": "iter"})
        if is_ar():
            table = table.rename(columns={"iter": "التكرار", "error_est": "الخطأ", "error_%": "الخطأ %"})
        errors = [s.get("error_%", s.get("error_est")) for s in steps]
        one, two = st.columns([1.5, 1], gap="large")
        with one:
            st.subheader(t("Every step", "كل الخطوات"))
            st.dataframe(table, hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.8g") for c in table if c not in ("iter", "التكرار")})
            st.download_button(t("Download steps as CSV", "تنزيل الخطوات كملف CSV"), table.to_csv(index=False), "steps.csv", "text/csv")
        with two:
            st.subheader(t("How fast it settles", "سرعة الوصول إلى الحل"))
            error_chart([e if e else None for e in errors])


def linear_page():
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        name = st.radio(t("Method", "الطريقة"), list(LINEAR), format_func=method_name, horizontal=True, key="linear_method")
        key, about = LINEAR[name]
        st.caption(about)
        n = st.number_input(t("Number of unknowns", "عدد المجاهيل"), 2, 8, 3, key="unknowns")
        cols = [f"x{i + 1}" for i in range(n)]
        start = pd.DataFrame([[4.0 if i == j else -1.0 if abs(i - j) == 1 else 0.0 for j in range(n)] for i in range(n)], columns=cols)
        start["b"] = [15.0] + [10.0] * (n - 1)
        st.write(t("One equation per row. The last column is the right-hand side.", "كل صف معادلة، والعمود الأخير هو الطرف الأيمن."))
        grid = st.data_editor(start, hide_index=True, width="stretch", key=f"grid_{n}", num_rows="fixed",
                              column_config={c: st.column_config.NumberColumn(format="%g", required=True) for c in start})
        repeats = METHODS[key]["uses_iterations"]
        if repeats:
            a, b = st.columns(2)
            tol = a.number_input(t("Tolerance", "الدقة المطلوبة"), value=1e-6, min_value=1e-14, format="%.0e", key="ltol")
            limit = b.number_input(t("Most iterations", "أقصى عدد تكرارات"), 1, 500, 50, key="llimit")
    if grid.isna().any().any():
        right.error(t("Fill every cell. Write 0 where an unknown is missing.", "املأ كل الخانات. اكتب 0 إذا كان المجهول غير موجود."))
        return
    A, rhs = grid[cols].astype(float).values.tolist(), grid["b"].astype(float).tolist()
    with right:
        try:
            out = METHODS[key]["solver"](A, rhs, None, float(tol), int(limit)) if repeats else METHODS[key]["solver"](A, rhs)
        except (ValueError, ZeroDivisionError, OverflowError) as e:
            st.error(error_text(e))
            return
        steps = out.get("steps") or []
        if not out["ok"]:
            st.error(error_text(out["error"]))
            if repeats:
                st.write(t("These methods settle when each diagonal number is larger than the rest of its row added together. Try reordering the equations, or use Doolittle.", "تصل هذه الطرق إلى الحل عندما يكون كل رقم على القطر أكبر من مجموع باقي صفه. جرّب تبديل ترتيب المعادلات، أو استخدم دوليتل."))
        else:
            x = out["result"]
            answer(t(f"Solution after {len(steps)} iterations", f"الحل، عدد التكرارات {len(steps)}") if repeats else t("Solution", "الحل"), "<br>".join(f"{c} = {v:.8g}" for c, v in zip(cols, x)))
            worst = max(abs(sum(p * q for p, q in zip(r, x)) - t) for r, t in zip(A, rhs))
            st.caption(t(f"Put back into the equations, the largest difference is {worst:.1e}.", f"بعد التعويض في المعادلات، أكبر فرق هو {worst:.1e}."))
        if repeats and steps:
            error_chart([s["error_est"] or None for s in steps])
    if out["ok"] and "L" in out:
        a, b = st.columns(2, gap="large")
        for box, letter in ((a, "L"), (b, "U")):
            box.subheader(letter)
            box.dataframe(pd.DataFrame(out[letter], columns=cols), hide_index=True, width="stretch")
    elif repeats and steps:
        st.subheader(t("Every step", "كل الخطوات"))
        st.dataframe(pd.DataFrame([[s["iteration"], *s["values"], s["error_est"]] for s in steps], columns=[t("iter", "التكرار"), *cols, t("change", "التغير")]), hide_index=True, width="stretch")
    elif steps:
        with st.expander(t("Every step", "كل الخطوات")):
            st.dataframe(pd.DataFrame(steps), hide_index=True, width="stretch")


st.title("Numerical Studio")
st.write(t("Solve an equation or a system, and watch each method close in on the answer.", "حل معادلة أو نظام معادلات، وشاهد كل طريقة وهي تقترب من الإجابة."))
roots, systems = st.tabs([t("Find a root", "إيجاد جذر"), t("Solve a system", "حل نظام معادلات")])
with roots:
    root_page()
with systems:
    linear_page()
st.caption(t("University team project, Numerical Computing, Delta University.", "مشروع جماعي لمادة الحسابات العددية، جامعة الدلتا."))
