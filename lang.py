"""Arabic and English for the web app. Add ?lang=ar to the address to open it in Arabic."""
import streamlit as st


def is_ar():
    return st.session_state.get("lang") == "ar"


def t(en, ar):
    """The text in the language the visitor picked."""
    return ar if is_ar() else en


def rtl(text):
    """Keeps numbers and brackets in the right place when Arabic is drawn in a chart or a table."""
    if is_ar() and isinstance(text, str) and any("\u0600" <= c <= "\u06ff" for c in text) and not text.startswith("\u202b"):
        return "\u202b" + text + "\u202c"
    return text


def _switch(keep):
    st.session_state.lang = "en" if is_ar() else "ar"
    for key in list(st.session_state):  # choices survive the change of their labels
        if str(key).startswith(keep):
            st.session_state[key] = st.session_state[key]
    st.query_params["lang"] = st.session_state.lang


def setup(font, css="", keep=("\0",)):
    """Reads the language, draws the switch, and turns the page right to left for Arabic."""
    if "lang" not in st.session_state:
        st.session_state.lang = "ar" if st.query_params.get("lang") == "ar" else "en"
    style = ".st-key-lang_box { align-items: flex-end; } .st-key-lang_box button { min-height: 2.1rem; padding: .2rem 1rem; }"
    if is_ar():
        family = font.replace(" ", "+")
        style = f"@import url('https://fonts.googleapis.com/css2?family={family}:wght@400;500;700;800&display=swap');" + style + f"""
[data-testid="stMain"] {{ direction: rtl; }}
.stApp :is(h1, h2, h3, h4, p, li, label, button, input, summary, a, small, b, div.stMarkdown), [data-baseweb="popover"] li {{
    font-family: '{font}', sans-serif !important; letter-spacing: 0 !important; }}
.stApp :is([data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"], [data-testid="stHeading"]) {{ text-align: right; }}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] :is(p, li) {{ text-align: right; }}
[data-testid="stMain"] button [data-testid="stMarkdownContainer"] :is(p, div) {{ text-align: center; }}
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-baseweb="slider"], .ltr {{ direction: ltr; }}
[data-testid="stMain"] :is(input[type="number"], input[type="text"]) {{ text-align: right; }}
""" + css
    st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)
    with st.container(key="lang_box"):
        st.button("English" if is_ar() else "العربية", key="lang_button", on_click=_switch, args=(tuple(keep),))


def rtl_chart(fig, font):
    """Arabic font and text order, and the title on the right where the reader starts."""
    if not is_ar():
        return fig
    for trace in fig.data:
        for axis in ("x", "y"):
            values = getattr(trace, axis, None)
            if values is not None and len(values) and isinstance(values[0], str):
                trace[axis] = [rtl(v) for v in values]
        trace.name = rtl(trace.name)
        if isinstance(trace.text, (list, tuple)):
            trace.text = [rtl(v) for v in trace.text]
    for axis in (fig.layout.xaxis, fig.layout.yaxis):
        axis.title.text = rtl(axis.title.text)
        if axis.categoryarray is not None:
            axis.categoryarray = [rtl(v) for v in axis.categoryarray]
    fig.update_layout(font_family=f"{font}, sans-serif", title=dict(text=rtl(fig.layout.title.text), font_family=f"{font}, sans-serif", x=1, xanchor="right", xref="paper"))
    return fig
