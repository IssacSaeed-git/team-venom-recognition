"""Dashboard theme (black / gold / crimson / lilac / neon green)."""
import streamlit as st

GOLD = "#E3B341"; GOLD_LIGHT = "#F5D67B"; CRIMSON = "#DC143C"
LILAC = "#C4A6E8"; NEON = "#39FF14"; BG = "#050505"; PANEL = "#171126"
TEXT = "#F5EFE0"; MUTED = "#B9AED6"
PALETTE = [GOLD, CRIMSON, LILAC, NEON, GOLD_LIGHT, "#8B5CF6", "#FF6B81", "#7CFC9A"]


def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;800&family=Inter:wght@400;600;800&display=swap');
    .stApp{background:radial-gradient(1100px 500px at 85% -10%,#2a1245 0%,#050505 55%)!important;color:#F5EFE0;font-family:Inter,sans-serif}
    [data-testid="stSidebar"]{background:linear-gradient(180deg,#0b0616,#050505)!important;border-right:2px solid #E3B341}
    [data-testid="stSidebar"] *{color:#F5EFE0}
    h1,h2,h3{font-family:Cinzel,serif!important;color:#E3B341!important;letter-spacing:.5px}
    h1{font-size:2.6rem!important;text-shadow:0 0 24px rgba(227,179,65,.35)}
    .venom-card{background:linear-gradient(145deg,#1d1433,#100a20);border:1.5px solid #E3B341;border-radius:16px;
      padding:16px 18px;box-shadow:0 8px 28px rgba(0,0,0,.55),inset 0 1px 0 rgba(245,214,123,.25);margin-bottom:12px}
    .venom-label{color:#B9AED6;font-size:.78rem;font-weight:700;letter-spacing:2px;text-transform:uppercase}
    .venom-value{color:#E3B341;font-size:2.1rem;font-weight:800;line-height:1.15}
    .venom-sub{color:#39FF14;font-size:.85rem;font-weight:600}
    .venom-badge{display:inline-block;border:1.5px solid #E3B341;color:#E3B341;border-radius:999px;
      padding:4px 14px;font-weight:700;font-size:.82rem;background:rgba(227,179,65,.08)}
    .venom-demo{border:2px solid #DC143C;background:rgba(220,20,60,.14);color:#FFD7DE;border-radius:14px;
      padding:12px 16px;font-weight:700;margin:10px 0}
    .venom-pred{color:#39FF14;font-size:1.35rem;font-weight:800}
    div[data-testid="stRadio"] label{background:#1d1433;border:1px solid #3a2a5e;border-radius:12px;padding:8px 12px;margin:3px 0;width:100%}
    div[data-testid="stRadio"] label:has(input:checked){background:linear-gradient(90deg,#E3B341,#F5D67B);color:#050505!important}
    div[data-testid="stRadio"] label:has(input:checked) *{color:#050505!important;font-weight:800}
    .stButton>button{background:linear-gradient(90deg,#E3B341,#F5D67B)!important;color:#050505!important;font-weight:800!important;
      border:none!important;border-radius:12px!important;padding:.7rem 1.2rem!important;width:100%}
    .stButton>button:hover{box-shadow:0 0 18px rgba(227,179,65,.65)}
    .stDownloadButton>button{background:#1d1433!important;color:#E3B341!important;border:1.5px solid #E3B341!important;border-radius:12px!important;font-weight:700}
    [data-testid="stFileUploader"]{border:1.5px dashed #E3B341;border-radius:16px;padding:10px;background:rgba(227,179,65,.05)}
    [data-testid="stCameraInput"]{border:1.5px dashed #DC143C;border-radius:16px;padding:10px;background:rgba(220,20,60,.06)}
    [data-testid="stCameraInput"] button{background:linear-gradient(90deg,#DC143C,#E3B341)!important;color:#050505!important;font-weight:800!important;border:none!important;border-radius:12px!important}
    [data-testid="stDataFrame"]{border:1px solid #3a2a5e;border-radius:12px}
    .stAlert{border-radius:14px}
    hr{border-color:#3a2a5e!important}
    </style>""", unsafe_allow_html=True)


def metric_card(label, value, sub=""):
    st.markdown(f'<div class="venom-card"><div class="venom-label">{label}</div>'
                f'<div class="venom-value">{value}</div><div class="venom-sub">{sub}</div></div>',
                unsafe_allow_html=True)


def style_ax(ax, title=""):
    ax.set_facecolor(PANEL); ax.figure.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=9)
    for s in ax.spines.values():
        s.set_color("#3a2a5e")
    ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
    if title:
        ax.set_title(title, color=GOLD, fontsize=13, fontweight="bold", loc="left")
    ax.grid(True, color="#3a2a5e", alpha=.45, linewidth=.6)
    return ax
