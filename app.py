"""holt+track — dashboard peramalan Holt-Winters (Streamlit).

Jalankan:  python -m streamlit run app.py
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from hw_engine import holt_winters, lewis_label, optimize_params

st.set_page_config(page_title="holt+track · Peramalan Holt-Winters", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

SAMPLE = Path(__file__).parent / "data" / "contoh_kereta_jawa_2021_2026.xlsx"
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
FONT = "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap"

# =====================================================================================
# SISTEM DESAIN — satu-satunya sumber ukuran. Semua elemen memakai token di bawah ini.
#   Font   : 2 font saja — Plus Jakarta Sans (UI/heading) & JetBrains Mono (data/angka teknis)
#   Jarak  : 8 (rapat) · 16 (dalam kartu) · 20/24 (antar kartu & padding kartu)
#   Radius : 16 (kartu) · 10 (input/chip)
# =====================================================================================
T = {
    "@F11@": "11px", "@F12@": "12px", "@F14@": "14px", "@F16@": "16px", "@F28@": "28px",
    "@S8@": "8px", "@S16@": "16px", "@S24@": "24px",
    "@R16@": "16px", "@R10@": "10px",
    "@NAVY@": "#12123F", "@MUTED@": "#5E5E8F", "@INDIGO@": "#4338CA", "@VIOLET@": "#7C7CF5", "@LILAC@": "#B9B7F7",
    "@BG@": "#F4F5FB", "@LINE@": "#E4E5F2", "@TRACK@": "#EAEAF6",
    "@SHADOW@": "0 1px 3px rgba(18,18,63,.04), 0 8px 24px rgba(32,32,100,.045)",
    "@FONT@": "'Plus Jakarta Sans',system-ui,sans-serif",
    "@MONO@": "'JetBrains Mono',ui-monospace,monospace",
}
NAVY, INDIGO, VIOLET, LILAC, MUTED = T["@NAVY@"], T["@INDIGO@"], T["@VIOLET@"], T["@LILAC@"], T["@MUTED@"]


def tok(text: str) -> str:
    for k, v in T.items():
        text = text.replace(k, v)
    return text


CSS = """
<style>
@import url('__FONT_URL__');
html, body, .stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button,
.stApp input, .stApp textarea, .stApp li, .stApp td, .stApp th,
.stApp span:not([data-testid="stIconMaterial"]):not([class*="material"]):not(.mono) { font-family: @FONT@; }
.mono { font-family: @MONO@ !important; font-variant-numeric: tabular-nums; }
#MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stToolbar"] { display: none !important; }
[data-testid="stHeader"] {
  background: transparent !important;
  height: 0 !important;
  min-height: 0 !important;
  overflow: visible !important;
  pointer-events: none;
}
[data-testid="stHeader"] button { pointer-events: auto; }

/* ============ halaman penuh ============ */
.stApp { background: @BG@; -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale; }
[data-testid="stMainBlockContainer"] { max-width: 100%; padding: 20px @S24@ 28px @S24@ !important; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { gap: 20px; }
[data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] { gap: 20px; }
[data-testid="stElementContainer"]:has(iframe) { margin: -10px -16px -18px -16px; width: calc(100% + 32px) !important; max-width: none !important; }

/* ============ kartu ============ */
.st-key-chartcard, .st-key-modelcard, .st-key-evalcard, .st-key-rightpanel {
  background: #fff; border: 1px solid @LINE@; border-radius: @R16@; padding: 22px @S24@; box-shadow: @SHADOW@;
  gap: @S16@;
}
.st-key-chartcard [data-testid="stHorizontalBlock"], .st-key-modelcard [data-testid="stHorizontalBlock"] { gap: @S16@; }

/* ============ tipografi (2 font: Plus Jakarta Sans + JetBrains Mono) ============ */
.stApp .hello {
  font-family: @FONT@; font-size: @F28@ !important; font-weight: 800; color: #2B2BB5;
  letter-spacing: -0.03em; line-height: 1.2; margin: 0;
}
.stApp .hello b { font-weight: 800; color: #111118; }
.stApp .shift-wrap { display: flex; justify-content: flex-end; align-items: center; }
.stApp .shift {
  display: inline-flex; align-items: center; gap: 8px; font-size: @F12@ !important; font-weight: 500;
  color: @MUTED@; background: #fff; border: 1px solid @LINE@; border-radius: @R10@;
  padding: 7px 12px; margin: 0; box-shadow: 0 1px 2px rgba(18,18,63,.035);
}
.stApp .shift .dot { width: 7px; height: 7px; border-radius: 99px; background: @INDIGO@; flex: none; }
.stApp .shift span.model-name { color: @NAVY@; font-weight: 700; }
.stApp .shift span.mono { color: @MUTED@; font-size: 11.5px; font-weight: 500; }
.stApp .ct { font-size: @F16@ !important; font-weight: 700; color: @NAVY@; letter-spacing: -0.015em; margin: 0; line-height: 1.3; }
.stApp .cs { font-size: @F12@ !important; font-weight: 500; color: @MUTED@; margin: 4px 0 0 0; line-height: 1.45; }
.stApp [data-testid="stTab"], .stApp button[data-baseweb="tab"] { font-size: @F14@; font-weight: 600; color: @MUTED@; }
.stApp button[data-baseweb="tab"][aria-selected="true"] { color: @NAVY@ !important; font-weight: 700; }
.stApp [data-baseweb="tab-list"] { gap: 12px; border-bottom: 1px solid @LINE@; }
.stApp [data-baseweb="tab-highlight"] { background-color: @INDIGO@ !important; height: 2px !important; }
.stApp [data-testid="stCaptionContainer"] { font-size: @F12@; }
.stApp sub { font-size: @F11@; line-height: 0; }
.stApp .katex { font-size: @F16@ !important; }
/* Streamlit memberi margin-bawah -16px pada blok markdown; dinolkan agar jarak mengikuti token */
.stApp [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.stApp [data-baseweb="select"] > div {
  min-height: 38px; border-radius: @R10@; font-size: @F14@; font-weight: 500;
  border-color: @LINE@ !important; background-color: #FAF9FF !important;
}
.stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stToggle"] p { font-size: @F14@; font-weight: 500; color: @NAVY@; }

/* ============ ringkasan model ============ */
.phases { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }
.pill {
  display: inline-flex; align-items: center; gap: 6px; font-family: @MONO@; font-size: 11.5px; font-weight: 600;
  color: @NAVY@; background: #FAF9FF; border: 1px solid @LINE@; border-radius: 8px; padding: 4px 10px; margin-bottom: @S8@;
}
.pill i { display: inline-block; width: 7px; height: 7px; border-radius: 99px; flex: none; }
.track { height: 6px; background: @TRACK@; border-radius: 99px; overflow: hidden; }
.fill { height: 100%; border-radius: 99px; }
.legend { display: flex; gap: @S16@; font-size: @F12@; font-weight: 600; color: @MUTED@; justify-content: flex-end; align-items: center; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.facts { display: grid; grid-template-columns: repeat(4, 1fr); gap: @S16@; margin-top: 20px; }
.fact { background: #F8F8FD; border: 1px solid @LINE@; border-radius: 12px; padding: 14px @S16@; }
.fact span { display: block; font-size: @F12@; font-weight: 500; color: @MUTED@; margin-bottom: 6px; }
.fact b { font-family: @MONO@; font-size: 15px; color: @NAVY@; font-weight: 700; font-variant-numeric: tabular-nums; }

/* ============ tabel evaluasi ============ */
table.m { width: 100%; border-collapse: collapse; font-size: @F14@; }
table.m th {
  text-align: left; font-family: @MONO@; font-size: @F11@; letter-spacing: .06em; text-transform: uppercase; color: @MUTED@;
  padding: 10px @S16@; border-bottom: 1px solid @LINE@; font-weight: 600;
}
table.m th.r { text-align: right; }
table.m td { padding: 11px @S16@; border-bottom: 1px solid #F1F1F9; color: @NAVY@; font-weight: 500; vertical-align: middle; }
table.m td em { display: block; font-style: normal; font-size: @F12@; font-weight: 400; color: @MUTED@; margin-top: 2px; }
table.m td.n { text-align: right; font-family: @MONO@; font-size: 13px; font-variant-numeric: tabular-nums; font-weight: 600; }
table.m tr.hl td { background: #F6F5FE; }
table.m tr:hover td { background: #FAFAFE; }
.tag { display: inline-block; padding: 3px 10px; border-radius: 99px; font-family: @FONT@; font-size: @F12@; font-weight: 700; }
.t-ok { background: #E4F6ED; color: #117A46; border: 1px solid rgba(17,122,70,.16); }
.t-mid { background: #FFF2D8; color: #8F5A00; border: 1px solid rgba(143,90,0,.16); }
.t-bad { background: #FDE5E5; color: #B42323; border: 1px solid rgba(180,35,35,.16); }

/* ============ daftar ramalan ============ */
.fh, .fi { display: grid; grid-template-columns: 1.3fr 1fr 1fr; gap: @S8@; align-items: center; padding: 0 @S16@; }
.fh { font-family: @MONO@; font-size: @F11@; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: @MUTED@; margin-bottom: @S8@; }
.fh span:nth-child(n+2), .fi .v, .fi .d { text-align: right; }
.fl { max-height: 452px; overflow-y: auto; display: flex; flex-direction: column; gap: @S8@; padding-right: 4px; }
.fl::-webkit-scrollbar { width: 5px; }
.fl::-webkit-scrollbar-track { background: transparent; }
.fl::-webkit-scrollbar-thumb { background: #D7D7EE; border-radius: 99px; }
.fi {
  background: #F9F9FD; border: 1px solid @LINE@; border-radius: @R10@; padding: 11px @S16@;
  font-size: @F14@; color: @NAVY@; transition: border-color .15s ease, background .15s ease;
}
.fi:hover { border-color: #C9C8F2; background: #fff; }
.fi.sel { background: #fff; border-color: #5B5BF0; box-shadow: 0 2px 10px rgba(91,91,240,.12); }
.fi .l { display: flex; align-items: center; gap: @S8@; font-weight: 600; white-space: nowrap; }
.fi .l svg { width: 15px; height: 15px; stroke: @VIOLET@; fill: none; stroke-width: 2; flex: none; }
.fi .v { font-family: @MONO@; font-size: 13.5px; font-variant-numeric: tabular-nums; font-weight: 700; color: @INDIGO@; }
.fi .d { font-family: @MONO@; font-size: 11.5px; font-weight: 600; white-space: nowrap; }
.up { color: #117A46; } .dn { color: #C23030; }

/* ============ sidebar: bersih, tinggi penuh ============ */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0B0C3A 0%, #101165 72%, #1B1C8F 100%); border: 0; }
section[data-testid="stSidebar"] > div { background: transparent; }
[data-testid="stSidebarHeader"] { height: 18px; padding: 0; }
[data-testid="stSidebarContent"] { padding: 0 @S16@ @S24@ @S16@; }
[data-testid="stSidebarUserContent"] { padding: 0; }
[data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] { gap: 14px; }
section[data-testid="stSidebar"] * { color: #E6E7FF; }
.brand { display: flex; align-items: center; gap: 12px; padding: 4px 2px 6px 2px; }
.brand .mark {
  width: 38px; height: 38px; border-radius: 11px; background: linear-gradient(135deg, #6D6DFA, #4338CA);
  display: grid; place-items: center; box-shadow: 0 6px 18px rgba(67,56,202,.48), inset 0 1px 0 rgba(255,255,255,.22); flex: none;
}
.brand .mark svg { width: 20px; height: 20px; stroke: #fff; fill: none; stroke-width: 2.3; stroke-linecap: round; stroke-linejoin: round; }
.brand b { display: block; font-size: 16.5px; font-weight: 800; letter-spacing: -0.025em; color: #fff; line-height: 1.2; }
.brand b i { font-style: normal; color: #9C9CFF; }
.brand span { display: block; font-size: @F12@; font-weight: 500; color: #A9ABDD; line-height: 1.3; }
[class*="st-key-sb_"] {
  background: rgba(255,255,255,.048); border: 1px solid rgba(255,255,255,.10);
  border-radius: 14px; padding: 14px; gap: 12px;
}
.stApp .gt, section[data-testid="stSidebar"] .gt {
  font-family: @MONO@ !important; font-size: 11.5px !important; font-weight: 700 !important;
  letter-spacing: .1em; text-transform: uppercase; color: #B8BBFF !important; margin: 0;
}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { font-size: 13px; font-weight: 600; color: #E6E7FF; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"], section[data-testid="stSidebar"] small {
  color: #A9ABDD !important; font-size: @F12@; line-height: 1.45;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
  background: rgba(255,255,255,.04); border: 1px dashed rgba(255,255,255,.26);
  border-radius: 12px; padding: 12px; gap: 10px;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] > div > span {
  font-size: 12.5px; font-weight: 600; color: #E6E7FF; line-height: 1.35;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small {
  font-size: 11px !important; color: #9C9FD6 !important; white-space: normal;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
  background: rgba(255,255,255,.11); border: 1px solid rgba(255,255,255,.18); border-radius: 8px;
  color: #fff; font-size: 12.5px; font-weight: 600; padding: 6px 12px; transition: background .15s ease;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover {
  background: rgba(255,255,255,.18); border-color: rgba(255,255,255,.28);
}
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: rgba(255,255,255,.075) !important; border: 1px solid rgba(255,255,255,.15) !important; border-radius: @R10@ !important;
  color: #fff !important; min-height: 38px; font-size: 13.5px;
}
section[data-testid="stSidebar"] [data-baseweb="select"] input {
  background: transparent !important; border: 0 !important; box-shadow: none !important; min-height: 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stTextInput"] input,
section[data-testid="stSidebar"] [data-testid="stNumberInput"] input {
  background: rgba(255,255,255,.075) !important; border: 1px solid rgba(255,255,255,.15) !important; border-radius: @R10@ !important;
  color: #fff !important; min-height: 38px; font-size: 13.5px;
}
section[data-testid="stSidebar"] [data-testid="stNumberInput"] input { font-family: @MONO@; font-weight: 600; }
section[data-testid="stSidebar"] [data-testid="stNumberInput"] > div > div {
  background: rgba(255,255,255,.075) !important; border-radius: @R10@; border: 1px solid rgba(255,255,255,.15) !important;
}
section[data-testid="stSidebar"] [data-testid="stNumberInput"] > div > div input { border: 0 !important; background: transparent !important; }
section[data-testid="stSidebar"] [data-testid="stNumberInput"] button { background: transparent; border: 0; color: #C5C7FF; }
section[data-testid="stSidebar"] [data-testid="stSegmentedControl"] { width: 100%; }
section[data-testid="stSidebar"] [data-testid="stSegmentedControl"] button {
  flex: 1; background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14); font-size: 13px; font-weight: 600;
}
section[data-testid="stSidebar"] [data-testid="stBaseButton-segmented_controlActive"] {
  background: #5B5BF0 !important; border-color: #6B6BF5 !important; color: #fff; font-weight: 700;
}
section[data-testid="stSidebar"] [role="slider"] { background: #fff; box-shadow: 0 0 0 4px rgba(124,124,245,.42); }
section[data-testid="stSidebar"] [data-testid="stDownloadButton"] { width: 100%; }
section[data-testid="stSidebar"] [data-testid="stDownloadButton"] button {
  width: 100%; height: 42px; background: linear-gradient(135deg, #5B5BF0, #7676F5);
  border: 1px solid rgba(255,255,255,.16); border-radius: 11px; font-size: 13.5px; font-weight: 700; color: #fff;
  box-shadow: 0 6px 18px rgba(40,36,160,.45); transition: transform .15s ease, box-shadow .15s ease;
}
section[data-testid="stSidebar"] [data-testid="stDownloadButton"] button:hover {
  transform: translateY(-1px); box-shadow: 0 8px 22px rgba(40,36,160,.55);
}
@media (max-width: 1100px) {
  .facts { grid-template-columns: 1fr 1fr; } .phases { grid-template-columns: 1fr; }
  .stApp .shift-wrap { justify-content: flex-start; }
}
</style>
"""
st.markdown(tok(CSS.replace("__FONT_URL__", FONT)), unsafe_allow_html=True)


def html(s: str):
    st.markdown("\n".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def show_iframe(markup: str, height: int):
    """Sisipkan HTML+JS (kartu KPI). st.iframe di Streamlit baru, components.html di versi lama."""
    if hasattr(st, "iframe"):
        st.iframe(markup, height=height)
    else:
        components.html(markup, height=height)


def idn(x: float, dec: int = 0) -> str:
    """Format angka ala Indonesia: 1.234,56."""
    s = f"{x:,.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def greeting() -> str:
    h = datetime.now(ZoneInfo("Asia/Jakarta")).hour
    return "Selamat pagi" if h < 11 else "Selamat siang" if h < 15 else "Selamat sore" if h < 18 else "Selamat malam"


@st.cache_data(show_spinner=False)
def read_tables(raw: bytes | None, name: str) -> dict[str, pd.DataFrame]:
    import io
    src = io.BytesIO(raw) if raw is not None else SAMPLE
    if name.lower().endswith(".csv"):
        df = pd.read_csv(src, sep=None, engine="python")
        return {"CSV": df}
    return pd.read_excel(src, sheet_name=None)


def detect_columns(df: pd.DataFrame):
    date_col, val_col = None, None
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            date_col = date_col or c
            continue
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().mean() >= 0.8 and val_col is None:
            val_col = c
        elif date_col is None and s.dtype == object:
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.8:
                date_col = c
    return date_col, val_col


@st.cache_data(show_spinner=False)
def cached_opt(y: tuple, L: int, mult: bool):
    return optimize_params(np.array(y, float), L, mult)


def make_future_dates(dates: pd.Series | None, n: int, m: int):
    """Tanggal periode ke depan; None bila tidak ada kolom tanggal."""
    if dates is None or len(dates) < 3:
        return None
    d = pd.to_datetime(dates)
    med = d.diff().dropna().dt.days.median()
    last = d.iloc[-1]
    if 27 <= med <= 32:
        freq = "MS" if last.day == 1 else "ME"
        off = pd.offsets.MonthBegin(1) if freq == "MS" else pd.offsets.MonthEnd(1)
        return pd.date_range(last + off, periods=m, freq=freq), "monthly"
    if 88 <= med <= 93:
        return pd.date_range(last + pd.DateOffset(months=3), periods=m, freq=pd.DateOffset(months=3)), "quarterly"
    if 6 <= med <= 8:
        return pd.date_range(last + pd.Timedelta(days=7), periods=m, freq="7D"), "weekly"
    return pd.date_range(last + pd.Timedelta(days=int(med)), periods=m, freq=f"{int(med)}D"), "other"


def fmt_date(ts, kind: str) -> str:
    if kind in ("monthly",):
        return f"{BULAN[ts.month - 1]} {ts.year}"
    if kind == "quarterly":
        return f"K{(ts.month - 1) // 3 + 1} {ts.year}"
    return ts.strftime("%d %b %Y")


# ------------------------------------------------------------------ SIDEBAR
LOGO = ('<svg viewBox="0 0 24 24"><path d="M3 17l5-6 4 3 8-9"/><path d="M14 5h6v6"/></svg>')
with st.sidebar:
    html(f'<div class="brand"><div class="mark">{LOGO}</div>'
         f'<div><b>holt<i>+</i>track</b><span>Peramalan Holt-Winters</span></div></div>')

    with st.container(key="sb_data"):
        html('<p class="gt">Sumber data</p>')
        up = st.file_uploader("Unggah data (.xlsx / .csv)", type=["xlsx", "xls", "csv"], label_visibility="collapsed")
        if up is None:
            st.caption("Memakai data contoh: penumpang KA Jawa Non-Jabodetabek, 2021–2026.")
        tables = read_tables(up.getvalue() if up else None, up.name if up else "sample.xlsx")
        usable = {k: v for k, v in tables.items() if v.shape[1] >= 2 and len(v) >= 8}
        if not usable:
            st.error("Tidak ada tabel yang cukup (minimal 2 kolom dan 8 baris).")
            st.stop()
        sheet = st.selectbox("Sheet", list(usable)) if len(usable) > 1 else list(usable)[0]
        df_raw = usable[sheet]
        d_auto, v_auto = detect_columns(df_raw)
        NO_DATE = "(tanpa tanggal)"
        cols = list(df_raw.columns)
        date_col = st.selectbox("Kolom tanggal", [NO_DATE] + cols, index=(cols.index(d_auto) + 1) if d_auto in cols else 0)
        val_col = st.selectbox("Kolom nilai", cols, index=cols.index(v_auto) if v_auto in cols else min(1, len(cols) - 1))

    with st.container(key="sb_model"):
        html('<p class="gt">Pengaturan model</p>')
        jenis = st.segmented_control("Jenis model", ["Aditif", "Multiplikatif"], default="Aditif") or "Aditif"
        L = int(st.number_input("Panjang musim (L)", min_value=2, max_value=60, value=12, step=1,
                                help="Bulanan = 12, kuartalan = 4, mingguan = 52."))
        auto = st.toggle("Optimasi parameter otomatis", value=True, help="Mencari α, β, γ dengan MSE terkecil.")
        a_in, b_in, g_in = 0.20, 0.10, 0.30
        if auto:
            st.caption("α, β, γ dicari otomatis agar MSE terkecil. Matikan untuk mengatur manual.")
        else:
            a_in = st.slider("α  (level)", 0.0, 1.0, 0.20, 0.01)
            b_in = st.slider("β  (tren)", 0.0, 1.0, 0.10, 0.01)
            g_in = st.slider("γ  (musiman)", 0.0, 1.0, 0.30, 0.01)
        horizon = int(st.slider("Horizon ramalan (periode)", 1, 36, 12))

    with st.container(key="sb_view"):
        html('<p class="gt">Tampilan</p>')
        nama = st.text_input("Nama", value="Mahasiswa")
        unit_guess = ""
        if "(" in str(val_col) and ")" in str(val_col):
            unit_guess = str(val_col).split("(")[-1].split(")")[0]
        unit = st.text_input("Satuan data", value=unit_guess)

    dl_slot = st.empty()

# ------------------------------------------------------------------ DATA
df = df_raw[[val_col] + ([date_col] if date_col != NO_DATE else [])].copy()
df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
dates = None
if date_col != NO_DATE:
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)
n_missing = int(df[val_col].isna().sum())
df = df.dropna(subset=[val_col]).reset_index(drop=True) if n_missing > len(df) * 0.3 else df
if n_missing and n_missing <= len(df) * 0.3:
    df[val_col] = df[val_col].interpolate(limit_direction="both")
y = df[val_col].to_numpy(float)
if date_col != NO_DATE:
    dates = df[date_col]

mult = jenis == "Multiplikatif"
if len(y) < 2 * L:
    st.error(f"Data hanya {len(y)} baris; Holt-Winters butuh minimal 2 musim penuh (2L = {2 * L}). "
             "Kecilkan L atau unggah data yang lebih panjang.")
    st.stop()
if mult and (y <= 0).any():
    st.error("Model multiplikatif membutuhkan semua nilai > 0. Pilih model Aditif atau bersihkan data.")
    st.stop()

with st.spinner("Mengoptimasi parameter…"):
    alpha, beta, gamma = cached_opt(tuple(y), L, mult) if auto else (a_in, b_in, g_in)
res = holt_winters(y, L, alpha, beta, gamma, mult, horizon)

fut = make_future_dates(dates, len(y), horizon)
if fut is not None:
    fut_dates, kind = fut
    labels_fut = [fmt_date(t, kind) for t in fut_dates]
    x_all = list(dates)
else:
    fut_dates, kind = None, "idx"
    labels_fut = [f"Periode {len(y) + i + 1}" for i in range(horizon)]
    x_all = list(range(1, len(y) + 1))
    fut_dates = list(range(len(y) + 1, len(y) + horizon + 1))
lab_all = [fmt_date(t, kind) for t in x_all] if kind != "idx" else [f"Periode {i}" for i in x_all]
lab_fut = labels_fut

# tabel perhitungan
selisih = np.full(len(y), np.nan)
selisih[:L] = y[L:2 * L] - y[:L]
sel_col = f"Selisih Y(t+{L})−Y(t)"
tbl = pd.DataFrame({
    "Periode": lab_all, "t": np.arange(1, len(y) + 1), "Aktual": y,
    sel_col: selisih,
    "Level (A)": res.A, "Tren (T)": res.T, "Musiman (S)": res.S,
    "Ramalan": res.fitted, "Error": res.errors,
})
tbl["Error²"] = tbl["Error"] ** 2
tbl["|e|/Y (%)"] = tbl["Error"].abs() / tbl["Aktual"] * 100
fc_tbl = pd.DataFrame({"Periode": lab_fut, "t": np.arange(len(y) + 1, len(y) + horizon + 1), "Ramalan": res.forecast})

with dl_slot:
    csv_bytes = (
        pd.concat([tbl, fc_tbl], ignore_index=True)
        .to_csv(index=False, sep=";", decimal=",", float_format="%.2f")
        .encode("utf-8-sig")
    )
    st.download_button("⬇  Unduh hasil (CSV)", data=csv_bytes,
                       file_name="hasil_holt_winters.csv", mime="text/csv")

label = lewis_label(res.mape)
acc = max(0.0, 100 - res.mape)
improve = max(0.0, 1 - res.mse / res.naive_mse) if res.naive_mse > 0 else 0.0
unit_txt = f" {unit}" if unit else ""

# ------------------------------------------------------------------ MAIN
# Urutan baca: sapaan -> ringkasan angka (KPI) -> grafik -> parameter model -> evaluasi + ramalan
h1, h2 = st.columns([2.2, 1.6], vertical_alignment="center")
with h1:
    html(f'<p class="hello">{greeting()}, <b>{nama or "Mahasiswa"}</b></p>')
with h2:
    html(f'<div class="shift-wrap"><div class="shift"><i class="dot"></i><span>Model aktif:</span> <span class="model-name">Holt-Winters {jenis}</span> <span class="mono">· L={L} · n={len(y)}</span></div></div>')

hz_sum = float(np.sum(res.forecast))
prev_sum = float(np.sum(y[-horizon:])) if len(y) >= horizon else None
growth = (hz_sum / prev_sum - 1) * 100 if prev_sum else None
kpi = [
    dict(cls="grad", label="Akurasi model", val=acc, dec=1, suf="%", small="= 100 − MAPE",
         foot=f"MAPE {idn(res.mape, 2)}% · {label}", bar=acc),
    dict(cls="", label="MSE", val=res.mse, dec=0, suf="", small=f"RMSE {idn(res.rmse, 0)}",
         foot=f"{improve * 100:.0f}% lebih baik dari naif", bar=improve * 100),
    dict(cls="", label="Data dievaluasi", val=res.n_eval, dec=0, suf="", small=f"dari {len(y)} data",
         foot=f"t = {L + 1} … {len(y)} · {res.n_eval / len(y) * 100:.0f}% data", bar=res.n_eval / len(y) * 100),
    dict(cls="", label=f"Total ramalan {horizon} periode", val=hz_sum, dec=0, suf="", small=unit or "",
         foot=(f"{'▲' if growth >= 0 else '▼'} {abs(growth):.1f}% vs {horizon} periode terakhir" if growth is not None else "—"),
         bar=min(100, abs(growth)) if growth is not None else 0),
]
cards = ""
for k in kpi:
    cards += f"""
    <div class="card {k['cls']}">
      <div class="top">{k['label']}</div>
      <div class="mid"><span class="num"><span class="count" data-v="{k['val']:.4f}" data-d="{k['dec']}">0</span>{k['suf']}</span>
        <span class="small">{k['small']}</span></div>
      <div class="bar"><div class="f" data-w="{min(100, max(0, k['bar'])):.1f}"></div></div>
      <div class="foot">{k['foot']}</div>
    </div>"""
KPI_HTML = """
<link href="__FONT_URL__" rel="stylesheet">
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; overflow: hidden; font-family: @FONT@; background: transparent; -webkit-font-smoothing: antialiased; }
  .row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; padding: 10px 16px 18px 16px; }
  .card {
    background: #fff; border: 1px solid @LINE@; border-radius: @R16@; padding: 20px 22px; box-shadow: @SHADOW@;
    color: @NAVY@; min-width: 0; display: flex; flex-direction: column; gap: 14px;
    transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
  }
  .card:hover { transform: translateY(-2px); border-color: #CECEF0; box-shadow: 0 10px 26px rgba(32,32,100,.10); }
  .card.grad {
    background: linear-gradient(135deg, #2727A8 0%, #4338CA 58%, #544CE8 100%);
    border-color: rgba(255,255,255,.16); color: #fff;
    box-shadow: 0 8px 24px rgba(55,50,200,.26), inset 0 1px 0 rgba(255,255,255,.16);
  }
  .card.grad:hover { border-color: rgba(255,255,255,.26); box-shadow: 0 12px 30px rgba(55,50,200,.34); }
  .top { font-size: 13px; font-weight: 600; color: #4A4A7A; line-height: 1.25; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .grad .top { color: rgba(255,255,255,.88); }
  .mid { display: flex; align-items: baseline; gap: @S8@; white-space: nowrap; line-height: 1.15; }
  .num { font-size: @F28@; font-weight: 700; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; }
  .small { font-family: @MONO@; font-size: 11.5px; font-weight: 500; color: @MUTED@; overflow: hidden; text-overflow: ellipsis; }
  .grad .small { color: rgba(255,255,255,.78); }
  .bar { height: 6px; border-radius: 99px; background: @TRACK@; overflow: hidden; }
  .grad .bar { background: rgba(255,255,255,.24); }
  .f { height: 100%; width: 0; border-radius: 99px; background: linear-gradient(90deg, #8E8EF8, #4338CA); transition: width 1s cubic-bezier(.2,.8,.2,1); }
  .grad .f { background: #fff; }
  .foot { font-size: 12px; font-weight: 500; line-height: 1.25; color: @MUTED@; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .grad .foot { color: rgba(235,235,255,.92); }
  @media (max-width: 760px) { .row { grid-template-columns: 1fr 1fr; } }
</style>
<div class="row">__CARDS__</div>
<script>
  const nf = (v, d) => v.toLocaleString('id-ID', {minimumFractionDigits: d, maximumFractionDigits: d});
  document.querySelectorAll('.count').forEach(el => {
    const target = parseFloat(el.dataset.v), d = parseInt(el.dataset.d), t0 = performance.now(), dur = 1000;
    const tick = t => { const p = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - p, 3); el.textContent = nf(target * e, d); if (p < 1) requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  });
  setTimeout(() => document.querySelectorAll('.f').forEach(b => b.style.width = b.dataset.w + '%'), 80);
</script>
"""
show_iframe(tok(KPI_HTML.replace("__FONT_URL__", FONT).replace("__CARDS__", cards)), height=188)

# ---------------- grafik aktual vs prediksi (lebar penuh)
with st.container(key="chartcard"):
    c1, c2, c3 = st.columns([2.4, 1.1, 1.1], vertical_alignment="center")
    view = c2.selectbox("Rentang tampilan", ["Semua data", "36 periode terakhir", "24 periode terakhir", "12 periode terakhir"],
                        label_visibility="collapsed")
    show_fit = c3.toggle("Garis prediksi", value=True, help="Ramalan satu langkah untuk t ≥ L+1 (dasar perhitungan MSE/MAPE).")
    k_last = {"Semua data": len(y), "36 periode terakhir": 36, "24 periode terakhir": 24, "12 periode terakhir": 12}[view]
    s0 = max(0, len(y) - k_last)
    with c1:
        html(f'<p class="ct">Aktual vs prediksi · {jenis}</p>'
             f'<p class="cs">{len(y)} data aktual + {horizon} periode ramalan{(" · satuan: " + unit) if unit else ""}</p>')

    xs = x_all[s0:]
    xf = list(fut_dates)
    x_join = [x_all[-1]] + xf
    y_join = [y[-1]] + list(res.forecast)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=y[s0:], name="Aktual", mode="lines+markers",
                             line=dict(color=INDIGO, width=2.2, shape="spline", smoothing=0.3),
                             marker=dict(size=4.5, color=INDIGO, line=dict(color="#fff", width=1)),
                             fill="tozeroy", fillcolor="rgba(67,56,202,.055)",
                             hovertemplate="<b>%{y:,.0f}</b> " + (unit or "") + "<extra>Aktual</extra>"))
    if show_fit:
        fx = x_all[max(s0, L):]
        fig.add_trace(go.Scatter(x=fx, y=res.fitted[max(s0, L):], name="Prediksi", mode="lines",
                                 line=dict(color="#8B8BF5", width=1.9, dash="dot", shape="spline", smoothing=0.3),
                                 hovertemplate="<b>%{y:,.0f}</b><extra>Prediksi</extra>"))
    fig.add_trace(go.Scatter(x=x_join, y=y_join, name=f"Ramalan {horizon} periode", mode="lines+markers",
                             line=dict(color=VIOLET, width=2.5, dash="dash"),
                             marker=dict(size=6, color="#fff", line=dict(color=VIOLET, width=2)),
                             hovertemplate="<b>%{y:,.0f}</b><extra>Ramalan</extra>"))
    fig.add_vrect(x0=x_all[-1], x1=xf[-1], fillcolor="rgba(124,124,245,.06)", line_width=0, layer="below")
    fig.add_vline(x=x_all[-1], line_width=1, line_dash="dot", line_color="rgba(124,124,245,.38)")
    fig.update_layout(
        height=390, margin=dict(l=4, r=4, t=10, b=0), hovermode="x unified", separators=",.",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, system-ui, sans-serif", color=MUTED, size=12),
        legend=dict(orientation="h", y=1.08, x=0, font=dict(size=12, color=NAVY)),
        hoverlabel=dict(bgcolor=NAVY, bordercolor="#2E2E8C", font=dict(family="Plus Jakarta Sans, system-ui, sans-serif", color="#fff", size=12)),
        xaxis=dict(showgrid=False, showline=False, zeroline=False, tickfont=dict(size=11.5, color=MUTED)),
        yaxis=dict(gridcolor="#ECECF6", griddash="dot", zeroline=False, showline=False, rangemode="tozero",
                   tickformat=",.0f", tickfont=dict(family="JetBrains Mono, monospace", size=11, color=MUTED)),
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ---------------- ringkasan model
with st.container(key="modelcard"):
    m1, m2 = st.columns([1.6, 1.4])
    with m1:
        html(f'<p class="ct">Ringkasan model</p><p class="cs">Holt-Winters {jenis} · L = {L} · '
             f'parameter {"hasil optimasi MSE" if auto else "diatur manual"}</p>')
    with m2:
        html(f'<div class="legend"><span><i style="background:{LILAC}"></i>Level</span>'
             f'<span><i style="background:{VIOLET}"></i>Tren</span><span><i style="background:#2C2BB8"></i>Musiman</span></div>')
    html(f"""
    <div class="phases">
      <div><span class="pill"><i style="background:{LILAC}"></i>α = {alpha:.2f} · level</span><div class="track"><div class="fill" style="width:{max(alpha, .02) * 100:.0f}%;background:{LILAC}"></div></div></div>
      <div><span class="pill"><i style="background:{VIOLET}"></i>β = {beta:.2f} · tren</span><div class="track"><div class="fill" style="width:{max(beta, .02) * 100:.0f}%;background:{VIOLET}"></div></div></div>
      <div><span class="pill"><i style="background:#2C2BB8"></i>γ = {gamma:.2f} · musiman</span><div class="track"><div class="fill" style="width:{max(gamma, .02) * 100:.0f}%;background:#2C2BB8"></div></div></div>
    </div>
    <div class="facts">
      <div class="fact"><span>Level awal A<sub>L</sub></span><b>{idn(res.A0, 1)}</b></div>
      <div class="fact"><span>Tren awal T<sub>L</sub></span><b>{idn(res.T0, 2)}</b></div>
      <div class="fact"><span>Level akhir A<sub>n</sub></span><b>{idn(res.A[-1], 1)}</b></div>
      <div class="fact"><span>Tren akhir T<sub>n</sub></span><b>{idn(res.T[-1], 2)} / periode</b></div>
    </div>
    """)
    # ---------------- evaluasi (kiri) + ramalan ke depan (kanan)
ev_col, fc_col = st.columns([1.55, 1], gap="large")

with ev_col:
    with st.container(key="evalcard"):
        html('<p class="ct">Hasil evaluasi</p><p class="cs">Ramalan satu langkah pada t = L+1 … n, dibandingkan dengan naif musiman (Y<sub>t−L</sub>).</p>')
        tab1, tab2, tab3 = st.tabs(["Metrik", "Tabel perhitungan", "Rumus"])
        TAGS = {"Sangat baik": "t-ok", "Baik": "t-ok", "Cukup": "t-mid", "Buruk": "t-bad"}
        nl = lewis_label(res.naive_mape)
        with tab1:
            html(f"""
            <table class="m"><tr><th>Ukuran</th><th class="r">Holt-Winters {jenis}</th><th class="r">Naif musiman</th></tr>
            <tr class="hl"><td>MSE<em>rata-rata e²</em></td><td class="n">{idn(res.mse, 2)}</td><td class="n">{idn(res.naive_mse, 2)}</td></tr>
            <tr><td>RMSE<em>akar MSE, satuan data</em></td><td class="n">{idn(res.rmse, 2)}</td><td class="n">{idn(res.naive_mse ** .5, 2)}</td></tr>
            <tr><td>MAE<em>rata-rata |e|</em></td><td class="n">{idn(res.mae, 2)}</td><td class="n">–</td></tr>
            <tr class="hl"><td>MAPE<em>rata-rata |e| / Y</em></td><td class="n">{idn(res.mape, 2)}%</td><td class="n">{idn(res.naive_mape, 2)}%</td></tr>
            <tr><td>Kriteria Lewis (1982)<em>&lt;10 sangat baik · 10–20 baik · 20–50 cukup · &gt;50 buruk</em></td>
                <td class="n"><span class="tag {TAGS[label]}">{label}</span></td><td class="n"><span class="tag {TAGS[nl]}">{nl}</span></td></tr>
            <tr><td>Jumlah data evaluasi (n)<em>t = {L + 1} … {len(y)}</em></td><td class="n">{res.n_eval}</td><td class="n">{res.n_eval}</td></tr></table>
            """)
            if res.mape >= res.naive_mape:
                st.warning("MAPE model tidak lebih baik dari baseline naif musiman. Coba ganti jenis model, atur ulang L, atau periksa data (outlier/COVID).")
        with tab2:
            st.dataframe(
                tbl, hide_index=True, width="stretch", height=330,
                column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                               ["Aktual", sel_col, "Level (A)", "Tren (T)", "Ramalan", "Error", "Error²", "|e|/Y (%)"]}
                | {"Musiman (S)": st.column_config.NumberColumn(format="%.4f" if mult else "%.2f"),
                   "t": st.column_config.NumberColumn(format="%d")},
            )
        with tab3:
            if mult:
                st.latex(r"A_t=\alpha\frac{Y_t}{S_{t-L}}+(1-\alpha)(A_{t-1}+T_{t-1})")
                st.latex(r"S_t=\gamma\frac{Y_t}{A_t}+(1-\gamma)S_{t-L}")
                st.latex(r"F_{t+m}=(A_t+m\,T_t)\,S_{t-L+m}")
            else:
                st.latex(r"A_t=\alpha\,(Y_t-S_{t-L})+(1-\alpha)(A_{t-1}+T_{t-1})")
                st.latex(r"S_t=\gamma\,(Y_t-A_t)+(1-\gamma)S_{t-L}")
                st.latex(r"F_{t+m}=A_t+m\,T_t+S_{t-L+m}")
            st.latex(r"T_t=\beta\,(A_t-A_{t-1})+(1-\beta)T_{t-1}")
            st.latex(r"A_L=\tfrac{1}{L}\sum_{i=1}^{L}Y_i,\quad T_L=\frac{1}{L^2}\sum_{i=1}^{L}(Y_{L+i}-Y_i),\quad S_i=" +
                     (r"\frac{Y_i}{A_L}" if mult else r"Y_i-A_L"))
            st.latex(r"e_t=Y_t-F_t,\quad MSE=\frac1n\sum e_t^2,\quad MAPE=\frac{100\%}{n}\sum\frac{|e_t|}{Y_t}")

CAL = '<svg viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="16" rx="3"/><path d="M8 3v4M16 3v4M3 10h18"/></svg>'
with fc_col:
    with st.container(key="rightpanel"):
        html(f'<p class="ct">Ramalan ke depan</p>'
             f'<p class="cs">{horizon} periode · mulai {lab_fut[0]}</p>')
        rows = ""
        for i, v in enumerate(res.forecast):
            ref = res.forecast[i - L] if i >= L else y[-L + (i % L)]       # periode yang sama satu musim lalu
            d = (v / ref - 1) * 100 if ref else 0
            cls, arr = ("up", "▲") if d >= 0 else ("dn", "▼")
            rows += (f'<div class="fi {"sel" if i == 0 else ""}"><span class="l">{CAL}{lab_fut[i]}</span>'
                     f'<span class="v">{idn(v, 0)}</span><span class="d {cls}">{arr} {abs(d):.1f}%</span></div>')
        html(f'<div class="fh"><span>Periode</span><span>Ramalan</span><span>vs musim lalu</span></div>'
             f'<div class="fl">{rows}</div>')
