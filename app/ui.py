"""Styling and small HTML components for the Streamlit front end."""
from __future__ import annotations

import streamlit as st

RED, BLUE, GREEN, AMBER, GREY = "#D7263D", "#2A6FDB", "#1E9E6A", "#F2A541", "#6B7280"

CSS = """
<style>
.block-container {padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {background: linear-gradient(120deg, #2B0A12 0%, #7A1426 55%, #D7263D 100%); color: #fff;
       border-radius: 18px; padding: 1.3rem 1.6rem; margin-bottom: 1.2rem;}
.hero h1 {color: #fff; font-size: 1.75rem; margin: 0 0 .25rem 0; padding: 0;}
.hero p {color: #F8D7DC; margin: 0; font-size: .95rem;}
.card {background: #fff; border: 1px solid #E5E7EB; border-radius: 14px; padding: 1rem 1.1rem;
       box-shadow: 0 1px 2px rgba(16,24,40,.04); height: 100%;}
.card .label {font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: #6B7280; margin-bottom: .2rem;}
.card .value {font-size: 1.9rem; font-weight: 700; line-height: 1.15; color: #111827;}
.card .sub {font-size: .85rem; color: #6B7280; margin-top: .25rem;}
.pill {display: inline-block; padding: .22rem .7rem; border-radius: 999px; font-size: .82rem; font-weight: 600;}
.pill.red {background: #FDE8EB; color: #A3142A;} .pill.green {background: #E3F6EE; color: #11744C;}
.pill.amber {background: #FEF3E2; color: #9A5B00;} .pill.grey {background: #F3F4F6; color: #374151;}
.riskbar-wrap {margin: .4rem 0 1.4rem 0;}
.riskbar {position: relative; height: 18px; border-radius: 999px;
          background: linear-gradient(90deg, #1E9E6A 0%, #9BCB5E 20%, #F2C14E 40%, #F28C3A 65%, #D7263D 100%);}
.riskbar .band {position: absolute; top: -5px; height: 28px; border-radius: 8px;
                background: rgba(17,24,39,.18); border: 2px solid rgba(17,24,39,.55);}
.riskbar .marker {position: absolute; top: -9px; width: 4px; height: 36px; background: #111827; border-radius: 2px;
                  transform: translateX(-2px);}
.riskbar .thr {position: absolute; top: 22px; transform: translateX(-50%); font-size: .72rem; color: #374151;
               white-space: nowrap;}
.riskbar .thr:before {content: ""; position: absolute; left: 50%; top: -26px; width: 0; height: 26px;
                      border-left: 2px dashed #374151;}
.scale {display: flex; justify-content: space-between; font-size: .72rem; color: #9CA3AF; margin-top: 1.6rem;}
.driver {display: flex; align-items: center; gap: .6rem; padding: .55rem .75rem; border-radius: 10px;
         margin-bottom: .45rem; font-size: .95rem;}
.driver.up {background: #FDF0F2;} .driver.down {background: #EEF4FD;}
.driver .icon {font-size: 1.15rem; width: 1.4rem; text-align: center;}
.big-number {font-size: 3.2rem; font-weight: 800; color: #D7263D; line-height: 1;}
.disclaimer {font-size: .78rem; color: #6B7280; border-top: 1px solid #E5E7EB; padding-top: .6rem; margin-top: 1.5rem;}
section[data-testid="stSidebar"] {background: #F7F8FB;}
div[data-testid="stMetricValue"] {font-size: 1.45rem;}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    st.markdown(f"<div class='hero'><h1>{title}</h1><p>{subtitle}</p></div>", unsafe_allow_html=True)


def card(label: str, value: str, sub: str = "", accent: str | None = None):
    style = f" style='color:{accent}'" if accent else ""
    st.markdown(f"<div class='card'><div class='label'>{label}</div><div class='value'{style}>{value}</div>"
                f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def pill(text: str, tone: str = "grey") -> str:
    return f"<span class='pill {tone}'>{text}</span>"


def risk_bar(risk: float, lo: float, hi: float, threshold: float):
    """Gradient risk bar with the 90% range band, the point estimate and the decision threshold."""
    vmax = min(1.0, max(0.5, hi * 1.25, threshold * 1.5))
    pct = lambda v: max(0.0, min(100.0, 100 * v / vmax))  # noqa: E731
    ticks = "".join(f"<span>{t:.0%}</span>" for t in [vmax * i / 5 for i in range(6)])
    st.markdown(
        f"<div class='riskbar-wrap'><div class='riskbar'>"
        f"<div class='band' style='left:{pct(lo)}%;width:{max(pct(hi) - pct(lo), 0.6)}%'></div>"
        f"<div class='marker' style='left:{pct(risk)}%'></div>"
        f"<div class='thr' style='left:{pct(threshold)}%'>threshold {threshold:.1%}</div>"
        f"</div><div class='scale'>{ticks}</div></div>", unsafe_allow_html=True)


def driver_line(text: str, up: bool):
    icon = "▲" if up else "▼"
    st.markdown(f"<div class='driver {'up' if up else 'down'}'><span class='icon' "
                f"style='color:{RED if up else BLUE}'>{icon}</span>{text}</div>", unsafe_allow_html=True)


def disclaimer(text: str):
    st.markdown(f"<div class='disclaimer'>⚠️ {text}</div>", unsafe_allow_html=True)
