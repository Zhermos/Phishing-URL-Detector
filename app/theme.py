"""Centralized Thai typography (@font-face), CSS styling, and Altair Thai font theme."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import altair as alt
import streamlit as st

_FONTS_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
_FONT_FAMILY_STACK = "'Sarabun', 'Noto Sans Thai', -apple-system, BlinkMacSystemFont, sans-serif"
_ALTAIR_THEME_NAME = "bu_cybersec_thai"


@st.cache_data(show_spinner=False)
def _load_font_face_css() -> str:
    """Encode bundled SIL OFL Sarabun .ttf files as data URIs for CDN-free Thai rendering."""
    rules: list[str] = []
    font_specs = (
        ("Sarabun-Regular.ttf", 400),
        ("Sarabun-Bold.ttf", 700),
    )
    for filename, weight in font_specs:
        font_path = _FONTS_DIR / filename
        if not font_path.is_file():
            continue
        encoded = base64.b64encode(font_path.read_bytes()).decode("ascii")
        rules.append(
            f"""
            @font-face {{
                font-family: 'Sarabun';
                src: url(data:font/ttf;base64,{encoded}) format('truetype');
                font-weight: {weight};
                font-style: normal;
                font-display: swap;
            }}
            """
        )
    return "\n".join(rules)


def register_altair_thai_theme() -> None:
    """Register and enable an Altair theme using the bundled Thai font family."""

    def _theme_config() -> dict[str, Any]:
        return {
            "padding": {"top": 18, "bottom": 10, "left": 10, "right": 12},
            "config": {
                "background": "transparent",
                "font": _FONT_FAMILY_STACK,
                "title": {
                    "font": _FONT_FAMILY_STACK,
                    "fontSize": 15,
                    "fontWeight": 700,
                    "color": "#0F172A",
                    "anchor": "start",
                    "offset": 12,
                },
                "axis": {
                    "labelFont": _FONT_FAMILY_STACK,
                    "titleFont": _FONT_FAMILY_STACK,
                    "labelFontSize": 12,
                    "titleFontSize": 13,
                    "labelColor": "#334155",
                    "titleColor": "#0F172A",
                    "gridColor": "#E2E8F0",
                },
                "legend": {
                    "labelFont": _FONT_FAMILY_STACK,
                    "titleFont": _FONT_FAMILY_STACK,
                    "labelFontSize": 12,
                    "titleFontSize": 12,
                    "labelColor": "#334155",
                    "titleColor": "#0F172A",
                },
                "header": {
                    "labelFont": _FONT_FAMILY_STACK,
                    "titleFont": _FONT_FAMILY_STACK,
                },
                "text": {
                    "font": _FONT_FAMILY_STACK,
                },
                "view": {
                    "stroke": "transparent",
                },
                "range": {
                    "category": [
                        "#0F766E",
                        "#DC2626",
                        "#D97706",
                        "#2563EB",
                        "#64748B",
                    ]
                },
            }
        }

    # Support Altair 5.5+/6.x decorator API and older Altair 5.x registry API cleanly.
    if hasattr(alt, "theme") and hasattr(alt.theme, "register"):
        alt.theme.register(_ALTAIR_THEME_NAME, enable=True)(_theme_config)
    else:
        alt.themes.register(_ALTAIR_THEME_NAME, _theme_config)
        alt.themes.enable(_ALTAIR_THEME_NAME)


def apply_theme() -> None:
    """Inject static Thai font + CSS styling and activate the Altair Thai theme.

    NOTE: unsafe_allow_html=True is used strictly here for static font/CSS rules
    and never receives dynamic or user-supplied data.
    """
    register_altair_thai_theme()
    font_css = _load_font_face_css()
    static_css = f"""
    <style>
    {font_css}

    html, body, [class*="css"], .stApp, .stMarkdown, .stText,
    button, input, textarea, select, label, p, h1, h2, h3, h4, h5, h6,
    div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] {{
        font-family: {_FONT_FAMILY_STACK} !important;
    }}

    code, pre, div[data-testid="stCode"] code {{
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    }}

    .block-container {{
        padding-top: 1.75rem;
        padding-bottom: 3rem;
        max-width: 1120px;
    }}

    div[data-testid="stMetric"] {{
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}

    div[data-testid="stMetricValue"] {{
        font-size: 1.45rem !important;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.5rem;
    }}

    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1rem;
        font-weight: 600;
    }}
    </style>
    """
    st.markdown(static_css, unsafe_allow_html=True)
