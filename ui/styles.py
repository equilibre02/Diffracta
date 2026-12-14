"""Стилизация веб-интерфейса RietveldPilot в эталонной эстетике shadcn/ui Dashboard (Neutral Dark / Light).

Строгий нейтральный монохром с минималистичными семантическими статус-точками.
Полностью автономна: не использует внешние CDN и веб-шрифты.
"""

from __future__ import annotations

import html
import streamlit as st

THEME_LABELS: dict[str, str] = {
    "dark": "Тёмная (Neutral)",
    "light": "Светлая (Neutral)",
}

STATUS_DOT_COLORS: dict[str, str] = {
    "OK": "#10B981",
    "INFO": "#60A5FA",
    "WARNING": "#F59E0B",
    "ERROR": "#F43F5E",
    "NEUTRAL": "#71717A",
}

STATUS_LABELS: dict[str, str] = {
    "OK": "Чисто",
    "INFO": "Справка",
    "WARNING": "Внимание",
    "ERROR": "Ошибка",
}

THEME_TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#09090B",
        "sidebar": "#0C0C0F",
        "sidebar_border": "#1F1F23",
        "card_bg": "linear-gradient(180deg, #16161A 0%, #0E0E11 100%)",
        "card_flat": "#111114",
        "surface": "#18181B",
        "surface_hover": "#27272A",
        "pill_bg": "#141417",
        "border": "#27272A",
        "border_subtle": "#1F1F23",
        "border_hover": "#3F3F46",
        "focus_border": "#52525B",
        "focus_ring": "rgba(255, 255, 255, 0.12)",
        "text": "#FAFAFA",
        "body_text": "#E4E4E7",
        "muted": "#A1A1AA",
        "subtle": "#71717A",
        "primary_bg": "#FAFAFA",
        "primary_hover": "#E4E4E7",
        "primary_fg": "#09090B",
        "header_bg": "rgba(9, 9, 11, 0.85)",
        "delta_good": "#10B981",
        "delta_bad": "#F43F5E",
    },
    "light": {
        "bg": "#FAFAFA",
        "sidebar": "#FFFFFF",
        "sidebar_border": "#E4E4E7",
        "card_bg": "linear-gradient(180deg, #FFFFFF 0%, #FAFAFA 100%)",
        "card_flat": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface_hover": "#F4F4F5",
        "pill_bg": "#F4F4F5",
        "border": "#E4E4E7",
        "border_subtle": "#F4F4F5",
        "border_hover": "#D4D4D8",
        "focus_border": "#A1A1AA",
        "focus_ring": "rgba(9, 9, 11, 0.08)",
        "text": "#09090B",
        "body_text": "#18181B",
        "muted": "#52525B",
        "subtle": "#71717A",
        "primary_bg": "#18181B",
        "primary_hover": "#27272A",
        "primary_fg": "#FAFAFA",
        "header_bg": "rgba(250, 250, 250, 0.88)",
        "delta_good": "#059669",
        "delta_bad": "#E11D48",
    },
}


def get_status_meta(severity: str) -> dict[str, str]:
    """Возвращает цвет статус-точки и подпись для заданного уровня диагностики."""
    key = severity.upper()
    return {
        "dot": STATUS_DOT_COLORS.get(key, STATUS_DOT_COLORS["NEUTRAL"]),
        "label": STATUS_LABELS.get(key, "Статус"),
    }


def brand_logo_svg(size: int = 18) -> str:
    """Возвращает минималистичную монохромную SVG-иконку бренда (дифракционный пик и гексагон)."""
    return (
        f'<svg width="{int(size)}" height="{int(size)}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'<polygon points="12 2 20 7 20 17 12 22 4 17 4 7"/>'
        f'<polyline points="6.5 14 9.5 14 12 7.5 14.5 14 17.5 14"/>'
        f"</svg>"
    )


def severity_badge_html(severity: str, text: str, theme: str = "dark") -> str:
    """Возвращает минималистичную пилюлю-статус с цветной точкой (6px) и рамкой 1px."""
    meta = get_status_meta(severity)
    safe_text = html.escape(text)
    return (
        f'<span class="rp-status-pill">'
        f'<span class="rp-dot" style="background:{meta["dot"]};"></span>'
        f"<span>{safe_text}</span>"
        f"</span>"
    )


def build_theme_css(theme: str = "dark") -> str:
    """Генерирует автономный CSS для темы Neutral Dark (по умолчанию) или Neutral Light."""
    t_key = "light" if theme == "light" else "dark"
    t = THEME_TOKENS[t_key]

    return f"""
<style>
:root {{
    --rp-bg: {t["bg"]};
    --rp-sidebar: {t["sidebar"]};
    --rp-sidebar-border: {t["sidebar_border"]};
    --rp-card-bg: {t["card_bg"]};
    --rp-card-flat: {t["card_flat"]};
    --rp-surface: {t["surface"]};
    --rp-surface-hover: {t["surface_hover"]};
    --rp-pill-bg: {t["pill_bg"]};
    --rp-border: {t["border"]};
    --rp-border-subtle: {t["border_subtle"]};
    --rp-border-hover: {t["border_hover"]};
    --rp-focus-border: {t["focus_border"]};
    --rp-focus-ring: {t["focus_ring"]};
    --rp-text: {t["text"]};
    --rp-body-text: {t["body_text"]};
    --rp-muted: {t["muted"]};
    --rp-subtle: {t["subtle"]};
    --rp-primary-bg: {t["primary_bg"]};
    --rp-primary-hover: {t["primary_hover"]};
    --rp-primary-fg: {t["primary_fg"]};
    --rp-delta-good: {t["delta_good"]};
    --rp-delta-bad: {t["delta_bad"]};
    --rp-font-sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --rp-font-mono: "JetBrains Mono", Consolas, "Courier New", monospace;
}}

/* Общий фон холста и базовая типографика */
html, body, [data-testid="stAppViewContainer"], .stApp {{
    background-color: var(--rp-bg) !important;
    color: var(--rp-text) !important;
    font-family: var(--rp-font-sans);
}}

[data-testid="stHeader"] {{
    background-color: {t["header_bg"]} !important;
    backdrop-filter: blur(8px);
}}

/* Скрываем лишний шум Streamlit */
#MainMenu, footer, [data-testid="stDeployButton"] {{
    visibility: hidden;
    display: none;
}}

/* Достаточный верхний отступ, чтобы панель Streamlit не перекрывала заголовок */
.block-container {{
    padding-top: 3.4rem !important;
    padding-bottom: 2.2rem !important;
    padding-left: 2.0rem !important;
    padding-right: 2.0rem !important;
    max-width: 1560px;
}}

/* Сайдбар Neutral */
section[data-testid="stSidebar"] {{
    background-color: var(--rp-sidebar) !important;
    border-right: 1px solid var(--rp-sidebar-border) !important;
}}

section[data-testid="stSidebar"] .block-container {{
    padding-top: 1.25rem !important;
}}

.rp-sidebar-brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--rp-text);
    padding: 0.15rem 0 0.6rem 0;
    border-bottom: 1px solid var(--rp-border-subtle);
    margin-bottom: 0.65rem;
}}

.rp-sidebar-brand-title {{
    font-size: 1rem;
    font-weight: 650;
    letter-spacing: -0.02em;
    color: var(--rp-text);
    line-height: 1.2;
}}

.rp-sidebar-brand-sub {{
    font-size: 0.74rem;
    color: var(--rp-subtle);
    line-height: 1.25;
}}

.rp-sidebar-section {{
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--rp-subtle);
    margin: 0.9rem 0 0.35rem 0;
}}

/* Типографика виджетов (без wildcard *, чтобы не ломать контраст белой primary-кнопки) */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p,
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] p,
[data-testid="stRadio"] label,
[data-testid="stRadio"] p {{
    color: var(--rp-text) !important;
}}

.stCaption, [data-testid="stCaptionContainer"] p {{
    color: var(--rp-muted) !important;
}}

/* Подавляем дефолтные синие обводки и активные цвета Streamlit/BaseWeb */
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="select"] > div {{
    background-color: var(--rp-surface) !important;
    border-color: var(--rp-border) !important;
    color: var(--rp-text) !important;
    border-radius: 8px !important;
}}

[data-baseweb="input"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] div {{
    color: var(--rp-text) !important;
}}

[data-baseweb="input"]:focus-within,
[data-baseweb="base-input"]:focus-within,
[data-baseweb="select"] > div:focus-within,
textarea:focus,
input:focus {{
    border-color: var(--rp-focus-border) !important;
    box-shadow: 0 0 0 2px var(--rp-focus-ring) !important;
    outline: none !important;
}}

[data-baseweb="checkbox"],
[data-baseweb="radio"],
[data-testid="stSlider"] {{
    accent-color: var(--rp-primary-bg) !important;
}}

[data-baseweb="checkbox"] input:checked + div,
[data-baseweb="checkbox"] [aria-checked="true"] {{
    background-color: var(--rp-primary-bg) !important;
    border-color: var(--rp-primary-bg) !important;
}}

[data-baseweb="checkbox"] [aria-checked="true"] svg {{
    fill: var(--rp-primary-fg) !important;
    color: var(--rp-primary-fg) !important;
}}

[data-baseweb="radio"] div[aria-checked="true"] {{
    border-color: var(--rp-primary-bg) !important;
}}

[data-baseweb="radio"] div[aria-checked="true"] > div {{
    background-color: var(--rp-primary-bg) !important;
}}

[data-testid="stSlider"] div[role="slider"] {{
    background-color: var(--rp-primary-bg) !important;
    border-color: var(--rp-primary-bg) !important;
    box-shadow: none !important;
}}

[data-testid="stSlider"] div[role="slider"]:focus {{
    box-shadow: 0 0 0 3px var(--rp-focus-ring) !important;
}}

[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-testid="stPopoverBody"],
ul[role="listbox"] {{
    background-color: var(--rp-card-flat) !important;
    border-color: var(--rp-border) !important;
    color: var(--rp-text) !important;
}}

li[role="option"] {{
    background-color: var(--rp-card-flat) !important;
    color: var(--rp-body-text) !important;
}}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {{
    background-color: var(--rp-surface-hover) !important;
    color: var(--rp-text) !important;
}}

[data-testid="stExpander"] {{
    background-color: transparent !important;
    border: 1px solid var(--rp-border-subtle) !important;
    border-radius: 10px !important;
}}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {{
    color: var(--rp-body-text) !important;
}}

[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--rp-pill-bg) !important;
    border: 1px dashed var(--rp-border) !important;
    color: var(--rp-body-text) !important;
    border-radius: 10px !important;
}}

[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {{
    background-color: var(--rp-pill-bg) !important;
    color: var(--rp-text) !important;
    border-color: var(--rp-border) !important;
}}

/* Заголовок рабочего пространства */
.rp-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding: 0.78rem 1.1rem;
    background: var(--rp-card-flat);
    border: 1px solid var(--rp-border);
    border-radius: 12px;
}}

.rp-brand-title {{
    font-size: 1.08rem;
    font-weight: 650;
    letter-spacing: -0.02em;
    color: var(--rp-text);
    margin: 0;
}}

.rp-brand-sub {{
    font-size: 0.78rem;
    color: var(--rp-subtle);
    margin: 0.12rem 0 0 0;
}}

.rp-mono {{
    font-family: var(--rp-font-mono);
    font-variant-numeric: tabular-nums;
}}

/* KPI-карточки в стиле shadcn Dashboard */
.rp-kpi-card {{
    background: var(--rp-card-bg);
    border: 1px solid var(--rp-border);
    border-radius: 12px;
    padding: 1rem 1.15rem;
    min-height: 124px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}

.rp-kpi-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
}}

.rp-kpi-label {{
    font-size: 13px;
    font-weight: 500;
    color: var(--rp-muted);
    line-height: 1.3;
}}

.rp-kpi-value {{
    font-family: var(--rp-font-sans);
    font-variant-numeric: tabular-nums;
    font-size: 28px;
    font-weight: 600;
    letter-spacing: -0.025em;
    color: var(--rp-text);
    line-height: 1.18;
    margin: 0.48rem 0 0.42rem 0;
}}

.rp-kpi-sub-main {{
    font-size: 12.5px;
    font-weight: 500;
    color: var(--rp-muted);
    font-variant-numeric: tabular-nums;
    line-height: 1.35;
}}

.rp-kpi-sub-muted {{
    font-size: 12px;
    color: var(--rp-subtle);
    font-variant-numeric: tabular-nums;
    line-height: 1.35;
    margin-top: 2px;
}}

.rp-delta-good {{
    color: var(--rp-delta-good);
    font-weight: 600;
}}

.rp-delta-bad {{
    color: var(--rp-delta-bad);
    font-weight: 600;
}}

/* Минималистичная статус-пилюля с цветной точкой 6px */
.rp-status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 0.16rem 0.56rem;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 500;
    background: var(--rp-pill-bg);
    border: 1px solid var(--rp-border);
    color: var(--rp-body-text);
    line-height: 1.35;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}}

.rp-dot {{
    width: 6px;
    height: 6px;
    border-radius: 999px;
    display: inline-block;
    flex-shrink: 0;
}}

.rp-pill-neutral {{
    display: inline-flex;
    align-items: center;
    padding: 0.16rem 0.6rem;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 500;
    background: var(--rp-pill-bg);
    color: var(--rp-muted);
    border: 1px solid var(--rp-border);
    font-family: var(--rp-font-mono);
    font-variant-numeric: tabular-nums;
}}

/* Карточка главного графика (Total Visitors style) */
.st-key-rp_plot_card {{
    background: var(--rp-card-flat);
    border: 1px solid var(--rp-border);
    border-radius: 12px;
    padding: 16px 18px 10px 18px;
}}

.rp-card-title {{
    font-size: 15px;
    font-weight: 600;
    color: var(--rp-text);
    letter-spacing: -0.01em;
    line-height: 1.3;
}}

.rp-card-subtitle {{
    font-size: 12.5px;
    color: var(--rp-subtle);
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
}}

/* Сегментный переключатель шкалы (st.segmented_control) */
[data-testid="stButtonGroup"] {{
    background: var(--rp-surface) !important;
    border: 1px solid var(--rp-border) !important;
    border-radius: 8px !important;
    padding: 2px !important;
    gap: 2px !important;
}}

[data-testid="stButtonGroup"] button[kind="segmented_control"] {{
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 6px !important;
    color: var(--rp-muted) !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
}}

[data-testid="stButtonGroup"] button[kind="segmented_control"] p,
[data-testid="stButtonGroup"] button[kind="segmented_control"] span {{
    color: var(--rp-muted) !important;
}}

[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {{
    background: var(--rp-surface-hover) !important;
    border: 1px solid var(--rp-border-hover) !important;
    border-radius: 6px !important;
    color: var(--rp-text) !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
}}

[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] p,
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] span {{
    color: var(--rp-text) !important;
}}

/* Карточка диагностики Критика — строгий нейтральный фон + статус-пилюля */
.rp-diag-card {{
    background: var(--rp-card-flat);
    border: 1px solid var(--rp-border);
    border-radius: 10px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.6rem;
}}

.rp-diag-header {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 0.42rem;
}}

.rp-diag-title-text {{
    font-weight: 600;
    font-size: 0.92rem;
    color: var(--rp-text);
}}

.rp-diag-body {{
    font-size: 13px;
    color: var(--rp-muted);
    line-height: 1.5;
}}

.rp-diag-rec {{
    font-size: 12.5px;
    color: var(--rp-body-text);
    line-height: 1.48;
    padding-top: 0.45rem;
    margin-top: 0.45rem;
    border-top: 1px solid var(--rp-border-subtle);
}}

/* Универсальная карточка */
.rp-card {{
    background: var(--rp-card-flat);
    border: 1px solid var(--rp-border);
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    margin-bottom: 0.75rem;
}}

/* Кнопки: Primary — классическая белая (dark) / графитовая (light) shadcn */
div.stButton > button[kind="primary"],
div.stButton > button[data-testid="stBaseButton-primary"] {{
    background-color: var(--rp-primary-bg) !important;
    border: 1px solid var(--rp-primary-bg) !important;
    color: var(--rp-primary-fg) !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}}

div.stButton > button[kind="primary"] p,
div.stButton > button[kind="primary"] span,
div.stButton > button[data-testid="stBaseButton-primary"] p,
div.stButton > button[data-testid="stBaseButton-primary"] span {{
    color: var(--rp-primary-fg) !important;
}}

div.stButton > button[kind="primary"]:hover,
div.stButton > button[data-testid="stBaseButton-primary"]:hover {{
    background-color: var(--rp-primary-hover) !important;
    border-color: var(--rp-primary-hover) !important;
}}

div.stButton > button[kind="primary"]:disabled,
div.stButton > button[data-testid="stBaseButton-primary"]:disabled {{
    background-color: var(--rp-border) !important;
    border-color: var(--rp-border) !important;
    color: var(--rp-subtle) !important;
    opacity: 0.65;
}}

div.stButton > button[kind="primary"]:disabled p,
div.stButton > button[kind="primary"]:disabled span,
div.stButton > button[data-testid="stBaseButton-primary"]:disabled p,
div.stButton > button[data-testid="stBaseButton-primary"]:disabled span {{
    color: var(--rp-subtle) !important;
}}

div.stButton > button[kind="secondary"],
div.stButton > button[data-testid="stBaseButton-secondary"],
div.stDownloadButton > button {{
    background-color: var(--rp-surface) !important;
    border: 1px solid var(--rp-border) !important;
    color: var(--rp-text) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
}}

div.stButton > button[kind="secondary"] p,
div.stButton > button[kind="secondary"] span,
div.stDownloadButton > button p,
div.stDownloadButton > button span {{
    color: var(--rp-text) !important;
}}

div.stButton > button[kind="secondary"]:hover,
div.stButton > button[data-testid="stBaseButton-secondary"]:hover,
div.stDownloadButton > button:hover {{
    background-color: var(--rp-surface-hover) !important;
    border-color: var(--rp-border-hover) !important;
    color: var(--rp-text) !important;
}}

/* Компактный переключатель темы в шапке и кнопки справки ? */
.st-key-rp_theme_popover div[data-testid="stPopover"] > button {{
    border-radius: 8px !important;
    padding: 0.28rem 0.7rem !important;
    min-height: 2.2rem !important;
    font-size: 0.95rem !important;
    border: 1px solid var(--rp-border) !important;
    background: var(--rp-surface) !important;
    color: var(--rp-text) !important;
}}

.st-key-rp_theme_popover div[data-testid="stPopover"] > button:hover {{
    background: var(--rp-surface-hover) !important;
    border-color: var(--rp-border-hover) !important;
}}

div[data-testid="stPopover"] > button {{
    border-radius: 999px;
    padding: 0.12rem 0.52rem;
    min-height: 1.75rem;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid var(--rp-border) !important;
    color: var(--rp-muted) !important;
    background: var(--rp-surface) !important;
}}

div[data-testid="stPopover"] > button:hover {{
    border-color: var(--rp-border-hover) !important;
    color: var(--rp-text) !important;
    background: var(--rp-surface-hover) !important;
}}

/* Вкладки в стиле shadcn Pill Tabs */
div[data-baseweb="tab-list"] {{
    background: var(--rp-pill-bg);
    border: 1px solid var(--rp-border);
    border-radius: 10px;
    padding: 3px;
    gap: 4px;
    width: fit-content;
    margin-bottom: 0.55rem;
}}

div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {{
    display: none !important;
}}

button[data-baseweb="tab"] {{
    border-radius: 7px !important;
    padding: 0.34rem 0.85rem !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    color: var(--rp-muted) !important;
    background: transparent !important;
    border: none !important;
}}

button[data-baseweb="tab"] p {{
    color: var(--rp-muted) !important;
}}

button[data-baseweb="tab"][aria-selected="true"] {{
    background: var(--rp-surface-hover) !important;
    color: var(--rp-text) !important;
    font-weight: 600 !important;
}}

button[data-baseweb="tab"][aria-selected="true"] p {{
    color: var(--rp-text) !important;
}}

/* Таблицы и числовые колонки */
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {{
    border: 1px solid var(--rp-border);
    border-radius: 10px;
    overflow: hidden;
    font-variant-numeric: tabular-nums;
}}
</style>
"""


SHADCN_CSS: str = build_theme_css(theme="dark")


def inject_custom_css(theme: str = "dark") -> None:
    """Внедряет автономный CSS в стиле shadcn/ui Neutral Dashboard."""
    st.markdown(build_theme_css(theme=theme), unsafe_allow_html=True)
