"""Дизайн-система Diffracta (Diffracta Dark / Diffracta Light).

Объединяет воздушную иерархию и точную геометрию, прохладную глубину поверхностей
настольных инструментов и строгую типографику научного ПО.
Полностью автономна: не использует внешние CDN и веб-шрифты.
"""

from __future__ import annotations

import html
import streamlit as st

THEME_LABELS: dict[str, str] = {
    "dark": "Тёмная (Diffracta)",
    "light": "Светлая (Diffracta)",
}

STATUS_DOT_COLORS: dict[str, str] = {
    "OK": "#10B981",
    "INFO": "#3898EC",
    "WARNING": "#F59E0B",
    "ERROR": "#F43F5E",
    "NEUTRAL": "#64748B",
}

STATUS_LABELS: dict[str, str] = {
    "OK": "Чисто",
    "INFO": "Справка",
    "WARNING": "Внимание",
    "ERROR": "Ошибка",
}

THEME_TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0D1117",
        "sidebar": "#121721",
        "sidebar_border": "#1E2635",
        "card_bg": "linear-gradient(180deg, #1A2230 0%, #141A24 100%)",
        "card_flat": "#161C27",
        "card_shadow": "inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 1px 2px rgba(0, 0, 0, 0.28)",
        "surface": "#1C2433",
        "surface_hover": "#242E42",
        "pill_bg": "#131924",
        "border": "#293448",
        "border_subtle": "#1E2635",
        "border_hover": "#3A4863",
        "control_border": "#293448",
        "accent": "#3898EC",
        "accent_hover": "#52A8F5",
        "focus_border": "#3898EC",
        "focus_ring": "rgba(56, 152, 236, 0.24)",
        "text": "#F1F5F9",
        "body_text": "#CBD5E1",
        "muted": "#94A3B8",
        "subtle": "#64748B",
        "primary_bg": "#3898EC",
        "primary_hover": "#52A8F5",
        "primary_fg": "#FFFFFF",
        "header_bg": "rgba(13, 17, 23, 0.86)",
        "code_bg": "#121721",
        "code_border": "#1E2635",
        "table_head_bg": "#121721",
        "table_row_hover": "rgba(56, 152, 236, 0.09)",
        "table_row_alt": "rgba(255, 255, 255, 0.015)",
        "scrollbar_thumb": "#293448",
        "scrollbar_thumb_hover": "#3A4863",
        "slider_track": "#293448",
        "tag_bg": "rgba(56, 152, 236, 0.16)",
        "tag_border": "rgba(56, 152, 236, 0.36)",
        "tag_text": "#BAE6FD",
        "alert_info_bg": "rgba(56, 152, 236, 0.12)",
        "alert_info_border": "rgba(56, 152, 236, 0.34)",
        "alert_info_fg": "#E0F2FE",
        "alert_warn_bg": "rgba(245, 158, 11, 0.12)",
        "alert_warn_border": "rgba(245, 158, 11, 0.34)",
        "alert_warn_fg": "#FEF3C7",
        "alert_ok_bg": "rgba(16, 185, 129, 0.12)",
        "alert_ok_border": "rgba(16, 185, 129, 0.34)",
        "alert_ok_fg": "#D1FAE5",
        "alert_err_bg": "rgba(244, 63, 94, 0.13)",
        "alert_err_border": "rgba(244, 63, 94, 0.36)",
        "alert_err_fg": "#FFE4E6",
        "delta_good": "#10B981",
        "delta_bad": "#F43F5E",
    },
    "light": {
        "bg": "#F4F6FA",
        "sidebar": "#EBF0F6",
        "sidebar_border": "#D6DFEC",
        "card_bg": "#FFFFFF",
        "card_flat": "#FFFFFF",
        "card_shadow": "0 1px 3px rgba(15, 23, 42, 0.05), 0 1px 2px rgba(15, 23, 42, 0.03)",
        "surface": "#FFFFFF",
        "surface_hover": "#F1F5F9",
        "pill_bg": "#F1F5F9",
        "border": "#DCE3EE",
        "border_subtle": "#E2E8F0",
        "border_hover": "#94A3B8",
        "control_border": "#CBD5E1",
        "accent": "#1D78D1",
        "accent_hover": "#1666B5",
        "focus_border": "#1D78D1",
        "focus_ring": "rgba(29, 120, 209, 0.18)",
        "text": "#0F172A",
        "body_text": "#1E293B",
        "muted": "#475569",
        "subtle": "#64748B",
        "primary_bg": "#1D78D1",
        "primary_hover": "#1666B5",
        "primary_fg": "#FFFFFF",
        "header_bg": "rgba(244, 246, 250, 0.88)",
        "code_bg": "#F1F5F9",
        "code_border": "#DCE3EE",
        "table_head_bg": "#F8FAFC",
        "table_row_hover": "rgba(29, 120, 209, 0.06)",
        "table_row_alt": "rgba(15, 23, 42, 0.018)",
        "scrollbar_thumb": "#CBD5E1",
        "scrollbar_thumb_hover": "#94A3B8",
        "slider_track": "#CBD5E1",
        "tag_bg": "rgba(29, 120, 209, 0.10)",
        "tag_border": "rgba(29, 120, 209, 0.28)",
        "tag_text": "#0F4C8A",
        "alert_info_bg": "#EFF6FF",
        "alert_info_border": "#BFDBFE",
        "alert_info_fg": "#1E3A8A",
        "alert_warn_bg": "#FFFBEB",
        "alert_warn_border": "#FDE68A",
        "alert_warn_fg": "#78350F",
        "alert_ok_bg": "#ECFDF5",
        "alert_ok_border": "#A7F3D0",
        "alert_ok_fg": "#065F46",
        "alert_err_bg": "#FFF1F2",
        "alert_err_border": "#FECDD3",
        "alert_err_fg": "#881337",
        "delta_good": "#059669",
        "delta_bad": "#DC2626",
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
    """Возвращает геометрический SVG-логотип Diffracta (кристаллическая призма и дифракционный профиль)."""
    return (
        f'<svg width="{int(size)}" height="{int(size)}" viewBox="0 0 28 28" '
        f'fill="none" stroke="currentColor" stroke-width="1.65" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'<polygon points="14 2.2 24.2 8.1 24.2 19.9 14 25.8 3.8 19.9 3.8 8.1"/>'
        f'<path d="M5.8 18.2 H9.6 L11.5 14.5 L14 7.4 L16.5 14.5 L18.4 18.2 H22.2" '
        f'stroke="var(--rp-accent, #3898EC)" stroke-width="1.85"/>'
        f'<circle cx="14" cy="7.4" r="1.35" fill="var(--rp-accent, #3898EC)" stroke="none"/>'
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
    """Генерирует автономный CSS для темы Diffracta Dark (по умолчанию) или Diffracta Light."""
    t_key = "light" if theme == "light" else "dark"
    t = THEME_TOKENS[t_key]

    alert_code_bg = "rgba(15, 23, 42, 0.07)" if t_key == "light" else "rgba(255, 255, 255, 0.08)"

    data_editor_light_css = (
        """
[data-testid="stDataEditor"] {
    background-color: #FFFFFF !important;
    border: 1px solid var(--rp-border) !important;
    box-shadow: var(--rp-card-shadow);
}
[data-testid="stDataEditor"] canvas {
    filter: invert(0.925) hue-rotate(180deg) contrast(1.04) !important;
}
[data-testid="stDataEditor"] [role="grid"],
[data-testid="stDataEditor"] .dvn-scroller {
    background-color: #FFFFFF !important;
}
"""
        if t_key == "light"
        else """
[data-testid="stDataEditor"] {
    background-color: var(--rp-card-flat) !important;
    border: 1px solid var(--rp-border) !important;
    box-shadow: var(--rp-card-shadow);
}
"""
    )

    return f"""
<style>
:root {{
    color-scheme: {t_key};
    --rp-bg: {t["bg"]};
    --rp-sidebar: {t["sidebar"]};
    --rp-sidebar-border: {t["sidebar_border"]};
    --rp-card-bg: {t["card_bg"]};
    --rp-card-flat: {t["card_flat"]};
    --rp-card-shadow: {t["card_shadow"]};
    --rp-surface: {t["surface"]};
    --rp-surface-hover: {t["surface_hover"]};
    --rp-pill-bg: {t["pill_bg"]};
    --rp-border: {t["border"]};
    --rp-border-subtle: {t["border_subtle"]};
    --rp-border-hover: {t["border_hover"]};
    --rp-control-border: {t["control_border"]};
    --rp-accent: {t["accent"]};
    --rp-accent-hover: {t["accent_hover"]};
    --rp-focus-border: {t["focus_border"]};
    --rp-focus-ring: {t["focus_ring"]};
    --rp-text: {t["text"]};
    --rp-body-text: {t["body_text"]};
    --rp-muted: {t["muted"]};
    --rp-subtle: {t["subtle"]};
    --rp-primary-bg: {t["primary_bg"]};
    --rp-primary-hover: {t["primary_hover"]};
    --rp-primary-fg: {t["primary_fg"]};
    --rp-code-bg: {t["code_bg"]};
    --rp-code-border: {t["code_border"]};
    --rp-table-head-bg: {t["table_head_bg"]};
    --rp-table-row-hover: {t["table_row_hover"]};
    --rp-table-row-alt: {t["table_row_alt"]};
    --rp-scrollbar-thumb: {t["scrollbar_thumb"]};
    --rp-scrollbar-thumb-hover: {t["scrollbar_thumb_hover"]};
    --rp-slider-track: {t["slider_track"]};
    --rp-tag-bg: {t["tag_bg"]};
    --rp-tag-border: {t["tag_border"]};
    --rp-tag-text: {t["tag_text"]};
    --rp-alert-info-bg: {t["alert_info_bg"]};
    --rp-alert-info-border: {t["alert_info_border"]};
    --rp-alert-info-fg: {t["alert_info_fg"]};
    --rp-alert-warn-bg: {t["alert_warn_bg"]};
    --rp-alert-warn-border: {t["alert_warn_border"]};
    --rp-alert-warn-fg: {t["alert_warn_fg"]};
    --rp-alert-ok-bg: {t["alert_ok_bg"]};
    --rp-alert-ok-border: {t["alert_ok_border"]};
    --rp-alert-ok-fg: {t["alert_ok_fg"]};
    --rp-alert-err-bg: {t["alert_err_bg"]};
    --rp-alert-err-border: {t["alert_err_border"]};
    --rp-alert-err-fg: {t["alert_err_fg"]};
    --rp-delta-good: {t["delta_good"]};
    --rp-delta-bad: {t["delta_bad"]};
    --rp-font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Inter, Roboto, sans-serif;
    --rp-font-mono: "JetBrains Mono", "SFMono-Regular", Consolas, "Liberation Mono", monospace;
}}

/* Общий фон холста, color-scheme и базовая типографика */
html, body, [data-testid="stAppViewContainer"], .stApp {{
    color-scheme: {t_key};
    background-color: var(--rp-bg) !important;
    color: var(--rp-text) !important;
    font-family: var(--rp-font-sans);
    -webkit-font-smoothing: antialiased;
}}

[data-testid="stHeader"] {{
    background-color: {t["header_bg"]} !important;
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--rp-border-subtle);
}}

[data-testid="stHeader"] button,
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button {{
    color: var(--rp-muted) !important;
    background-color: transparent !important;
    border-radius: 8px !important;
}}

[data-testid="stHeader"] button:hover,
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="collapsedControl"] button:hover {{
    color: var(--rp-text) !important;
    background-color: var(--rp-surface-hover) !important;
}}

[data-testid="stHeader"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="collapsedControl"] svg {{
    fill: currentColor !important;
    color: var(--rp-muted) !important;
}}

[data-testid="stHeader"] button:hover svg,
[data-testid="stSidebarCollapseButton"] button:hover svg,
[data-testid="collapsedControl"] button:hover svg {{
    color: var(--rp-text) !important;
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

/* Тонкие скроллбары */
*::-webkit-scrollbar {{
    width: 8px;
    height: 8px;
}}

*::-webkit-scrollbar-track {{
    background: transparent;
}}

*::-webkit-scrollbar-thumb {{
    background-color: var(--rp-scrollbar-thumb);
    border-radius: 999px;
    border: 2px solid transparent;
    background-clip: content-box;
}}

*::-webkit-scrollbar-thumb:hover {{
    background-color: var(--rp-scrollbar-thumb-hover);
}}

hr {{
    border: none !important;
    border-top: 1px solid var(--rp-border-subtle) !important;
    margin: 0.9rem 0 !important;
}}

/* Сайдбар Diffracta */
section[data-testid="stSidebar"] {{
    background-color: var(--rp-sidebar) !important;
    border-right: 1px solid var(--rp-sidebar-border) !important;
}}

section[data-testid="stSidebar"] .block-container {{
    padding-top: 1.2rem !important;
}}

.rp-sidebar-brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--rp-text);
    padding: 0.15rem 0 0.7rem 0;
    border-bottom: 1px solid var(--rp-border-subtle);
    margin-bottom: 0.7rem;
}}

.rp-sidebar-brand-title {{
    font-size: 1.02rem;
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
    font-weight: 650;
    text-transform: uppercase;
    letter-spacing: 0.065em;
    color: var(--rp-subtle);
    margin: 0.95rem 0 0.38rem 0;
}}

.rp-export-group-label {{
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.055em;
    color: var(--rp-subtle);
    margin: 0.75rem 0 0.3rem 0;
}}

/* Типографика виджетов */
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

/* Код, блоки кода и st.text */
code {{
    background-color: var(--rp-code-bg) !important;
    color: var(--rp-text) !important;
    border: 1px solid var(--rp-code-border);
    border-radius: 5px;
    padding: 0.08rem 0.34rem;
    font-family: var(--rp-font-mono);
    font-size: 0.86em;
}}

[data-testid="stCodeBlock"],
[data-testid="stCodeBlock"] pre,
pre {{
    background-color: var(--rp-code-bg) !important;
    color: var(--rp-text) !important;
    border: 1px solid var(--rp-code-border) !important;
    border-radius: 10px !important;
    font-family: var(--rp-font-mono) !important;
}}

[data-testid="stCodeBlock"] code,
pre code {{
    background-color: transparent !important;
    border: none !important;
    padding: 0 !important;
    color: var(--rp-text) !important;
}}

[data-testid="stCodeBlock"] button {{
    color: var(--rp-muted) !important;
}}

[data-testid="stText"],
[data-testid="stText"] pre {{
    background-color: transparent !important;
    border: none !important;
    color: var(--rp-body-text) !important;
    font-family: var(--rp-font-mono) !important;
    font-size: 12.2px !important;
}}

/* Поля ввода, селекты и фокус-кольцо Diffracta (Streamlit 1.68 / BaseWeb) */
[data-testid="stTextInputRootElement"],
[data-testid="stTextInputRootElement"] > div,
[data-testid="stTextInputRootElement"] input,
[data-testid="stNumberInputContainer"],
[data-testid="stNumberInputContainer"] > div,
[data-testid="stNumberInputContainer"] input,
[data-baseweb="input"],
[data-baseweb="input"] > div,
[data-baseweb="input"] input,
[data-baseweb="base-input"],
[data-baseweb="base-input"] input,
[data-baseweb="select"] > div,
[data-baseweb="select"] > div > div,
[data-baseweb="select"] div[role="combobox"],
[data-baseweb="select"] input,
[data-baseweb="select"] [data-baseweb="base-input"] {{
    background-color: var(--rp-surface) !important;
    border-color: var(--rp-control-border) !important;
    color: var(--rp-text) !important;
    -webkit-text-fill-color: var(--rp-text) !important;
}}

[data-testid="stTextInputRootElement"],
[data-testid="stNumberInputContainer"],
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="select"] > div {{
    border-radius: 8px !important;
}}

[data-baseweb="select"] span,
[data-baseweb="select"] div {{
    color: var(--rp-text) !important;
}}

input::placeholder,
textarea::placeholder {{
    color: var(--rp-subtle) !important;
    -webkit-text-fill-color: var(--rp-subtle) !important;
    opacity: 1 !important;
}}

[data-baseweb="select"] svg {{
    fill: var(--rp-muted) !important;
    color: var(--rp-muted) !important;
}}

[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within,
[data-baseweb="input"]:focus-within,
[data-baseweb="base-input"]:focus-within,
[data-baseweb="select"] > div:focus-within,
textarea:focus,
input:focus {{
    border-color: var(--rp-focus-border) !important;
    box-shadow: 0 0 0 2.5px var(--rp-focus-ring) !important;
    outline: none !important;
}}

/* Теги st.multiselect */
[data-baseweb="tag"] {{
    background-color: var(--rp-tag-bg) !important;
    border: 1px solid var(--rp-tag-border) !important;
    color: var(--rp-tag-text) !important;
    border-radius: 6px !important;
}}

[data-baseweb="tag"] span {{
    color: var(--rp-tag-text) !important;
}}

[data-baseweb="tag"] svg {{
    fill: var(--rp-tag-text) !important;
    color: var(--rp-tag-text) !important;
}}

/* Чекбоксы, радио и слайдеры (невыбранные и активные состояния) */
[data-baseweb="checkbox"],
[data-baseweb="radio"],
[data-testid="stSlider"] {{
    accent-color: var(--rp-accent) !important;
}}

[data-baseweb="checkbox"] [aria-checked="false"],
[data-baseweb="checkbox"] > span:first-child,
[data-baseweb="radio"] div[aria-checked="false"] {{
    background-color: var(--rp-surface) !important;
    border-color: var(--rp-control-border) !important;
}}

[data-baseweb="checkbox"] input:checked + div,
[data-baseweb="checkbox"] input:checked + span,
[data-baseweb="checkbox"] [aria-checked="true"] {{
    background-color: var(--rp-accent) !important;
    border-color: var(--rp-accent) !important;
}}

[data-baseweb="checkbox"] [aria-checked="true"] svg {{
    fill: var(--rp-primary-fg) !important;
    color: var(--rp-primary-fg) !important;
}}

[data-baseweb="radio"] div[aria-checked="true"] {{
    background-color: var(--rp-surface) !important;
    border-color: var(--rp-accent) !important;
}}

[data-baseweb="radio"] div[aria-checked="true"] > div {{
    background-color: var(--rp-accent) !important;
}}

[data-testid="stSlider"] [data-baseweb="slider"] > div > div {{
    background-color: var(--rp-slider-track) !important;
}}

[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {{
    background-color: var(--rp-accent) !important;
}}

[data-testid="stSlider"] div[role="slider"] {{
    background-color: var(--rp-accent) !important;
    border: 2px solid var(--rp-card-flat) !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25) !important;
}}

[data-testid="stSlider"] div[role="slider"]:focus {{
    box-shadow: 0 0 0 3px var(--rp-focus-ring) !important;
}}

[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"] {{
    color: var(--rp-muted) !important;
    font-variant-numeric: tabular-nums;
}}

[data-testid="stSliderThumbValue"] {{
    color: var(--rp-accent) !important;
    font-weight: 600 !important;
    font-variant-numeric: tabular-nums;
}}

/* Popover, выпадающие списки и тултипы */
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="popover"] ul[role="listbox"],
[data-baseweb="menu"],
[data-testid="stPopoverBody"],
[data-testid="stTooltipContent"],
[data-baseweb="tooltip"] > div,
ul[role="listbox"] {{
    background-color: var(--rp-card-flat) !important;
    border: 1px solid var(--rp-border) !important;
    color: var(--rp-text) !important;
    border-radius: 10px !important;
}}

[data-baseweb="menu"] li,
li[role="option"] {{
    background-color: var(--rp-card-flat) !important;
    color: var(--rp-body-text) !important;
}}

[data-baseweb="menu"] li:hover,
li[role="option"]:hover,
li[role="option"][aria-selected="true"] {{
    background-color: var(--rp-surface-hover) !important;
    color: var(--rp-text) !important;
}}

/* Expander (Streamlit 1.68 details / summary / stExpanderDetails) */
[data-testid="stExpander"] {{
    background-color: var(--rp-card-flat) !important;
    border: 1px solid var(--rp-border) !important;
    border-radius: 10px !important;
    box-shadow: var(--rp-card-shadow);
    overflow: hidden;
}}

[data-testid="stExpander"] details,
[data-testid="stExpander"] summary,
[data-testid="stExpander"] details > summary {{
    background-color: var(--rp-card-flat) !important;
    color: var(--rp-text) !important;
}}

[data-testid="stExpander"] summary:hover,
[data-testid="stExpander"] details > summary:hover {{
    background-color: var(--rp-surface-hover) !important;
}}

[data-testid="stExpanderDetails"] {{
    background-color: var(--rp-card-flat) !important;
}}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span {{
    color: var(--rp-text) !important;
    font-weight: 500;
}}

[data-testid="stExpander"] summary svg {{
    fill: var(--rp-muted) !important;
    color: var(--rp-muted) !important;
}}

/* Системные уведомления stAlert (info / warning / success / error) */
[data-testid="stAlert"],
[data-testid="stAlertContainer"] {{
    border-radius: 10px !important;
}}

[data-testid="stAlert"] > div,
[data-testid="stAlertContainer"] > div {{
    background-color: var(--rp-alert-info-bg) !important;
    border: 1px solid var(--rp-alert-info-border) !important;
    color: var(--rp-alert-info-fg) !important;
    border-radius: 10px !important;
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) > div,
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) > div {{
    background-color: var(--rp-alert-info-bg) !important;
    border-color: var(--rp-alert-info-border) !important;
    color: var(--rp-alert-info-fg) !important;
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) > div,
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) > div {{
    background-color: var(--rp-alert-warn-bg) !important;
    border-color: var(--rp-alert-warn-border) !important;
    color: var(--rp-alert-warn-fg) !important;
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) > div,
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) > div {{
    background-color: var(--rp-alert-ok-bg) !important;
    border-color: var(--rp-alert-ok-border) !important;
    color: var(--rp-alert-ok-fg) !important;
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) > div,
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) > div {{
    background-color: var(--rp-alert-err-bg) !important;
    border-color: var(--rp-alert-err-border) !important;
    color: var(--rp-alert-err-fg) !important;
}}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] li,
[data-testid="stAlert"] svg,
[data-testid="stAlertContainer"] p,
[data-testid="stAlertContainer"] span,
[data-testid="stAlertContainer"] li,
[data-testid="stAlertContainer"] svg {{
    color: inherit !important;
    fill: currentColor !important;
}}

[data-testid="stAlert"] code,
[data-testid="stAlertContainer"] code {{
    background-color: {alert_code_bg} !important;
    border: none !important;
    color: inherit !important;
}}

/* File Uploader (dropzone, кнопка Browse files, список файлов) */
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--rp-surface) !important;
    border: 1px dashed var(--rp-control-border) !important;
    color: var(--rp-body-text) !important;
    border-radius: 10px !important;
}}

[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: var(--rp-accent) !important;
}}

[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] div {{
    color: var(--rp-muted) !important;
}}

[data-testid="stFileUploaderDropzone"] svg {{
    fill: var(--rp-muted) !important;
    color: var(--rp-muted) !important;
}}

[data-testid="stFileUploaderDropzone"] button {{
    background-color: var(--rp-pill-bg) !important;
    border: 1px solid var(--rp-control-border) !important;
    color: var(--rp-text) !important;
    border-radius: 7px !important;
    font-weight: 500 !important;
}}

[data-testid="stFileUploaderDropzone"] button:hover {{
    background-color: var(--rp-surface-hover) !important;
    border-color: var(--rp-border-hover) !important;
}}

[data-testid="stFileUploaderFile"] {{
    background-color: var(--rp-card-flat) !important;
    border: 1px solid var(--rp-border) !important;
    border-radius: 8px !important;
    color: var(--rp-text) !important;
}}

[data-testid="stFileUploaderFile"] div,
[data-testid="stFileUploaderFile"] small,
[data-testid="stFileUploaderFile"] span {{
    color: var(--rp-body-text) !important;
}}

[data-testid="stFileUploaderDeleteBtn"] button,
[data-testid="stFileUploaderFile"] button {{
    color: var(--rp-muted) !important;
    background: transparent !important;
}}

[data-testid="stFileUploaderDeleteBtn"] button:hover,
[data-testid="stFileUploaderFile"] button:hover {{
    color: var(--rp-text) !important;
}}

/* Кнопки +/- в number_input */
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {{
    background-color: var(--rp-pill-bg) !important;
    color: var(--rp-text) !important;
    border-color: var(--rp-control-border) !important;
}}

[data-testid="stNumberInputStepDown"]:hover,
[data-testid="stNumberInputStepUp"]:hover {{
    background-color: var(--rp-surface-hover) !important;
    color: var(--rp-accent) !important;
}}

/* Заголовок рабочего пространства */
.rp-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding: 0.8rem 1.15rem;
    background: var(--rp-card-flat);
    border: 1px solid var(--rp-border);
    border-radius: 12px;
    box-shadow: var(--rp-card-shadow);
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
    margin: 0.14rem 0 0 0;
}}

.rp-mono {{
    font-family: var(--rp-font-mono);
    font-variant-numeric: tabular-nums;
}}

/* KPI-карточки Diffracta */
.rp-kpi-card {{
    background: var(--rp-card-bg);
    border: 1px solid var(--rp-border);
    border-radius: 12px;
    padding: 1rem 1.15rem;
    min-height: 126px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: var(--rp-card-shadow);
}}

.rp-kpi-card sub,
.rp-kpi-card sup,
.rp-table sub,
.rp-table sup,
.rp-diag-card sub,
.rp-diag-card sup,
.rp-glossary-card sub,
.rp-glossary-card sup,
[data-testid="stMarkdownContainer"] sub,
[data-testid="stMarkdownContainer"] sup {{
    font-size: 0.72em;
    line-height: 0;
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
    font-size: 27px;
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

/* Карточка главного графика */
.st-key-rp_plot_card {{
    background: var(--rp-card-flat);
    border: 1px solid var(--rp-border);
    border-radius: 12px;
    padding: 16px 18px 12px 18px;
    box-shadow: var(--rp-card-shadow);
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

/* Стартовый экран (Onboarding Diffracta) */
.rp-onboard {{
    padding: 2.1rem 1.4rem 1.6rem 1.4rem;
    max-width: 1020px;
    margin: 0 auto;
}}

.rp-onboard-hero {{
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 1.35rem;
}}

.rp-onboard-icon {{
    width: 52px;
    height: 52px;
    border-radius: 14px;
    background: var(--rp-pill-bg);
    border: 1px solid var(--rp-border);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--rp-text);
    flex-shrink: 0;
}}

.rp-onboard-title {{
    font-size: 1.24rem;
    font-weight: 650;
    letter-spacing: -0.025em;
    color: var(--rp-text);
    margin: 0;
    line-height: 1.25;
}}

.rp-onboard-sub {{
    font-size: 0.88rem;
    color: var(--rp-muted);
    margin: 0.25rem 0 0 0;
    line-height: 1.45;
}}

.rp-onboard-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 1.25rem;
}}

@media (max-width: 1120px) {{
    .rp-onboard-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

@media (max-width: 640px) {{
    .rp-onboard-grid {{
        grid-template-columns: 1fr;
    }}
}}

.rp-onboard-step {{
    background: var(--rp-card-bg);
    border: 1px solid var(--rp-border);
    border-radius: 11px;
    padding: 0.9rem 0.95rem;
    box-shadow: var(--rp-card-shadow);
}}

.rp-onboard-num {{
    font-family: var(--rp-font-mono);
    font-size: 11px;
    font-weight: 650;
    letter-spacing: 0.06em;
    color: var(--rp-accent);
    margin-bottom: 0.35rem;
}}

.rp-onboard-step-title {{
    font-size: 13.5px;
    font-weight: 600;
    color: var(--rp-text);
    margin-bottom: 0.28rem;
    line-height: 1.3;
}}

.rp-onboard-step-desc {{
    font-size: 12.2px;
    color: var(--rp-muted);
    line-height: 1.45;
}}

.rp-onboard-formats {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding-top: 0.9rem;
    border-top: 1px solid var(--rp-border-subtle);
    font-size: 12.4px;
    color: var(--rp-muted);
}}

.rp-onboard-chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}}

.rp-format-chip {{
    font-family: var(--rp-font-mono);
    font-size: 11.5px;
    padding: 0.14rem 0.48rem;
    border-radius: 6px;
    background: var(--rp-pill-bg);
    border: 1px solid var(--rp-border);
    color: var(--rp-body-text);
}}

/* Сегментный переключатель шкалы (st.segmented_control) */
[data-testid="stButtonGroup"] {{
    background: var(--rp-pill-bg) !important;
    border: 1px solid var(--rp-border) !important;
    border-radius: 9px !important;
    padding: 2px !important;
    gap: 2px !important;
}}

[data-testid="stButtonGroup"] button[kind="segmented_control"] {{
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 7px !important;
    color: var(--rp-muted) !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
}}

[data-testid="stButtonGroup"] button[kind="segmented_control"] p,
[data-testid="stButtonGroup"] button[kind="segmented_control"] span {{
    color: var(--rp-muted) !important;
}}

[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {{
    background: var(--rp-surface) !important;
    border: 1px solid var(--rp-control-border) !important;
    border-radius: 7px !important;
    color: var(--rp-text) !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
}}

[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] p,
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] span {{
    color: var(--rp-text) !important;
}}

/* Карточка диагностики Критика */
.rp-diag-card {{
    background: var(--rp-card-flat);
    border: 1px solid var(--rp-border);
    border-radius: 10px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.6rem;
    box-shadow: var(--rp-card-shadow);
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
    box-shadow: var(--rp-card-shadow);
}}

/* Нативные HTML-таблицы Diffracta (идеальны в тёмной и светлой темах) */
.rp-table-wrap {{
    width: 100%;
    overflow: auto;
    border: 1px solid var(--rp-border);
    border-radius: 10px;
    background: var(--rp-card-flat);
    box-shadow: var(--rp-card-shadow);
    margin-bottom: 0.6rem;
}}

.rp-table {{
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 12.6px;
    line-height: 1.42;
    color: var(--rp-body-text);
    font-variant-numeric: tabular-nums;
}}

.rp-table thead th {{
    position: sticky;
    top: 0;
    z-index: 2;
    background: var(--rp-table-head-bg);
    color: var(--rp-muted);
    font-size: 11.5px;
    font-weight: 600;
    text-align: left;
    padding: 0.54rem 0.72rem;
    border-bottom: 1px solid var(--rp-border);
    white-space: nowrap;
}}

.rp-table tbody td {{
    padding: 0.45rem 0.72rem;
    border-bottom: 1px solid var(--rp-border-subtle);
    color: var(--rp-body-text);
    vertical-align: middle;
}}

.rp-table tbody tr:last-child td {{
    border-bottom: none;
}}

.rp-table tbody tr:nth-child(even) td {{
    background: var(--rp-table-row-alt);
}}

.rp-table tbody tr:hover td {{
    background: var(--rp-table-row-hover);
    color: var(--rp-text);
}}

.rp-table th.rp-num,
.rp-table td.rp-num {{
    font-family: var(--rp-font-mono);
    text-align: right;
    white-space: nowrap;
}}

.rp-table td.rp-mono-col {{
    font-family: var(--rp-font-mono);
    white-space: nowrap;
}}

/* Кнопки: Primary — стально-голубой акцент Diffracta */
div.stButton > button[kind="primary"],
div.stButton > button[data-testid="stBaseButton-primary"],
div.stDownloadButton > button[kind="primary"],
div.stDownloadButton > button[data-testid="stBaseButton-primary"] {{
    background-color: var(--rp-primary-bg) !important;
    border: 1px solid var(--rp-primary-bg) !important;
    color: var(--rp-primary-fg) !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}}

div.stButton > button[kind="primary"] p,
div.stButton > button[kind="primary"] span,
div.stButton > button[data-testid="stBaseButton-primary"] p,
div.stButton > button[data-testid="stBaseButton-primary"] span,
div.stDownloadButton > button[kind="primary"] p,
div.stDownloadButton > button[kind="primary"] span,
div.stDownloadButton > button[data-testid="stBaseButton-primary"] p,
div.stDownloadButton > button[data-testid="stBaseButton-primary"] span {{
    color: var(--rp-primary-fg) !important;
}}

div.stButton > button[kind="primary"]:hover,
div.stButton > button[data-testid="stBaseButton-primary"]:hover,
div.stDownloadButton > button[kind="primary"]:hover,
div.stDownloadButton > button[data-testid="stBaseButton-primary"]:hover {{
    background-color: var(--rp-primary-hover) !important;
    border-color: var(--rp-primary-hover) !important;
}}

div.stButton > button[kind="primary"]:disabled,
div.stButton > button[data-testid="stBaseButton-primary"]:disabled,
div.stDownloadButton > button[kind="primary"]:disabled,
div.stDownloadButton > button[data-testid="stBaseButton-primary"]:disabled {{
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
div.stDownloadButton > button[kind="secondary"],
div.stDownloadButton > button[data-testid="stBaseButton-secondary"],
div.stDownloadButton > button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]) {{
    background-color: var(--rp-surface) !important;
    border: 1px solid var(--rp-control-border) !important;
    color: var(--rp-text) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
}}

div.stButton > button[kind="secondary"] p,
div.stButton > button[kind="secondary"] span,
div.stDownloadButton > button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]) p,
div.stDownloadButton > button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]) span {{
    color: var(--rp-text) !important;
}}

div.stButton > button[kind="secondary"]:hover,
div.stButton > button[data-testid="stBaseButton-secondary"]:hover,
div.stDownloadButton > button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]):hover {{
    background-color: var(--rp-surface-hover) !important;
    border-color: var(--rp-border-hover) !important;
    color: var(--rp-text) !important;
}}

div.stButton > button[kind="secondary"]:disabled,
div.stButton > button[data-testid="stBaseButton-secondary"]:disabled,
div.stDownloadButton > button:disabled {{
    opacity: 0.48 !important;
    cursor: not-allowed !important;
    background-color: var(--rp-pill-bg) !important;
    border-color: var(--rp-border) !important;
    color: var(--rp-subtle) !important;
}}

div.stButton > button[kind="secondary"]:disabled p,
div.stButton > button[kind="secondary"]:disabled span,
div.stButton > button[data-testid="stBaseButton-secondary"]:disabled p,
div.stButton > button[data-testid="stBaseButton-secondary"]:disabled span,
div.stDownloadButton > button:disabled p,
div.stDownloadButton > button:disabled span {{
    color: var(--rp-subtle) !important;
}}

/* Компактный переключатель темы в шапке и кнопки справки ? (Streamlit 1.68) */
[data-testid="stPopover"] button,
button[data-testid="stPopoverButton"] {{
    border-radius: 999px !important;
    padding: 0.12rem 0.52rem !important;
    min-height: 1.75rem !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    border: 1px solid var(--rp-control-border) !important;
    color: var(--rp-muted) !important;
    background-color: var(--rp-surface) !important;
}}

[data-testid="stPopover"] button p,
[data-testid="stPopover"] button span,
button[data-testid="stPopoverButton"] p,
button[data-testid="stPopoverButton"] span {{
    color: var(--rp-muted) !important;
}}

[data-testid="stPopover"] button svg,
button[data-testid="stPopoverButton"] svg {{
    color: var(--rp-muted) !important;
    fill: currentColor !important;
}}

[data-testid="stPopover"] button:hover,
button[data-testid="stPopoverButton"]:hover {{
    border-color: var(--rp-accent) !important;
    color: var(--rp-text) !important;
    background-color: var(--rp-surface-hover) !important;
}}

[data-testid="stPopover"] button:hover p,
[data-testid="stPopover"] button:hover span,
button[data-testid="stPopoverButton"]:hover p,
button[data-testid="stPopoverButton"]:hover span,
[data-testid="stPopover"] button:hover svg,
button[data-testid="stPopoverButton"]:hover svg {{
    color: var(--rp-text) !important;
}}

.st-key-rp_theme_popover [data-testid="stPopover"] button,
.st-key-rp_theme_popover button[data-testid="stPopoverButton"] {{
    border-radius: 8px !important;
    padding: 0.28rem 0.7rem !important;
    min-height: 2.2rem !important;
    font-size: 0.95rem !important;
    border: 1px solid var(--rp-control-border) !important;
    background-color: var(--rp-surface) !important;
    color: var(--rp-text) !important;
}}

.st-key-rp_theme_popover [data-testid="stPopover"] button p,
.st-key-rp_theme_popover [data-testid="stPopover"] button span,
.st-key-rp_theme_popover button[data-testid="stPopoverButton"] p,
.st-key-rp_theme_popover button[data-testid="stPopoverButton"] span {{
    color: var(--rp-text) !important;
}}

.st-key-rp_theme_popover [data-testid="stPopover"] button:hover,
.st-key-rp_theme_popover button[data-testid="stPopoverButton"]:hover {{
    background-color: var(--rp-surface-hover) !important;
    border-color: var(--rp-border-hover) !important;
}}

/* Индикатор доступного обновления в шапке и блок release notes */
.st-key-rp_update_popover [data-testid="stPopover"] button,
.st-key-rp_update_popover button[data-testid="stPopoverButton"] {{
    border-radius: 8px !important;
    padding: 0.28rem 0.65rem !important;
    min-height: 2.2rem !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    border: 1px solid var(--rp-tag-border) !important;
    background-color: var(--rp-tag-bg) !important;
    color: var(--rp-tag-text) !important;
    font-family: var(--rp-font-mono) !important;
    white-space: nowrap !important;
}}

.st-key-rp_update_popover [data-testid="stPopover"] button p,
.st-key-rp_update_popover [data-testid="stPopover"] button span,
.st-key-rp_update_popover button[data-testid="stPopoverButton"] p,
.st-key-rp_update_popover button[data-testid="stPopoverButton"] span {{
    color: var(--rp-tag-text) !important;
}}

.st-key-rp_update_popover [data-testid="stPopover"] button:hover,
.st-key-rp_update_popover button[data-testid="stPopoverButton"]:hover {{
    border-color: var(--rp-accent) !important;
    background-color: var(--rp-surface-hover) !important;
}}

.rp-release-notes {{
    background: var(--rp-code-bg);
    border: 1px solid var(--rp-border-subtle);
    border-radius: 8px;
    padding: 0.55rem 0.72rem;
    margin: 0.55rem 0;
    max-height: 180px;
    overflow-y: auto;
    font-size: 12.2px;
    line-height: 1.48;
    color: var(--rp-body-text);
}}

a[data-testid="stLinkButton"] {{
    background-color: var(--rp-surface) !important;
    border: 1px solid var(--rp-control-border) !important;
    color: var(--rp-text) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
}}

a[data-testid="stLinkButton"] p,
a[data-testid="stLinkButton"] span {{
    color: var(--rp-text) !important;
}}

a[data-testid="stLinkButton"]:hover {{
    background-color: var(--rp-surface-hover) !important;
    border-color: var(--rp-accent) !important;
}}

/* Вкладки в стиле Pill Tabs */
div[data-baseweb="tab-list"] {{
    background: var(--rp-pill-bg);
    border: 1px solid var(--rp-border);
    border-radius: 10px;
    padding: 3px;
    gap: 4px;
    width: fit-content;
    margin-bottom: 0.6rem;
}}

div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {{
    display: none !important;
}}

button[data-baseweb="tab"] {{
    border-radius: 7px !important;
    padding: 0.34rem 0.88rem !important;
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
    background: var(--rp-surface) !important;
    color: var(--rp-text) !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
}}

button[data-baseweb="tab"][aria-selected="true"] p {{
    color: var(--rp-text) !important;
}}

/* Интерактивные таблицы stDataEditor */
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {{
    border: 1px solid var(--rp-border);
    border-radius: 10px;
    overflow: hidden;
    font-variant-numeric: tabular-nums;
}}
{data_editor_light_css}
</style>
"""


SHADCN_CSS: str = build_theme_css(theme="dark")


def inject_custom_css(theme: str = "dark") -> None:
    """Внедряет автономный CSS дизайн-системы Diffracta."""
    st.markdown(build_theme_css(theme=theme), unsafe_allow_html=True)
