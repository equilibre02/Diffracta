"""Стилизация веб-интерфейса RietveldPilot в эстетике shadcn/ui Scientific Dashboard.

Поддерживает переключение темы (Тёмная по умолчанию / Светлая) и 4 акцентных цвета.
Полностью автономна: не использует внешние CDN и веб-шрифты.
"""

from __future__ import annotations

import html
import streamlit as st

THEME_LABELS: dict[str, str] = {
    "dark": "Тёмная (shadcn)",
    "light": "Светлая (shadcn)",
}

ACCENT_PRESETS: dict[str, dict[str, str]] = {
    "cobalt": {"label": "Кобальт", "main": "#3B82F6", "hover": "#2563EB", "soft": "rgba(59, 130, 246, 0.14)"},
    "emerald": {"label": "Изумруд", "main": "#10B981", "hover": "#059669", "soft": "rgba(16, 185, 129, 0.14)"},
    "violet": {"label": "Фиолет", "main": "#8B5CF6", "hover": "#7C3AED", "soft": "rgba(139, 92, 246, 0.14)"},
    "amber": {"label": "Янтарь", "main": "#F59E0B", "hover": "#D97706", "soft": "rgba(245, 158, 11, 0.14)"},
}

THEME_TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#09090B",
        "sidebar": "#111114",
        "surface": "#18181B",
        "surface_alt": "#111114",
        "input_bg": "#18181B",
        "border": "#27272A",
        "border_strong": "#3F3F46",
        "text": "#FAFAFA",
        "body_text": "#E4E4E7",
        "muted": "#A1A1AA",
        "pill_bg": "#27272A",
        "pill_text": "#E4E4E7",
        "header_bg": "rgba(9, 9, 11, 0.82)",
        "shadow": "0 1px 3px rgba(0, 0, 0, 0.35)",
        "delta_good": "#34D399",
        "delta_bad": "#FB7185",
    },
    "light": {
        "bg": "#F8FAFC",
        "sidebar": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "input_bg": "#FFFFFF",
        "border": "#E2E8F0",
        "border_strong": "#CBD5E1",
        "text": "#0F172A",
        "body_text": "#1E293B",
        "muted": "#64748B",
        "pill_bg": "#F1F5F9",
        "pill_text": "#334155",
        "header_bg": "rgba(248, 250, 252, 0.88)",
        "shadow": "0 1px 2px rgba(15, 23, 42, 0.04)",
        "delta_good": "#047857",
        "delta_bad": "#BE123C",
    },
}

SEVERITY_PALETTE_BY_THEME: dict[str, dict[str, dict[str, str]]] = {
    "dark": {
        "OK": {"bg": "rgba(16, 185, 129, 0.14)", "border": "rgba(16, 185, 129, 0.36)", "text": "#34D399", "label": "Чисто"},
        "INFO": {"bg": "rgba(59, 130, 246, 0.14)", "border": "rgba(59, 130, 246, 0.36)", "text": "#60A5FA", "label": "Справка"},
        "WARNING": {"bg": "rgba(245, 158, 11, 0.14)", "border": "rgba(245, 158, 11, 0.38)", "text": "#FBBF24", "label": "Внимание"},
        "ERROR": {"bg": "rgba(244, 63, 94, 0.15)", "border": "rgba(244, 63, 94, 0.40)", "text": "#FB7185", "label": "Ошибка"},
    },
    "light": {
        "OK": {"bg": "#ECFDF5", "border": "#A7F3D0", "text": "#047857", "label": "Чисто"},
        "INFO": {"bg": "#EFF6FF", "border": "#BFDBFE", "text": "#1D4ED8", "label": "Справка"},
        "WARNING": {"bg": "#FFFBEB", "border": "#FDE68A", "text": "#B45309", "label": "Внимание"},
        "ERROR": {"bg": "#FFF1F2", "border": "#FECDD3", "text": "#BE123C", "label": "Ошибка"},
    },
}

# Обратная совместимость со ссылками на SEVERITY_PALETTE
SEVERITY_PALETTE = SEVERITY_PALETTE_BY_THEME["dark"]


def get_severity_palette(severity: str, theme: str = "dark") -> dict[str, str]:
    """Возвращает цвета бейджа/карточки диагностики для выбранной темы."""
    t_key = "light" if theme == "light" else "dark"
    theme_map = SEVERITY_PALETTE_BY_THEME[t_key]
    return theme_map.get(severity.upper(), theme_map["INFO"])


def build_theme_css(theme: str = "dark", accent: str = "cobalt") -> str:
    """Генерирует автономный CSS для выбранной темы (dark/light) и акцента."""
    t_key = "light" if theme == "light" else "dark"
    a_key = accent if accent in ACCENT_PRESETS else "cobalt"
    t = THEME_TOKENS[t_key]
    a = ACCENT_PRESETS[a_key]

    return f"""
<style>
:root {{
    --rp-bg: {t["bg"]};
    --rp-sidebar: {t["sidebar"]};
    --rp-surface: {t["surface"]};
    --rp-surface-alt: {t["surface_alt"]};
    --rp-input-bg: {t["input_bg"]};
    --rp-border: {t["border"]};
    --rp-border-strong: {t["border_strong"]};
    --rp-text: {t["text"]};
    --rp-body-text: {t["body_text"]};
    --rp-muted: {t["muted"]};
    --rp-pill-bg: {t["pill_bg"]};
    --rp-pill-text: {t["pill_text"]};
    --rp-shadow: {t["shadow"]};
    --rp-accent: {a["main"]};
    --rp-accent-hover: {a["hover"]};
    --rp-accent-soft: {a["soft"]};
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

/* Сайдбар */
section[data-testid="stSidebar"] {{
    background-color: var(--rp-sidebar) !important;
    border-right: 1px solid var(--rp-border) !important;
}}

section[data-testid="stSidebar"] * {{
    color: var(--rp-text);
}}

section[data-testid="stSidebar"] .block-container {{
    padding-top: 1.2rem !important;
}}

/* Поля ввода, селекты, экспандеры, поповеры и виджеты при живом переключении темы */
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

[data-testid="stExpander"] {{
    background-color: var(--rp-surface) !important;
    border: 1px solid var(--rp-border) !important;
    border-radius: 10px !important;
}}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {{
    color: var(--rp-text) !important;
}}

[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="select"] > div {{
    background-color: var(--rp-input-bg) !important;
    border-color: var(--rp-border-strong) !important;
    color: var(--rp-text) !important;
}}

[data-baseweb="input"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] div {{
    color: var(--rp-text) !important;
}}

[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-testid="stPopoverBody"],
ul[role="listbox"] {{
    background-color: var(--rp-surface) !important;
    border-color: var(--rp-border) !important;
    color: var(--rp-text) !important;
}}

li[role="option"] {{
    background-color: var(--rp-surface) !important;
    color: var(--rp-text) !important;
}}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {{
    background-color: var(--rp-accent-soft) !important;
    color: var(--rp-accent) !important;
}}

[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--rp-surface-alt) !important;
    border: 1px dashed var(--rp-border-strong) !important;
    color: var(--rp-text) !important;
}}

[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {{
    background-color: var(--rp-surface-alt) !important;
    color: var(--rp-text) !important;
    border-color: var(--rp-border) !important;
}}

.stCaption, [data-testid="stCaptionContainer"] p {{
    color: var(--rp-muted) !important;
}}

/* Заголовок приложения */
.rp-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.95rem;
    background: var(--rp-surface);
    border: 1px solid var(--rp-border);
    border-radius: 10px;
    box-shadow: var(--rp-shadow);
}}

.rp-brand-title {{
    font-size: 1.18rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--rp-text);
    margin: 0;
}}

.rp-brand-sub {{
    font-size: 0.80rem;
    color: var(--rp-muted);
    margin: 0.12rem 0 0 0;
}}

.rp-mono {{
    font-family: var(--rp-font-mono);
    font-variant-numeric: tabular-nums;
}}

/* KPI-карточки в стиле shadcn Dashboard */
.rp-kpi-card {{
    background: var(--rp-surface);
    border: 1px solid var(--rp-border);
    border-radius: 10px;
    padding: 0.88rem 1.05rem;
    box-shadow: var(--rp-shadow);
    min-height: 106px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}

.rp-kpi-label {{
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--rp-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.28rem;
}}

.rp-kpi-value {{
    font-family: var(--rp-font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.36rem;
    font-weight: 700;
    color: var(--rp-text);
    line-height: 1.25;
}}

.rp-kpi-sub {{
    font-size: 0.78rem;
    color: var(--rp-muted);
    margin-top: 0.35rem;
    font-family: var(--rp-font-mono);
    font-variant-numeric: tabular-nums;
}}

.rp-delta-good {{
    color: var(--rp-delta-good);
    font-weight: 600;
}}

.rp-delta-bad {{
    color: var(--rp-delta-bad);
    font-weight: 600;
}}

/* Бейджи статусов */
.rp-badge {{
    display: inline-flex;
    align-items: center;
    padding: 0.16rem 0.56rem;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
    border: 1px solid transparent;
    line-height: 1.35;
}}

.rp-pill-neutral {{
    display: inline-flex;
    align-items: center;
    padding: 0.18rem 0.62rem;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: var(--rp-pill-bg);
    color: var(--rp-pill-text);
    border: 1px solid var(--rp-border);
    font-family: var(--rp-font-mono);
    font-variant-numeric: tabular-nums;
}}

/* Карточка диагностики */
.rp-diag-card {{
    border-radius: 10px;
    border: 1px solid var(--rp-border);
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.65rem;
    box-shadow: var(--rp-shadow);
}}

.rp-diag-title {{
    font-weight: 650;
    font-size: 0.92rem;
    margin-bottom: 0.35rem;
}}

.rp-diag-body {{
    font-size: 0.85rem;
    color: var(--rp-body-text);
    line-height: 1.48;
    margin-bottom: 0.35rem;
}}

.rp-diag-rec {{
    font-size: 0.83rem;
    color: var(--rp-text);
    line-height: 1.45;
    padding-top: 0.38rem;
    border-top: 1px dashed var(--rp-border-strong);
}}

/* Универсальная карточка */
.rp-card {{
    background: var(--rp-surface);
    border: 1px solid var(--rp-border);
    border-radius: 10px;
    padding: 0.9rem 1.05rem;
    box-shadow: var(--rp-shadow);
    margin-bottom: 0.75rem;
}}

/* Кнопки */
div.stButton > button[kind="primary"] {{
    background-color: var(--rp-accent) !important;
    border-color: var(--rp-accent) !important;
    color: #FFFFFF !important;
    font-weight: 600;
    border-radius: 8px;
}}

div.stButton > button[kind="primary"]:hover {{
    background-color: var(--rp-accent-hover) !important;
    border-color: var(--rp-accent-hover) !important;
}}

div.stButton > button[kind="secondary"],
div.stDownloadButton > button {{
    background-color: var(--rp-surface) !important;
    border: 1px solid var(--rp-border-strong) !important;
    color: var(--rp-text) !important;
    border-radius: 8px;
    font-weight: 500;
}}

div.stButton > button[kind="secondary"]:hover,
div.stDownloadButton > button:hover {{
    border-color: var(--rp-accent) !important;
    color: var(--rp-accent) !important;
    background-color: var(--rp-accent-soft) !important;
}}

/* Компактная кнопка справки st.popover("?") */
div[data-testid="stPopover"] > button {{
    border-radius: 9999px;
    padding: 0.12rem 0.52rem;
    min-height: 1.75rem;
    font-size: 0.78rem;
    font-weight: 700;
    border: 1px solid var(--rp-border-strong) !important;
    color: var(--rp-muted) !important;
    background: var(--rp-surface) !important;
}}

div[data-testid="stPopover"] > button:hover {{
    border-color: var(--rp-accent) !important;
    color: var(--rp-accent) !important;
    background: var(--rp-accent-soft) !important;
}}

/* Вкладки */
div[data-baseweb="tab-list"] {{
    gap: 4px;
    border-bottom: 1px solid var(--rp-border);
}}

button[data-baseweb="tab"] {{
    border-radius: 8px 8px 0 0;
    padding: 0.45rem 0.85rem;
    font-weight: 600;
    font-size: 0.88rem;
    color: var(--rp-muted) !important;
}}

button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--rp-accent) !important;
    border-bottom-color: var(--rp-accent) !important;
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


SHADCN_CSS: str = build_theme_css(theme="dark", accent="cobalt")


def inject_custom_css(theme: str = "dark", accent: str = "cobalt") -> None:
    """Внедряет кастомный CSS в стиле shadcn/ui Scientific Dashboard."""
    st.markdown(build_theme_css(theme=theme, accent=accent), unsafe_allow_html=True)


def severity_badge_html(severity: str, text: str, theme: str = "dark") -> str:
    """Возвращает HTML-бейдж со строгой семантической палитрой."""
    pal = get_severity_palette(severity, theme=theme)
    safe_text = html.escape(text)
    return (
        f'<span class="rp-badge" '
        f'style="background:{pal["bg"]};border-color:{pal["border"]};color:{pal["text"]};">'
        f"{safe_text}</span>"
    )
