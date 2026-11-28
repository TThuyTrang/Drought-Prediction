"""Hệ thống chủ đề giao diện (Theme & CSS) cho ứng dụng DroughtLens ĐBSCL."""

from __future__ import annotations

import math
import streamlit as st

# Bảng màu khí tượng – thủy văn dịu mắt, hiện đại
PALETTE: dict[str, str] = {
    "bg_page": "#f8fafc",
    "bg_card": "#ffffff",
    "bg_sidebar": "#f1f5f9",
    "primary": "#0284c7",         # Xanh ngọc thủy văn
    "primary_dark": "#0369a1",
    "primary_soft": "#e0f2fe",    # Xanh pastel nhấn mạnh
    "primary_border": "#bae6fd",
    "accent_pink": "#fff0f5",     # Hồng phấn dịu cho thẻ cảnh báo/nhấn mạnh
    "accent_pink_border": "#fbcfe8",
    "accent_pink_text": "#9d174d",
    "teal": "#0d9488",
    "teal_soft": "#ccfbf1",
    "text_primary": "#0f172a",
    "text_secondary": "#475569",
    "text_muted": "#64748b",
    "border_soft": "#e2e8f0",
    "shadow": "rgba(15, 23, 42, 0.05)",
}

# 5 cấp độ hạn chuẩn WMO theo chỉ số SPEI-3
WMO_LEVELS: list[dict[str, str | float]] = [
    {
        "code": "D0",
        "label": "Bình thường / Ẩm",
        "short_label": "Bình thường",
        "range_text": "SPEI > -0.5",
        "color": "#15803d",
        "bg": "#dcfce7",
        "border": "#86efac",
        "dot": "#16a34a",
    },
    {
        "code": "D1",
        "label": "Hạn nhẹ",
        "short_label": "Hạn nhẹ",
        "range_text": "-1.0 < SPEI ≤ -0.5",
        "color": "#a16207",
        "bg": "#fef9c3",
        "border": "#fde047",
        "dot": "#eab308",
    },
    {
        "code": "D2",
        "label": "Hạn vừa",
        "short_label": "Hạn vừa",
        "range_text": "-1.5 < SPEI ≤ -1.0",
        "color": "#c2410c",
        "bg": "#ffedd5",
        "border": "#fdba74",
        "dot": "#f97316",
    },
    {
        "code": "D3",
        "label": "Hạn nặng",
        "short_label": "Hạn nặng",
        "range_text": "-2.0 < SPEI ≤ -1.5",
        "color": "#b91c1c",
        "bg": "#fee2e2",
        "border": "#fca5a5",
        "dot": "#dc2626",
    },
    {
        "code": "D4",
        "label": "Hạn cực đoan",
        "short_label": "Hạn cực đoan",
        "range_text": "SPEI ≤ -2.0",
        "color": "#881337",
        "bg": "#ffe4e6",
        "border": "#fda4af",
        "dot": "#9f1239",
    },
]


def classify_wmo_level(spei_value: float | None) -> dict[str, str]:
    """Phân loại giá trị SPEI-3 theo 5 cấp độ chuẩn WMO (D0–D4)."""
    if spei_value is None:
        return {
            "code": "N/A",
            "label": "Chưa có dữ liệu",
            "short_label": "N/A",
            "range_text": "—",
            "color": "#475569",
            "bg": "#f1f5f9",
            "border": "#cbd5e1",
            "dot": "#94a3b8",
        }
    try:
        val = float(spei_value)
    except (TypeError, ValueError):
        return classify_wmo_level(None)

    if math.isnan(val) or math.isinf(val):
        return classify_wmo_level(None)

    if val > -0.5:
        idx = 0
    elif val > -1.0:
        idx = 1
    elif val > -1.5:
        idx = 2
    elif val > -2.0:
        idx = 3
    else:
        idx = 4
    return {k: str(v) for k, v in WMO_LEVELS[idx].items()}


def inject_custom_css() -> None:
    """Tiêm hệ thống CSS tùy chỉnh toàn cục cho giao diện DroughtLens ĐBSCL."""
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

    :root {{
        --dl-bg-page: {PALETTE["bg_page"]};
        --dl-bg-card: {PALETTE["bg_card"]};
        --dl-bg-sidebar: {PALETTE["bg_sidebar"]};
        --dl-primary: {PALETTE["primary"]};
        --dl-primary-dark: {PALETTE["primary_dark"]};
        --dl-primary-soft: {PALETTE["primary_soft"]};
        --dl-primary-border: {PALETTE["primary_border"]};
        --dl-pink-soft: {PALETTE["accent_pink"]};
        --dl-pink-border: {PALETTE["accent_pink_border"]};
        --dl-pink-text: {PALETTE["accent_pink_text"]};
        --dl-text-primary: {PALETTE["text_primary"]};
        --dl-text-secondary: {PALETTE["text_secondary"]};
        --dl-text-muted: {PALETTE["text_muted"]};
        --dl-border: rgba(15, 118, 110, 0.12);
    }}

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: var(--dl-text-primary);
        font-size: 15px;
        line-height: 1.56;
    }}

    h1, h2, h3, .dl-header-title, .dl-topbar-logo, .dl-kpi-value, .dl-hero-temp, .dl-news-title, .dl-prov-tile-name {{
        font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    /* Chuẩn hóa nhịp điệu văn bản, nút bấm và hiệu ứng tương tác mượt mà */
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {{
        font-size: 15px;
        line-height: 1.58;
    }}

    .stButton > button,
    .stFormSubmitButton > button,
    .stDownloadButton > button {{
        min-height: 42px;
        padding: 0.48rem 0.98rem;
        border-radius: 10px;
        font-family: 'Inter', sans-serif;
        font-size: 14.5px;
        font-weight: 600;
        line-height: 1.35;
        white-space: normal;
        word-break: break-word;
        transition: all 0.2s cubic-bezier(0.22, 1, 0.36, 1);
    }}

    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #0f766e 0%, #0284c7 100%);
        border: 1px solid rgba(15, 118, 110, 0.25);
        color: #ffffff;
        box-shadow: 0 4px 12px rgba(15, 118, 110, 0.22);
    }}

    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primary"]:hover {{
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(15, 118, 110, 0.30);
        filter: brightness(1.04);
    }}

    .stButton > button[kind="secondary"]:hover,
    .stDownloadButton > button:hover {{
        transform: translateY(-1px);
        border-color: rgba(15, 118, 110, 0.35);
        background-color: #f0fdfa;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06);
    }}

    /* Nền ứng dụng trang nhã: chuyển sắc xanh mây trời – xanh sông nước – kem nhạt + vân chấm mảnh */
    .stApp,
    [data-testid="stAppViewContainer"] {{
        background-color: #f4f9fb;
        background-image:
            radial-gradient(rgba(14, 116, 144, 0.055) 1px, transparent 1px),
            linear-gradient(155deg, #edf7fc 0%, #f3fbf7 48%, #fdfbf5 100%);
        background-size: 24px 24px, 100% 100%;
        background-attachment: fixed;
    }}

    [data-testid="stHeader"] {{
        background: rgba(244, 249, 251, 0.82);
        backdrop-filter: blur(8px);
        border-bottom: 1px solid rgba(203, 213, 225, 0.55);
    }}

    .main .block-container {{
        padding-top: 1.1rem;
        padding-bottom: 2.75rem;
        max-width: 1380px;
    }}

    /* Các khối container/card có viền dùng nền trắng sáng nổi tinh tế, tương phản cao */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: rgba(255, 255, 255, 0.96);
        border: 1px solid rgba(15, 118, 110, 0.12) !important;
        border-radius: 16px !important;
        box-shadow: 0 4px 20px -2px rgba(15, 23, 42, 0.06);
    }}

    /* Thanh trên cùng (Modern Glass & Deep Gradient Header) */
    .dl-topbar-banner {{
        background: linear-gradient(135deg, #064e3b 0%, #0f766e 52%, #0369a1 100%);
        color: #ffffff;
        border-radius: 18px;
        border: 1px solid rgba(255, 255, 255, 0.14);
        padding: 1.05rem 1.45rem;
        margin-bottom: 0.78rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.85rem;
        box-shadow: 0 12px 28px -6px rgba(6, 78, 59, 0.28);
    }}

    .dl-topbar-brand-wrap {{
        display: flex;
        align-items: center;
        gap: 0.88rem;
    }}

    .dl-logo-glass {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 7px;
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.28);
        box-shadow: 0 4px 14px rgba(6, 78, 59, 0.22);
        flex-shrink: 0;
    }}

    .dl-logo-glass-light {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 8px;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.92) 0%, rgba(3, 105, 161, 0.92) 100%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        box-shadow: 0 6px 18px rgba(15, 118, 110, 0.22);
        flex-shrink: 0;
    }}

    .dl-topbar-logo {{
        font-size: 21px;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
        line-height: 1.2;
    }}

    .dl-topbar-tagline {{
        font-size: 13.5px;
        color: rgba(240, 253, 250, 0.9);
        margin-top: 0.16rem;
    }}

    .dl-topbar-meta {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.48rem;
    }}

    .dl-topbar-chip {{
        display: inline-flex;
        align-items: center;
        gap: 0.32rem;
        padding: 0.28rem 0.76rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.26);
        color: #ffffff;
        font-size: 12.5px;
        font-weight: 600;
        white-space: nowrap;
    }}

    /* Sidebar mềm mại */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #ffffff 0%, #f0f9ff 65%, #f8fafc 100%);
        border-right: 1px solid var(--dl-border);
    }}

    [data-testid="stSidebar"] .stButton > button {{
        border-radius: 10px;
        font-weight: 500;
        transition: all 0.18s ease;
    }}

    /* Header trang */
    .dl-page-header {{
        background: linear-gradient(135deg, #ffffff 0%, #f0f9ff 72%, #fff0f5 100%);
        border: 1px solid var(--dl-border);
        border-left: 5px solid var(--dl-primary);
        border-radius: 16px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.35rem;
        box-shadow: 0 4px 16px rgba(2, 132, 199, 0.05);
    }}

    .dl-header-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 0.35rem;
    }}

    .dl-header-title {{
        margin: 0;
        font-size: 27px;
        font-weight: 700;
        color: var(--dl-text-primary);
        letter-spacing: -0.015em;
        line-height: 1.28;
    }}

    .dl-header-subtitle {{
        margin: 0.35rem 0 0 0;
        font-size: 15px;
        color: var(--dl-text-secondary);
        line-height: 1.55;
    }}

    .dl-header-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.3rem 0.78rem;
        border-radius: 999px;
        background-color: var(--dl-primary-soft);
        border: 1px solid var(--dl-primary-border);
        color: var(--dl-primary-dark);
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.01em;
        white-space: nowrap;
    }}

    /* Thẻ KPI nổi hiện đại với dải màu trên và watermark góc */
    .dl-kpi-card {{
        position: relative;
        overflow: hidden;
        background-color: rgba(255, 255, 255, 0.96);
        border: 1px solid rgba(15, 118, 110, 0.12);
        border-radius: 15px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 4px 20px -2px rgba(15, 23, 42, 0.06);
        transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease;
        height: 100%;
    }}

    .dl-kpi-card:hover {{
        transform: translateY(-3px);
        box-shadow: 0 12px 26px -4px rgba(15, 118, 110, 0.14);
    }}

    .dl-kpi-watermark {{
        position: absolute;
        right: 10px;
        bottom: 6px;
        width: 48px;
        height: 48px;
        opacity: 0.085;
        pointer-events: none;
    }}

    .dl-kpi-label {{
        font-size: 12.5px;
        font-weight: 600;
        color: var(--dl-text-muted);
        text-transform: uppercase;
        letter-spacing: 0.035em;
        margin-bottom: 0.42rem;
    }}

    .dl-kpi-value {{
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
        font-size: 27px;
        font-weight: 800;
        color: var(--dl-text-primary);
        line-height: 1.2;
        margin-bottom: 0.35rem;
    }}

    .dl-kpi-meta {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.25rem;
    }}

    .dl-kpi-delta {{
        display: inline-flex;
        align-items: center;
        padding: 0.16rem 0.52rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background-color: var(--dl-primary-soft);
        color: var(--dl-primary-dark);
    }}

    .dl-kpi-help {{
        font-size: 0.78rem;
        color: var(--dl-text-muted);
        line-height: 1.4;
    }}

    /* Nhãn 5 cấp độ hạn WMO */
    .dl-wmo-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        padding: 0.26rem 0.72rem;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 600;
        line-height: 1.25;
        white-space: nowrap;
        border: 1px solid transparent;
    }}

    .dl-wmo-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
    }}

    .dl-wmo-val {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        opacity: 0.9;
        margin-left: 0.15rem;
    }}

    /* Thẻ nhấn mạnh pastel (Xanh / Hồng phấn) */
    .dl-callout {{
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
        border: 1px solid var(--dl-border);
    }}

    .dl-callout-blue {{
        background-color: var(--dl-primary-soft);
        border-color: var(--dl-primary-border);
        color: #0c4a6e;
    }}

    .dl-callout-pink {{
        background-color: var(--dl-pink-soft);
        border-color: var(--dl-pink-border);
        color: var(--dl-pink-text);
    }}

    .dl-callout-neutral {{
        background-color: #ffffff;
        border-color: var(--dl-border);
        color: var(--dl-text-primary);
    }}

    .dl-callout-title {{
        font-weight: 700;
        font-size: 0.92rem;
        margin-bottom: 0.3rem;
    }}

    .dl-callout-body {{
        font-size: 0.86rem;
        line-height: 1.55;
        margin: 0;
    }}

    /* Thẻ thương hiệu & người dùng trên Sidebar */
    .dl-brand-box {{
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
        color: #ffffff;
        border-radius: 14px;
        padding: 1rem 1.05rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 6px 16px rgba(2, 132, 199, 0.22);
    }}

    .dl-brand-title {{
        font-size: 1.12rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.01em;
    }}

    .dl-brand-sub {{
        font-size: 0.76rem;
        opacity: 0.9;
        margin: 0.2rem 0 0 0;
        line-height: 1.35;
    }}

    .dl-user-card {{
        background-color: #ffffff;
        border: 1px solid var(--dl-border);
        border-radius: 12px;
        padding: 0.82rem 0.92rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}

    .dl-user-name {{
        font-size: 0.90rem;
        font-weight: 700;
        color: var(--dl-text-primary);
        margin: 0 0 0.15rem 0;
    }}

    .dl-user-org {{
        font-size: 0.76rem;
        color: var(--dl-text-muted);
        margin: 0 0 0.45rem 0;
    }}

    .dl-role-pill {{
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
    }}

    .dl-section-label {{
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--dl-text-muted);
        margin: 0.75rem 0 0.4rem 0;
    }}

    /* Thanh cảnh báo hạn nặng / cực đoan động */
    .dl-alert-banner {{
        background: linear-gradient(135deg, #fff0f5 0%, #fef2f2 100%);
        border: 1px solid #fecaca;
        border-left: 5px solid #dc2626;
        border-radius: 14px;
        padding: 0.9rem 1.15rem;
        margin: 0.85rem 0 1.05rem 0;
        box-shadow: 0 4px 14px rgba(220, 38, 38, 0.07);
    }}

    .dl-alert-title {{
        font-size: 0.93rem;
        font-weight: 700;
        color: #991b1b;
        margin-bottom: 0.25rem;
    }}

    .dl-alert-body {{
        font-size: 0.85rem;
        color: #7f1d1d;
        line-height: 1.5;
        margin: 0;
    }}

    /* Thẻ hồ sơ khí tượng tỉnh & lưới 2x2 chỉ số */
    .dl-profile-card {{
        background: #ffffff;
        border: 1px solid var(--dl-border);
        border-top: 3px solid var(--dl-primary);
        border-radius: 14px;
        padding: 0.95rem 1.05rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 10px {PALETTE["shadow"]};
    }}

    .dl-profile-head {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.65rem;
    }}

    .dl-profile-name {{
        font-size: 1.08rem;
        font-weight: 700;
        color: var(--dl-text-primary);
        margin: 0;
    }}

    .dl-zone-pill {{
        display: inline-flex;
        align-items: center;
        padding: 0.18rem 0.58rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
    }}

    .dl-mini-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.5rem;
        margin-top: 0.55rem;
    }}

    .dl-mini-stat {{
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.52rem 0.68rem;
    }}

    .dl-mini-stat-label {{
        font-size: 0.71rem;
        font-weight: 600;
        color: var(--dl-text-muted);
        text-transform: uppercase;
        letter-spacing: 0.02em;
    }}

    .dl-mini-stat-val {{
        font-size: 0.98rem;
        font-weight: 700;
        color: var(--dl-text-primary);
        margin-top: 0.12rem;
    }}

    /* Cải thiện bảng & nút */
    [data-testid="stDataFrame"] {{
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid var(--dl-border);
    }}

    /* Khối Hero Trang chủ & Thẻ Khuyến nghị Nông dân */
    .dl-hero-box {{
        background: linear-gradient(135deg, #0c4a6e 0%, #0369a1 58%, #0d9488 100%);
        color: #ffffff;
        border-radius: 18px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.35rem;
        box-shadow: 0 10px 26px rgba(3, 105, 161, 0.16);
    }}

    .dl-hero-eyebrow {{
        display: inline-block;
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        font-size: 12.5px;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-bottom: 0.65rem;
    }}

    .dl-hero-title {{
        margin: 0 0 0.5rem 0;
        font-size: 28px;
        font-weight: 700;
        line-height: 1.26;
        color: #ffffff;
    }}

    .dl-hero-desc {{
        margin: 0;
        font-size: 15px;
        line-height: 1.6;
        color: rgba(241, 245, 249, 0.95);
        max-width: 920px;
    }}

    .dl-farmer-box {{
        background: #ffffff;
        border: 1px solid var(--dl-border);
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.85rem;
    }}

    .dl-farmer-step {{
        font-size: 13px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        color: var(--dl-primary-dark);
        margin-bottom: 0.35rem;
    }}

    .dl-action-list {{
        margin: 0.35rem 0 0 0;
        padding-left: 1.2rem;
    }}

    .dl-action-list li {{
        font-size: 15px;
        line-height: 1.58;
        color: var(--dl-text-primary);
        margin-bottom: 0.42rem;
    }}

    /* Phong cách Cổng Thời tiết Việt Nam (Modern Weather Dashboard) */
    .dl-top-brand-title {{
        margin: 0;
        font-size: 21px;
        font-weight: 800;
        letter-spacing: -0.015em;
        color: #0369a1;
        line-height: 1.2;
    }}

    .dl-top-brand-sub {{
        margin: 0.18rem 0 0 0;
        font-size: 13px;
        color: var(--dl-text-secondary);
        line-height: 1.4;
    }}

    .dl-hero-temp-row {{
        display: flex;
        align-items: center;
        gap: 0.9rem;
        margin: 0.65rem 0 0.75rem 0;
    }}

    .dl-hero-icon {{
        font-size: 46px;
        line-height: 1;
    }}

    .dl-hero-temp {{
        font-size: 42px;
        font-weight: 800;
        color: var(--dl-text-primary);
        line-height: 1.05;
        letter-spacing: -0.02em;
    }}

    .dl-weather-stat-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.55rem;
        margin: 0.7rem 0 0.85rem 0;
    }}

    .dl-weather-stat {{
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.58rem 0.72rem;
    }}

    .dl-weather-stat-label {{
        font-size: 12px;
        font-weight: 600;
        color: var(--dl-text-muted);
        text-transform: uppercase;
        letter-spacing: 0.02em;
    }}

    .dl-weather-stat-val {{
        font-size: 17px;
        font-weight: 700;
        color: var(--dl-text-primary);
        margin-top: 0.15rem;
    }}

    .dl-do-card {{
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 4px solid #16a34a;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
    }}

    .dl-avoid-card {{
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #d97706;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
    }}

    .dl-climate-box {{
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #0284c7;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-top: 0.55rem;
    }}

    .dl-prov-tile {{
        background: rgba(255, 255, 255, 0.96);
        border: 1px solid rgba(15, 118, 110, 0.12);
        border-radius: 14px;
        padding: 0.82rem 0.92rem;
        margin-bottom: 0.48rem;
        box-shadow: 0 4px 16px -2px rgba(15, 23, 42, 0.055);
        transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease, border-color 0.2s ease;
    }}

    .dl-prov-tile:hover {{
        transform: translateY(-2px);
        box-shadow: 0 10px 22px -4px rgba(15, 118, 110, 0.13);
        border-color: rgba(2, 132, 199, 0.35);
    }}

    .dl-prov-tile-active {{
        background: linear-gradient(180deg, #f0fdfa 0%, #f0f9ff 100%);
        border: 1.5px solid #0284c7;
        box-shadow: 0 6px 18px rgba(2, 132, 199, 0.14);
    }}

    .dl-prov-tile-head {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.4rem;
        margin-bottom: 0.35rem;
    }}

    .dl-prov-tile-name {{
        font-size: 15.5px;
        font-weight: 700;
        color: var(--dl-text-primary);
    }}

    .dl-prov-tile-metrics {{
        display: flex;
        justify-content: space-between;
        font-size: 13.5px;
        color: var(--dl-text-secondary);
        margin: 0.3rem 0 0.45rem 0;
    }}

    /* Thẻ Lịch Vạn Sự & Con nước Mùa vụ ĐBSCL */
    .dl-lunar-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 0.6rem;
        border-bottom: 1px solid #e2e8f0;
        margin-bottom: 0.7rem;
    }}

    .dl-lunar-day-big {{
        font-size: 32px;
        font-weight: 800;
        color: #0369a1;
        line-height: 1.05;
    }}

    .dl-lunar-row {{
        display: flex;
        justify-content: space-between;
        gap: 0.5rem;
        padding: 0.32rem 0;
        font-size: 14.5px;
        border-bottom: 1px dashed #f1f5f9;
    }}

    .dl-tide-box {{
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        margin-top: 0.75rem;
        font-size: 14.5px;
        line-height: 1.55;
    }}

    /* Thẻ Tin tức Thời tiết & Hạn mặn chuẩn báo chí (Lưới 3 cột có ảnh thumbnail) */
    .dl-news-card {{
        background: rgba(255, 255, 255, 0.96);
        border: 1px solid #dbe7ef;
        border-radius: 14px;
        overflow: hidden;
        height: 100%;
        min-height: 368px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        margin-bottom: 0.95rem;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.045);
        transition: box-shadow 0.2s ease, transform 0.2s ease;
    }}

    .dl-news-card:hover {{
        box-shadow: 0 10px 24px rgba(2, 132, 199, 0.11);
    }}

    .dl-news-thumb-wrap {{
        width: 100%;
        height: 165px;
        overflow: hidden;
        background: #e0f2fe;
        flex-shrink: 0;
    }}

    .dl-news-thumb {{
        width: 100%;
        height: 165px;
        object-fit: cover;
        display: block;
        transition: transform 0.28s ease;
    }}

    .dl-news-card:hover .dl-news-thumb {{
        transform: scale(1.03);
    }}

    .dl-news-body {{
        padding: 0.9rem 1.05rem 1rem 1.05rem;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        flex: 1;
    }}

    .dl-news-meta {{
        font-size: 12.5px;
        color: #64748b;
        margin-bottom: 0.35rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}

    .dl-news-title {{
        font-size: 15.5px;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.4;
        margin: 0 0 0.45rem 0;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        min-height: 44px;
    }}

    .dl-news-summary {{
        font-size: 14px;
        line-height: 1.5;
        color: #475569;
        display: -webkit-box;
        -webkit-line-clamp: 3;
        -webkit-box-orient: vertical;
        overflow: hidden;
        margin: 0 0 0.75rem 0;
        min-height: 63px;
    }}

    .dl-news-link {{
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
        font-size: 13.5px;
        font-weight: 700;
        color: #0284c7;
        text-decoration: none;
    }}

    .dl-news-link:hover {{
        color: #0369a1;
        text-decoration: underline;
    }}

    /* Khung xem trước tin nhắn mô phỏng Zalo OA / SMS */
    .dl-zalo-card {{
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid #bfdbfe;
        background: #eef5fc;
        box-shadow: 0 6px 18px rgba(0, 104, 255, 0.09);
        margin-top: 0.65rem;
        margin-bottom: 0.65rem;
    }}

    .dl-zalo-header {{
        background: linear-gradient(135deg, #0068ff 0%, #0284c7 100%);
        color: #ffffff;
        padding: 0.72rem 1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.45rem;
    }}

    .dl-zalo-oa-name {{
        font-size: 14.5px;
        font-weight: 700;
        color: #ffffff;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }}

    .dl-zalo-oa-badge {{
        display: inline-block;
        padding: 0.14rem 0.55rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.2);
        border: 1px solid rgba(255, 255, 255, 0.35);
        font-size: 11.5px;
        font-weight: 600;
        color: #ffffff;
    }}

    .dl-zalo-body {{
        padding: 0.9rem 1rem 0.95rem 1rem;
    }}

    .dl-zalo-bubble {{
        background: #ffffff;
        border: 1px solid #dbeafe;
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        font-size: 14.5px;
        line-height: 1.56;
        color: #0f172a;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}

    .dl-zalo-emergency-banner {{
        background: #fef2f2;
        border: 1px solid #fecaca;
        color: #991b1b;
        border-radius: 8px;
        padding: 0.45rem 0.72rem;
        font-size: 13.5px;
        font-weight: 700;
        margin-bottom: 0.55rem;
    }}

    .dl-zalo-list {{
        margin: 0.35rem 0 0.4rem 0;
        padding-left: 1.15rem;
    }}

    .dl-zalo-list li {{
        font-size: 14px;
        line-height: 1.5;
        margin-bottom: 0.28rem;
        color: #1e293b;
    }}

    .dl-zalo-meta-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.48rem 0.7rem;
        margin: 0.5rem 0;
        font-size: 13.5px;
        color: #334155;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.4rem;
    }}

    .stTabs [data-baseweb="tab"] {{
        border-radius: 10px 10px 0 0;
        padding: 0.5rem 1rem;
        font-weight: 600;
    }}

    #MainMenu {{ visibility: hidden; }}
    footer {{ visibility: hidden; }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
