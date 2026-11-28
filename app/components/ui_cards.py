"""Các thành phần giao diện tái sử dụng cho DroughtLens ĐBSCL."""

from __future__ import annotations

import html
import math
import streamlit as st

from app.components.theme import PALETTE, classify_wmo_level


def render_page_header(
    title: str,
    subtitle: str = "",
    badge_text: str | None = None,
) -> None:
    """Hiển thị tiêu đề trang chuẩn với thẻ nhấn mạnh xanh thủy văn."""
    safe_title = html.escape(str(title))
    safe_subtitle = html.escape(str(subtitle)) if subtitle else ""
    badge_html = (
        f'<span class="dl-header-badge">💧 {html.escape(str(badge_text))}</span>'
        if badge_text
        else ""
    )
    subtitle_html = (
        f'<p class="dl-header-subtitle">{safe_subtitle}</p>' if safe_subtitle else ""
    )

    markup = f"""
    <div class="dl-page-header">
        <div class="dl-header-top">
            <h1 class="dl-header-title">{safe_title}</h1>
            {badge_html}
        </div>
        {subtitle_html}
    </div>
    """
    st.markdown(markup, unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str | int | float,
    delta: str | None = None,
    help_text: str | None = None,
    accent_color: str = PALETTE["primary"],
    bg_tint: str | None = None,
) -> None:
    """Hiển thị thẻ KPI nền trắng (hoặc màu pastel dịu) với viền mềm và chỉ số biến động."""
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    bg_style = f"background-color: {bg_tint};" if bg_tint else ""
    border_style = f"border-top: 3px solid {accent_color};"

    delta_html = ""
    if delta is not None and str(delta).strip() != "":
        delta_str = str(delta).strip()
        safe_delta = html.escape(delta_str)
        # Màu nền nhẹ cho delta dựa trên ngữ cảnh dấu
        if delta_str.startswith("-") or "cảnh báo" in delta_str.lower() or "hạn" in delta_str.lower():
            d_bg, d_fg = PALETTE["accent_pink"], PALETTE["accent_pink_text"]
        elif delta_str.startswith("+") or "tốt" in delta_str.lower() or "ổn định" in delta_str.lower():
            d_bg, d_fg = PALETTE["primary_soft"], PALETTE["primary_dark"]
        else:
            d_bg, d_fg = "#f1f5f9", PALETTE["text_secondary"]
        delta_html = (
            f'<span class="dl-kpi-delta" style="background-color:{d_bg}; color:{d_fg};">'
            f"{safe_delta}</span>"
        )

    help_html = (
        f'<span class="dl-kpi-help">{html.escape(str(help_text))}</span>'
        if help_text
        else ""
    )
    meta_html = (
        f'<div class="dl-kpi-meta">{delta_html}{help_html}</div>'
        if (delta_html or help_html)
        else ""
    )

    markup = f"""
    <div class="dl-kpi-card" style="{border_style} {bg_style}">
        <div class="dl-kpi-label">{safe_label}</div>
        <div class="dl-kpi-value">{safe_value}</div>
        {meta_html}
    </div>
    """
    st.markdown(markup, unsafe_allow_html=True)


def render_wmo_badge(
    spei_value: float | None,
    show_value: bool = True,
    inline: bool = False,
) -> str:
    """Hiển thị nhãn màu 5 cấp độ hạn chuẩn WMO (D0–D4) cho giá trị SPEI-3.

    Parameters
    ----------
    spei_value : float | None
        Giá trị chỉ số SPEI-3.
    show_value : bool, default True
        Có hiển thị kèm giá trị số SPEI-3 trong nhãn hay không.
    inline : bool, default False
        Nếu True, chỉ trả về chuỗi HTML để nhúng vào bố cục khác;
        nếu False, tự động render qua ``st.markdown`` và vẫn trả về chuỗi HTML.
    """
    info = classify_wmo_level(spei_value)
    val_html = ""
    if show_value and spei_value is not None:
        try:
            fval = float(spei_value)
            if not (math.isnan(fval) or math.isinf(fval)):
                val_html = f'<span class="dl-wmo-val">({fval:+.2f})</span>'
        except (TypeError, ValueError):
            pass

    badge_html = (
        f'<span class="dl-wmo-badge" '
        f'style="background-color:{info["bg"]}; color:{info["color"]}; '
        f'border-color:{info["border"]};" '
        f'title="Chuẩn WMO {info["code"]}: {info["range_text"]}">'
        f'<span class="dl-wmo-dot" style="background-color:{info["dot"]};"></span>'
        f'{html.escape(info["code"])} · {html.escape(info["label"])}'
        f"{val_html}</span>"
    )
    if not inline:
        st.markdown(badge_html, unsafe_allow_html=True)
    return badge_html


def render_callout_card(
    title: str,
    body: str,
    variant: str = "blue",
) -> None:
    """Hiển thị thẻ thông tin nhấn mạnh với nền pastel xanh (`blue`), hồng phấn (`pink`), hoặc trắng (`neutral`)."""
    variant_class = {
        "blue": "dl-callout-blue",
        "pink": "dl-callout-pink",
        "neutral": "dl-callout-neutral",
    }.get(variant, "dl-callout-blue")

    markup = f"""
    <div class="dl-callout {variant_class}">
        <div class="dl-callout-title">{html.escape(str(title))}</div>
        <p class="dl-callout-body">{html.escape(str(body))}</p>
    </div>
    """
    st.markdown(markup, unsafe_allow_html=True)


def get_wmo_status_icon(spei_value: float | None) -> str:
    """Trả về biểu tượng thời tiết/hạn hán trực quan theo cấp độ WMO."""
    code = classify_wmo_level(spei_value)["code"]
    return {
        "D0": "🌤️",
        "D1": "⛅",
        "D2": "☀️",
        "D3": "🌡️",
        "D4": "🔥",
    }.get(code, "❔")


def render_data_source_badge(
    label: str,
    is_historical: bool = False,
    inline: bool = True,
) -> str:
    """Hiển thị nhãn phân biệt nguồn dữ liệu (Tái phân tích ERA5-Land vs Dữ liệu lịch sử)."""
    if is_historical:
        bg, fg, bd = "#fef9c3", "#854d0e", "#fde047"
    else:
        bg, fg, bd = "#e0f2fe", "#0369a1", "#bae6fd"
    badge = (
        f'<span style="display:inline-flex; align-items:center; gap:0.35rem; '
        f'padding:0.18rem 0.62rem; border-radius:999px; font-size:12.5px; font-weight:600; '
        f'background:{bg}; color:{fg}; border:1px solid {bd};">'
        f'{html.escape(label)}</span>'
    )
    if not inline:
        st.markdown(badge, unsafe_allow_html=True)
    return badge
