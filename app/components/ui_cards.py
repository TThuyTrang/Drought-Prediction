"""Các thành phần giao diện tái sử dụng cho DroughtLens ĐBSCL."""

from __future__ import annotations

import html
import math
import streamlit as st

from app.components.theme import PALETTE, classify_wmo_level


def render_brand_logo(
    size: int = 44,
    with_glass_badge: bool = True,
    light_surface: bool = False,
    inline: bool = True,
) -> str:
    """Vẽ Logo SVG độc quyền DroughtLens ĐBSCL: Giọt nước thủy văn + 3 sóng Mê Kông + nút dữ liệu AI/vệ tinh."""
    px = max(20, int(size))
    grad_id = f"dlDropGrad_{px}_{int(with_glass_badge)}_{int(light_surface)}"
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{px}" height="{px}" viewBox="0 0 64 64" '
        f'fill="none" aria-label="DroughtLens ĐBSCL Logo">'
        f'<defs>'
        f'<linearGradient id="{grad_id}" x1="10" y1="6" x2="54" y2="58" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="#34d399"/>'
        f'<stop offset="52%" stop-color="#2dd4bf"/>'
        f'<stop offset="100%" stop-color="#38bdf8"/>'
        f'</linearGradient>'
        f'</defs>'
        # Hình khối giọt nước thủy văn
        f'<path d="M32 5C32 5 11 26.2 11 40.5C11 52.1 20.4 60 32 60C43.6 60 53 52.1 53 40.5C53 26.2 32 5 32 5Z" '
        f'fill="url(#{grad_id})" stroke="rgba(255,255,255,0.45)" stroke-width="1.6"/>'
        # 3 đường sóng dòng chảy sông Mê Kông
        f'<path d="M16.5 41.5C21 38.2 26.5 38.2 32 41.5C37.5 44.8 43 44.8 47.5 41.5" '
        f'stroke="#ffffff" stroke-width="2.5" stroke-linecap="round" opacity="0.92"/>'
        f'<path d="M18.5 47.8C22.8 45.0 27.6 45.0 32 47.8C36.4 50.6 41.2 50.6 45.5 47.8" '
        f'stroke="#e0f2fe" stroke-width="2.2" stroke-linecap="round" opacity="0.82"/>'
        f'<path d="M23.5 53.6C26.5 52.0 29.3 52.0 32 53.6C34.7 55.2 37.5 55.2 40.5 53.6" '
        f'stroke="#ccfbf1" stroke-width="1.9" stroke-linecap="round" opacity="0.72"/>'
        # Điểm nút dữ liệu vệ tinh / AI kết nối
        f'<path d="M26 28.5L32 21.5L39.5 27.5" stroke="#ffffff" stroke-width="1.5" stroke-linecap="round" opacity="0.85"/>'
        f'<circle cx="32" cy="21.5" r="3.1" fill="#ffffff"/>'
        f'<circle cx="25.8" cy="28.8" r="2.3" fill="#ecfdf5"/>'
        f'<circle cx="39.5" cy="27.5" r="2.5" fill="#e0f2fe"/>'
        f'</svg>'
    )
    if with_glass_badge:
        cls = "dl-logo-glass-light" if light_surface else "dl-logo-glass"
        markup = f'<span class="{cls}">{svg}</span>'
    else:
        markup = svg
    if not inline:
        st.markdown(markup, unsafe_allow_html=True)
    return markup


def render_page_header(
    title: str,
    subtitle: str = "",
    badge_text: str | None = None,
) -> None:
    """Hiển thị tiêu đề trang chuẩn với thẻ nhấn mạnh xanh thủy văn và logo SVG nhỏ."""
    safe_title = html.escape(str(title))
    safe_subtitle = html.escape(str(subtitle)) if subtitle else ""
    mini_logo = render_brand_logo(size=18, with_glass_badge=False, inline=True)
    badge_html = (
        f'<span class="dl-header-badge">{mini_logo} {html.escape(str(badge_text))}</span>'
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
    """Hiển thị thẻ KPI nổi nền trắng với viền màu nhấn phía trên (3.5px) và watermark mờ tinh tế."""
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    bg_style = f"background-color: {bg_tint};" if bg_tint else ""
    border_style = f"border-top: 3.5px solid {accent_color};"

    delta_html = ""
    if delta is not None and str(delta).strip() != "":
        delta_str = str(delta).strip()
        safe_delta = html.escape(delta_str)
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

    watermark_svg = (
        f'<svg class="dl-kpi-watermark" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">'
        f'<path d="M24 4C24 4 8 20.5 8 31C8 39.8 15.2 46 24 46C32.8 46 40 39.8 40 31C40 20.5 24 4 24 4Z" '
        f'fill="{accent_color}"/>'
        f'<path d="M14 33C17.5 30.5 21 30.5 24 33C27 35.5 30.5 35.5 34 33" '
        f'stroke="#ffffff" stroke-width="2.2" stroke-linecap="round"/>'
        f'</svg>'
    )

    markup = f"""
    <div class="dl-kpi-card" style="{border_style} {bg_style}">
        {watermark_svg}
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


def render_news_card(
    title: str,
    source: str,
    published: str,
    summary: str,
    link: str,
    image_url: str,
    fallback_image_url: str = "",
) -> None:
    """Hiển thị thẻ tin tức chuẩn báo chí có ảnh thumbnail (165px) kèm fallback chống vỡ ảnh."""
    safe_title = html.escape(str(title))
    safe_source = html.escape(str(source))
    safe_pub = html.escape(str(published))
    safe_summary = html.escape(str(summary))
    safe_link = html.escape(str(link), quote=True)
    safe_img = html.escape(str(image_url or fallback_image_url), quote=True)
    safe_fb = html.escape(str(fallback_image_url or image_url), quote=True)
    onerror_attr = f"this.onerror=null;this.src='{safe_fb}';" if safe_fb else ""

    markup = f"""
    <div class="dl-news-card">
        <div class="dl-news-thumb-wrap">
            <img class="dl-news-thumb" src="{safe_img}" alt="{safe_title}" loading="lazy" onerror="{onerror_attr}" />
        </div>
        <div class="dl-news-body">
            <div>
                <div class="dl-news-meta">{safe_source} · {safe_pub}</div>
                <div class="dl-news-title">{safe_title}</div>
                <p class="dl-news-summary">{safe_summary}</p>
            </div>
            <div>
                <a class="dl-news-link" href="{safe_link}" target="_blank" rel="noopener noreferrer">
                    Đọc chi tiết →
                </a>
            </div>
        </div>
    </div>
    """
    st.markdown(markup, unsafe_allow_html=True)


def build_zalo_alert_plain_text(
    farmer_name: str,
    province: str,
    zone_label: str,
    farming_type: str,
    period_text: str,
    spei_3m: float | None,
    temp_c: float | None,
    precip_mm: float | None,
    tide_phase: str,
    tide_advice: str,
    actions: list[str],
    channel: str = "Zalo",
    sent_time_str: str = "",
    is_emergency_scenario: bool = False,
) -> str:
    """Tạo nội dung văn bản thuần (.txt) của bản tin cảnh báo Zalo OA / SMS để sao chép hoặc tải về."""
    wmo = classify_wmo_level(spei_3m)
    spei_txt = f"{spei_3m:+.2f}" if spei_3m is not None else "Chưa có dữ liệu"
    temp_txt = f"{temp_c:.1f}°C" if temp_c is not None else "N/A"
    rain_txt = f"{precip_mm:.1f} mm" if precip_mm is not None else "N/A"
    top_actions = actions[:3] if actions else ["Tiếp tục theo dõi bản tin khí tượng thủy văn địa phương."]

    header_line = (
        "[CẢNH BÁO ĐỎ — KỊCH BẢN HẠN MẶN KHẨN CẤP 03/2020]"
        if is_emergency_scenario
        else "[BẢN TIN CẢNH BÁO SỚM HẠN HÁN — DROUGHTLENS ĐBSCL]"
    )
    lines = [
        header_line,
        f"Kênh mô phỏng: {channel} OA / SMS | Thời gian: {sent_time_str}",
        "-" * 56,
        f"Kính gửi bà con: {farmer_name}",
        f"Khu vực: Tỉnh {province} ({zone_label}) | Mô hình: {farming_type}",
        f"Kỳ dữ liệu: {period_text}",
        f"Mức cảnh báo WMO: {wmo['code']} - {wmo['label']} (SPEI-3m: {spei_txt})",
        f"Thời tiết: Nhiệt độ {temp_txt} | Lượng mưa {rain_txt}",
        f"Con nước Âm lịch: {tide_phase} — {tide_advice}",
        "",
        "VIỆC CẦN LÀM NGAY:",
    ]
    for idx, act in enumerate(top_actions, start=1):
        lines.append(f"  {idx}. {act}")
    lines.extend(
        [
            "",
            "---",
            "Tin nhắn tự động (Mô phỏng Zalo OA — DroughtLens ĐBSCL).",
        ]
    )
    return "\n".join(lines)


def render_zalo_oa_preview_card(
    farmer_name: str,
    province: str,
    zone_label: str,
    farming_type: str,
    period_text: str,
    spei_3m: float | None,
    temp_c: float | None,
    precip_mm: float | None,
    tide_phase: str,
    tide_advice: str,
    actions: list[str],
    channel: str = "Zalo",
    sent_time_str: str = "",
    is_emergency_scenario: bool = False,
) -> None:
    """Hiển thị thẻ giao diện mô phỏng tin nhắn Zalo OA (DroughtLens ĐBSCL Bot)."""
    wmo = classify_wmo_level(spei_3m)
    wmo_badge = render_wmo_badge(spei_3m, show_value=True, inline=True)
    spei_txt = f"{spei_3m:+.2f}" if spei_3m is not None else "Chưa có DL"
    temp_txt = f"{temp_c:.1f}°C" if temp_c is not None else "N/A"
    rain_txt = f"{precip_mm:.1f} mm" if precip_mm is not None else "N/A"
    top_actions = actions[:3] if actions else ["Tiếp tục theo dõi bản tin khí tượng thủy văn địa phương."]
    actions_html = "".join(f"<li>{html.escape(a)}</li>" for a in top_actions)

    emergency_html = ""
    if is_emergency_scenario or wmo["code"] in ("D3", "D4"):
        banner_txt = (
            "🚨 CẢNH BÁO ĐỎ — KỊCH BẢN HẠN MẶN KHẨN CẤP (03/2020)"
            if is_emergency_scenario
            else f"🚨 CẢNH BÁO MỨC CAO ({wmo['code']} · {wmo['label'].upper()})"
        )
        emergency_html = f'<div class="dl-zalo-emergency-banner">{html.escape(banner_txt)}</div>'

    border_accent = "#dc2626" if (is_emergency_scenario or wmo["code"] in ("D3", "D4")) else wmo["dot"]

    oa_logo = render_brand_logo(size=24, with_glass_badge=False, inline=True)

    markup = f"""
    <div class="dl-zalo-card">
        <div class="dl-zalo-header">
            <div class="dl-zalo-oa-name">
                {oa_logo}
                <span>DroughtLens ĐBSCL · Cảnh báo Sớm</span>
                <span class="dl-zalo-oa-badge">Tin nhắn tự động (Mô phỏng {html.escape(channel)} OA)</span>
            </div>
            <div style="font-size:12px; color:rgba(255,255,255,0.92); font-weight:600;">
                {html.escape(sent_time_str)}
            </div>
        </div>
        <div class="dl-zalo-body">
            <div class="dl-zalo-bubble" style="border-left:4px solid {border_accent};">
                {emergency_html}
                <div style="margin-bottom:0.3rem;">
                    Kính gửi bà con: <b>{html.escape(farmer_name)}</b>
                </div>
                <div style="font-size:13.5px; color:#334155; margin-bottom:0.45rem;">
                    📍 <b>Tỉnh {html.escape(province)}</b> ({html.escape(zone_label)}) ·
                    🌾 Mô hình: <b>{html.escape(farming_type)}</b> ·
                    🗓️ {html.escape(period_text)}
                </div>
                <div style="margin:0.35rem 0 0.45rem 0;">
                    {wmo_badge}
                </div>
                <div class="dl-zalo-meta-row">
                    <span><b>SPEI-3m:</b> {html.escape(spei_txt)}</span>
                    <span>|</span>
                    <span><b>Nhiệt độ:</b> {html.escape(temp_txt)}</span>
                    <span>|</span>
                    <span><b>Lượng mưa:</b> {html.escape(rain_txt)}</span>
                </div>
                <div style="font-size:13.5px; color:#0c4a6e; background:#f0f9ff; border-radius:8px; padding:0.48rem 0.68rem; margin-bottom:0.55rem;">
                    🌊 <b>Con nước Âm lịch ({html.escape(tide_phase)}):</b> {html.escape(tide_advice)}
                </div>
                <div style="font-size:13.5px; font-weight:700; color:#0f172a; margin-bottom:0.2rem;">
                    ✅ Việc cần làm ngay:
                </div>
                <ul class="dl-zalo-list">{actions_html}</ul>
            </div>
        </div>
    </div>
    """
    st.markdown(markup, unsafe_allow_html=True)
