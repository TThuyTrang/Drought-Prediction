"""Trang 1: Tổng quan & Bản đồ Giám sát Hạn hán ĐBSCL (Trung tâm Điều hành GIS)."""

from __future__ import annotations

import html
import importlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components.theme import PALETTE, classify_wmo_level
from app.components.ui_cards import (
    render_kpi_card,
    render_page_header,
    render_wmo_badge,
)
from drought_prediction.analytics import recommendations as _rec_mod
from drought_prediction.spatial.spatial_mapping import load_mekong_delta_boundaries

if not hasattr(_rec_mod, "get_structured_recommendations"):
    _rec_mod = importlib.reload(_rec_mod)

COASTAL_PROVINCES = _rec_mod.COASTAL_PROVINCES
get_structured_recommendations = _rec_mod.get_structured_recommendations

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLD_PARQUET_PATH = PROJECT_ROOT / "data" / "gold" / "gold_drought_features_basin_aware.parquet"
GADM_JSON_PATH = PROJECT_ROOT / "data" / "raw" / "gadm41_VNM.json"
ALL_REGION_LABEL = "Toàn vùng ĐBSCL (13 tỉnh thành)"


def _render_html(raw_html: str) -> None:
    """Loại bỏ thụt lề đầu dòng và dòng trống để CommonMark không hiểu nhầm HTML thành code block."""
    cleaned = "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)

HISTORICAL_EVENTS: list[tuple[str, int, int]] = [
    ("Mới nhất (12/2025)", 2025, 12),
    ("Hạn mùa khô 2024 (04/2024)", 2024, 4),
    ("Hạn mặn kỷ lục 2020 (03/2020)", 2020, 3),
    ("Hạn lịch sử 2016 (03/2016)", 2016, 3),
]

# Thang màu phân cấp chuẩn WMO cho SPEI-3m trên miền [-2.5, +2.0]
WMO_SPEI_COLORSCALE: list[list[Any]] = [
    [0.000, "#7f1d1d"],  # -2.5: Đỏ sẫm (Hạn cực đoan)
    [0.222, "#ea580c"],  # -1.5: Cam đậm (Hạn nặng)
    [0.333, "#facc15"],  # -1.0: Vàng (Hạn vừa)
    [0.556, "#a5f3fc"],  #  0.0: Xanh ngọc nhạt (Bình thường)
    [1.000, "#0369a1"],  # +2.0: Xanh dương đậm (Ẩm ướt)
]

MAP_LAYERS: dict[str, dict[str, Any]] = {
    "Chỉ số Hạn (SPEI-3m)": {
        "col": "spei_3m",
        "unit": "",
        "fmt": "+.2f",
        "zmin": -2.5,
        "zmax": 2.0,
        "colorscale": WMO_SPEI_COLORSCALE,
        "colorbar_title": "SPEI-3m",
    },
    "Độ ẩm đất (SWVL1)": {
        "col": "soil_moisture_surface",
        "unit": " m³/m³",
        "fmt": ".3f",
        "zmin": 0.10,
        "zmax": 0.50,
        "colorscale": "YlGnBu",
        "colorbar_title": "SWVL1",
    },
    "Lượng mưa (mm)": {
        "col": "precip_monthly_mm",
        "unit": " mm",
        "fmt": ".1f",
        "zmin": 0.0,
        "zmax": 420.0,
        "colorscale": "Blues",
        "colorbar_title": "Mưa (mm)",
    },
    "Nhiệt độ (°C)": {
        "col": "temp_mean_celsius",
        "unit": " °C",
        "fmt": ".1f",
        "zmin": 24.5,
        "zmax": 31.5,
        "colorscale": "YlOrRd",
        "colorbar_title": "Nhiệt độ (°C)",
    },
}


@st.cache_data(show_spinner="Đang tải dữ liệu khí tượng thủy văn ĐBSCL...")
def load_monitoring_datasets(parquet_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nạp dữ liệu lưới ERA5-Land Gold và tính sẵn bảng tổng hợp cấp tỉnh theo từng tháng."""
    df = pd.read_parquet(parquet_path)
    df["valid_time"] = pd.to_datetime(df["valid_time"])
    df = df.sort_values(["valid_time", "province", "latitude", "longitude"]).reset_index(drop=True)

    prov_monthly = (
        df.groupby(["valid_time", "year", "month", "province", "is_coastal_zone"], as_index=False)
        .agg(
            spei_3m=("spei_3m", "mean"),
            precip_monthly_mm=("precip_monthly_mm", "mean"),
            temp_mean_celsius=("temp_mean_celsius", "mean"),
            soil_moisture_surface=("soil_moisture_surface", "mean"),
            soil_moisture_rootzone=("soil_moisture_rootzone", "mean"),
            water_balance_mm=("water_balance_mm", "mean"),
            upstream_spei_3m=("upstream_spei_3m", "first"),
            upstream_precip_mm=("upstream_precip_mm", "first"),
            enso_oni=("enso_oni", "first"),
            grid_count=("spei_3m", "count"),
        )
        .sort_values(["valid_time", "province"])
        .reset_index(drop=True)
    )
    prov_monthly["zone_label"] = prov_monthly["is_coastal_zone"].map({1: "Ven biển", 0: "Nội địa"})
    return df, prov_monthly


@st.cache_data(show_spinner="Đang nạp ranh giới hành chính 13 tỉnh ĐBSCL...")
def load_simplified_mekong_geojson(gadm_path: str) -> dict[str, Any]:
    """Nạp ranh giới 13 tỉnh từ GADM, chuẩn hóa tên khớp bảng Gold và đơn giản hóa hình học."""
    gdf = load_mekong_delta_boundaries(gadm_path=gadm_path).copy()
    if gdf.empty:
        return {"type": "FeatureCollection", "features": []}
    gdf["geometry"] = gdf["geometry"].simplify(0.005, preserve_topology=True)
    return json.loads(gdf[["province", "geometry"]].to_json())


def _apply_historical_event(target_year: int, target_month: int) -> None:
    """Callback chuyển nhanh mốc thời gian sự kiện hạn lịch sử."""
    st.session_state["p1_year"] = target_year
    st.session_state["p1_month"] = target_month
    st.session_state["p1_reset_province"] = True


def _on_dropdown_province_change() -> None:
    """Callback khi người dùng đổi tỉnh ở dropdown: làm mới khóa bản đồ để xóa trạng thái chọn cũ phía client."""
    st.session_state["p1_last_map_click"] = None
    st.session_state["p1_map_key_version"] = int(st.session_state.get("p1_map_key_version", 0)) + 1


def _reset_to_all_region() -> None:
    """Callback quay về chế độ xem Toàn vùng ĐBSCL (13 tỉnh thành)."""
    st.session_state["p1_selected_province"] = ALL_REGION_LABEL
    st.session_state["p1_last_map_click"] = None
    st.session_state["p1_map_key_version"] = int(st.session_state.get("p1_map_key_version", 0)) + 1


def _build_gis_map(
    prov_month_df: pd.DataFrame,
    grid_month_df: pd.DataFrame,
    geojson_data: dict[str, Any],
    layer_name: str,
    show_grid_cells: bool,
    selected_province: str = ALL_REGION_LABEL,
) -> go.Figure:
    """Xây dựng bản đồ GIS đa lớp Plotly (Choroplethmap 13 tỉnh + tùy chọn 326 ô lưới ERA5-Land)."""
    cfg = MAP_LAYERS[layer_name]
    metric_col = cfg["col"]
    fmt = cfg["fmt"]
    unit = cfg["unit"]

    prov_df = prov_month_df.reset_index(drop=True)
    is_single_prov = (
        selected_province != ALL_REGION_LABEL
        and selected_province in set(prov_df["province"].tolist())
    )
    selected_idx: int | None = None
    if is_single_prov:
        selected_idx = int(prov_df.index[prov_df["province"] == selected_province][0])

    wmo_labels = [
        f"{classify_wmo_level(v)['code']} · {classify_wmo_level(v)['label']}"
        for v in prov_df["spei_3m"]
    ]
    custom_prov = list(
        zip(
            prov_df["province"],
            prov_df["zone_label"],
            wmo_labels,
            prov_df["spei_3m"],
            prov_df["precip_monthly_mm"],
            prov_df["temp_mean_celsius"],
            prov_df["soil_moisture_surface"],
        )
    )

    choropleth_kwargs: dict[str, Any] = dict(
        geojson=geojson_data,
        featureidkey="properties.province",
        locations=prov_df["province"],
        z=prov_df[metric_col],
        colorscale=cfg["colorscale"],
        zmin=cfg["zmin"],
        zmax=cfg["zmax"],
        marker=dict(opacity=0.86, line=dict(width=1.4, color="#ffffff")),
        customdata=custom_prov,
        hovertemplate=(
            "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
            "Cấp độ WMO: <b>%{customdata[2]}</b><br>"
            f"{layer_name}: <b>%{{z:{fmt}}}{unit}</b><br>"
            "SPEI-3m: %{customdata[3]:+.2f} · Mưa: %{customdata[4]:.1f} mm<br>"
            "Nhiệt độ: %{customdata[5]:.1f} °C · SWVL1: %{customdata[6]:.3f}"
            "<extra></extra>"
        ),
        colorbar=dict(
            title=dict(text=cfg["colorbar_title"], font=dict(size=11)),
            thickness=13,
            len=0.72,
            x=0.985,
            xanchor="right",
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#e2e8f0",
            borderwidth=1,
        ),
        name="13 tỉnh ĐBSCL",
    )
    if selected_idx is not None:
        choropleth_kwargs["selectedpoints"] = [selected_idx]
        choropleth_kwargs["selected"] = dict(marker=dict(opacity=0.95))
        choropleth_kwargs["unselected"] = dict(marker=dict(opacity=0.25))

    fig = go.Figure()
    fig.add_trace(go.Choroplethmap(**choropleth_kwargs))

    # Vẽ thêm đường viền đậm nổi bật quanh tỉnh đang được chọn
    if is_single_prov:
        fig.add_trace(
            go.Choroplethmap(
                geojson=geojson_data,
                featureidkey="properties.province",
                locations=[selected_province],
                z=[0.0],
                colorscale=[[0.0, "rgba(0,0,0,0)"], [1.0, "rgba(0,0,0,0)"]],
                zmin=0.0,
                zmax=1.0,
                showscale=False,
                marker=dict(opacity=1.0, line=dict(width=3.2, color="#0f172a")),
                hoverinfo="skip",
                name="Viền tỉnh đang chọn",
            )
        )

    if show_grid_cells and not grid_month_df.empty:
        grid_df_plot = grid_month_df.reset_index(drop=True)
        grid_zones = grid_df_plot["is_coastal_zone"].map({1: "Ven biển", 0: "Nội địa"})
        custom_grid = list(
            zip(
                grid_df_plot["province"],
                grid_zones,
                grid_df_plot["spei_3m"],
                grid_df_plot["precip_monthly_mm"],
                grid_df_plot["soil_moisture_surface"],
                grid_df_plot["temp_mean_celsius"],
            )
        )
        scatter_kwargs: dict[str, Any] = dict(
            lat=grid_df_plot["latitude"],
            lon=grid_df_plot["longitude"],
            mode="markers",
            marker=dict(
                size=7.5,
                color=grid_df_plot[metric_col],
                colorscale=cfg["colorscale"],
                cmin=cfg["zmin"],
                cmax=cfg["zmax"],
                opacity=0.92,
                showscale=False,
            ),
            customdata=custom_grid,
            hovertemplate=(
                "<b>Ô lưới ERA5-Land</b> (%{lat:.2f}°N, %{lon:.2f}°E)<br>"
                "Tỉnh: <b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                "SPEI-3m: <b>%{customdata[2]:+.2f}</b><br>"
                "Lượng mưa: %{customdata[3]:.1f} mm · SWVL1: %{customdata[4]:.3f}<br>"
                "Nhiệt độ: %{customdata[5]:.1f} °C"
                "<extra></extra>"
            ),
            name="326 ô lưới ERA5-Land",
        )
        if is_single_prov:
            sel_grid_indices = grid_df_plot.index[grid_df_plot["province"] == selected_province].tolist()
            if sel_grid_indices:
                scatter_kwargs["selectedpoints"] = sel_grid_indices
                scatter_kwargs["selected"] = dict(marker=dict(opacity=0.95))
                scatter_kwargs["unselected"] = dict(marker=dict(opacity=0.22))
        fig.add_trace(go.Scattermap(**scatter_kwargs))

    fig.update_layout(
        map=dict(
            style="carto-positron",
            center=dict(lat=9.95, lon=105.75),
            zoom=7.2,
        ),
        margin=dict(l=0, r=0, t=4, b=0),
        height=540,
        clickmode="event+select",
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _build_province_24m_trend(
    prov_history_df: pd.DataFrame,
    province_name: str,
    selected_time: pd.Timestamp,
) -> go.Figure:
    """Vẽ biểu đồ diễn biến SPEI-3m 24 tháng gần nhất của tỉnh đang chọn."""
    fig = go.Figure()
    if prov_history_df.empty:
        return fig

    fig.add_trace(
        go.Scatter(
            x=prov_history_df["valid_time"],
            y=prov_history_df["spei_3m"],
            mode="lines+markers",
            name="SPEI-3m",
            line=dict(color=PALETTE["primary"], width=2.4),
            marker=dict(size=5, color=PALETTE["primary"]),
            fill="tozeroy",
            fillcolor="rgba(2, 132, 199, 0.13)",
            hovertemplate="Tháng %{x|%m/%Y}<br>SPEI-3m: <b>%{y:+.2f}</b><extra></extra>",
        )
    )

    # Điểm nhấn mốc tháng đang xem
    cur_pt = prov_history_df[prov_history_df["valid_time"] == selected_time]
    if not cur_pt.empty:
        cur_val = float(cur_pt["spei_3m"].iloc[0])
        cur_color = classify_wmo_level(cur_val)["dot"]
        fig.add_trace(
            go.Scatter(
                x=cur_pt["valid_time"],
                y=cur_pt["spei_3m"],
                mode="markers",
                name="Mốc đang xem",
                marker=dict(size=10, color=cur_color, line=dict(width=2, color="#ffffff")),
                hovertemplate="Mốc hiện tại %{x|%m/%Y}<br>SPEI-3m: <b>%{y:+.2f}</b><extra></extra>",
            )
        )

    fig.add_hline(
        y=-1.0,
        line_dash="dash",
        line_color="#eab308",
        line_width=1.3,
        annotation_text="Hạn vừa (-1.0)",
        annotation_position="bottom left",
        annotation_font=dict(size=10, color="#a16207"),
    )
    fig.add_hline(
        y=-1.5,
        line_dash="dash",
        line_color="#dc2626",
        line_width=1.3,
        annotation_text="Hạn nặng (-1.5)",
        annotation_position="bottom left",
        annotation_font=dict(size=10, color="#b91c1c"),
    )

    y_min = min(-2.2, float(prov_history_df["spei_3m"].min()) - 0.25)
    y_max = max(1.6, float(prov_history_df["spei_3m"].max()) + 0.25)
    fig.update_layout(
        title=dict(
            text=f"Xu hướng SPEI-3m 24 tháng — {province_name}",
            font=dict(size=13, color=PALETTE["text_primary"]),
            x=0.0,
            y=0.96,
        ),
        margin=dict(l=8, r=8, t=34, b=8),
        height=235,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        xaxis=dict(
            showgrid=True,
            gridcolor="#f1f5f9",
            tickformat="%m/%y",
            tickfont=dict(size=10, color=PALETTE["text_muted"]),
        ),
        yaxis=dict(
            range=[y_min, y_max],
            showgrid=True,
            gridcolor="#f1f5f9",
            zeroline=True,
            zerolinecolor="#cbd5e1",
            tickfont=dict(size=10, color=PALETTE["text_muted"]),
        ),
    )
    return fig


def _extract_clicked_province(map_event: Any, valid_provinces: set[str]) -> tuple[str | None, Any]:
    """Trích xuất tên tỉnh từ sự kiện click trên Plotly map (`on_select='rerun'`)."""
    if not map_event:
        return None, None
    selection = getattr(map_event, "selection", None)
    if selection is None and isinstance(map_event, dict):
        selection = map_event.get("selection")
    if not selection:
        return None, None

    points = getattr(selection, "points", None)
    if points is None and isinstance(selection, dict):
        points = selection.get("points")
    if not points:
        return None, None

    pt = points[0]
    if not isinstance(pt, dict):
        return None, None

    candidate = pt.get("location")
    if not candidate:
        cdata = pt.get("customdata")
        if isinstance(cdata, (list, tuple)) and cdata:
            candidate = cdata[0]

    if candidate in valid_provinces:
        sig = (candidate, pt.get("curve_number"), pt.get("point_index"))
        return str(candidate), sig
    return None, None


# ==============================================================================
# 0. TIÊU ĐỀ TRANG & NẠP DỮ LIỆU CACHE
# ==============================================================================
grid_df, prov_monthly_df = load_monitoring_datasets(str(GOLD_PARQUET_PATH))
geojson_data = load_simplified_mekong_geojson(str(GADM_JSON_PATH))

latest_ts = pd.to_datetime(prov_monthly_df["valid_time"]).max()
latest_y, latest_m = int(latest_ts.year), int(latest_ts.month)
HISTORICAL_EVENTS = [
    (f"Mới nhất ({latest_m:02d}/{latest_y})", latest_y, latest_m),
    ("Hạn mùa khô 2024 (04/2024)", 2024, 4),
    ("Hạn mặn kỷ lục 2020 (03/2020)", 2020, 3),
    ("Hạn lịch sử 2016 (03/2016)", 2016, 3),
]

render_page_header(
    title="Tổng quan & Bản đồ Giám sát Hạn hán ĐBSCL",
    subtitle="Trung tâm điều hành GIS theo dõi chỉ số SPEI-3m, độ ẩm đất ERA5-Land, tín hiệu thượng nguồn Mê Kông và khuyến nghị ứng phó theo 13 tỉnh thành.",
    badge_text=f"Giám sát GIS · 2000–{latest_y} · 326 ô lưới",
)

available_years = sorted(prov_monthly_df["year"].unique().tolist(), reverse=True)
if "p1_year" not in st.session_state or st.session_state["p1_year"] not in available_years:
    st.session_state["p1_year"] = latest_y
if "p1_month" not in st.session_state:
    st.session_state["p1_month"] = latest_m

# Đảm bảo tháng hợp lệ với năm đang chọn (năm 2000 bắt đầu từ tháng 6)
months_for_year = sorted(
    prov_monthly_df.loc[prov_monthly_df["year"] == st.session_state["p1_year"], "month"].unique().tolist()
)
if st.session_state["p1_month"] not in months_for_year:
    st.session_state["p1_month"] = months_for_year[-1]


# ==============================================================================
# 1. THANH ĐIỀU KHIỂN THỜI GIAN & DẢI NÚT SỰ KIỆN HẠN LỊCH SỬ
# ==============================================================================
with st.container(border=True):
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.15, 1.15, 4.7], vertical_alignment="bottom")
    with ctrl_col1:
        selected_year = st.selectbox(
            "Năm quan trắc",
            options=available_years,
            key="p1_year",
        )
    valid_months = sorted(
        prov_monthly_df.loc[prov_monthly_df["year"] == selected_year, "month"].unique().tolist()
    )
    if st.session_state["p1_month"] not in valid_months:
        st.session_state["p1_month"] = valid_months[-1]

    with ctrl_col2:
        selected_month = st.selectbox(
            "Tháng",
            options=valid_months,
            format_func=lambda m: f"Tháng {m:02d}",
            key="p1_month",
        )
    with ctrl_col3:
        st.caption("Sự kiện hạn hán lịch sử tiêu biểu (chọn nhanh):")
        ev_cols = st.columns(4)
        for idx, (ev_label, ev_y, ev_m) in enumerate(HISTORICAL_EVENTS):
            is_cur_ev = (selected_year == ev_y) and (selected_month == ev_m)
            with ev_cols[idx]:
                st.button(
                    ev_label,
                    key=f"p1_event_{ev_y}_{ev_m}",
                    width="stretch",
                    type="primary" if is_cur_ev else "secondary",
                    on_click=_apply_historical_event,
                    args=(ev_y, ev_m),
                )

selected_time = pd.Timestamp(year=int(selected_year), month=int(selected_month), day=1)
prev_time = selected_time - pd.DateOffset(months=1)

prov_month_df = (
    prov_monthly_df[prov_monthly_df["valid_time"] == selected_time]
    .sort_values("spei_3m", ascending=True)
    .reset_index(drop=True)
)
grid_month_df = grid_df[grid_df["valid_time"] == selected_time].copy()
prev_month_df = prov_monthly_df[prov_monthly_df["valid_time"] == prev_time]

# Thanh cảnh báo động khi có ít nhất 1 tỉnh đạt Hạn nặng / Cực đoan (SPEI-3m <= -1.5)
severe_provs = prov_month_df[prov_month_df["spei_3m"] <= -1.5]
if not severe_provs.empty:
    severe_names = severe_provs["province"].tolist()
    coastal_severe = [p for p in severe_names if p in COASTAL_PROVINCES]
    severe_list_html = ", ".join(f"<b>{html.escape(p)}</b>" for p in severe_names)
    coastal_note = (
        f" Trong đó có <b>{len(coastal_severe)} tỉnh ven biển</b> ({', '.join(html.escape(p) for p in coastal_severe)}) "
        "cần ưu tiên vận hành đóng kín cống ngăn mặn và trữ nước ngọt khẩn cấp."
        if coastal_severe
        else " Cần ưu tiên điều tiết trạm bơm dã chiến và trữ nước ngọt trên hệ thống kênh nội đồng."
    )
    st.markdown(
        f"""
        <div class="dl-alert-banner">
            <div class="dl-alert-title">
                🚨 CẢNH BÁO HẠN NẶNG – CỰC ĐOAN KỲ {selected_month:02d}/{selected_year} ({len(severe_provs)}/13 tỉnh đạt SPEI-3m ≤ -1.5)
            </div>
            <p class="dl-alert-body">
                Các tỉnh trọng điểm: {severe_list_html}.{coastal_note}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 2. HÀNG 4 THẺ KPI TỔNG QUAN (EXECUTIVE SUMMARY CARDS)
# ==============================================================================
region_spei = float(grid_month_df["spei_3m"].mean())
region_wmo = classify_wmo_level(region_spei)
if not prev_month_df.empty:
    prev_region_spei = float(
        grid_df.loc[grid_df["valid_time"] == prev_time, "spei_3m"].mean()
    )
    delta_spei = region_spei - prev_region_spei
    delta_spei_str = f"Δ {delta_spei:+.2f} so với tháng trước"
else:
    delta_spei_str = "Mốc đầu chuỗi dữ liệu"

drought_provs = prov_month_df[prov_month_df["spei_3m"] < -1.0]
drought_cnt = int(len(drought_provs))
coastal_drought_cnt = int((drought_provs["is_coastal_zone"] == 1).sum())
inland_drought_cnt = int((drought_provs["is_coastal_zone"] == 0).sum())

up_spei = float(prov_month_df["upstream_spei_3m"].iloc[0])
up_precip = float(prov_month_df["upstream_precip_mm"].iloc[0])

enso_oni = float(prov_month_df["enso_oni"].iloc[0])
if enso_oni >= 0.5:
    enso_phase, enso_accent, enso_tint = "El Niño (Nóng khô)", "#ea580c", PALETTE["accent_pink"]
elif enso_oni <= -0.5:
    enso_phase, enso_accent, enso_tint = "La Niña (Ẩm ướt)", PALETTE["primary"], PALETTE["primary_soft"]
else:
    enso_phase, enso_accent, enso_tint = "Trung tính", "#64748b", None

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        label="SPEI-3m Trung bình ĐBSCL",
        value=f"{region_spei:+.2f}",
        delta=delta_spei_str,
        help_text=f"{region_wmo['code']} · {region_wmo['label']}",
        accent_color=region_wmo["dot"],
        bg_tint=PALETTE["accent_pink"] if region_spei <= -1.5 else None,
    )
with k2:
    render_kpi_card(
        label="Mức độ Cảnh báo 13 Tỉnh",
        value=f"{drought_cnt} / 13 tỉnh",
        delta=f"Hạn vừa trở lên (<-1.0)" if drought_cnt > 0 else "Ổn định toàn vùng",
        help_text=f"Ven biển: {coastal_drought_cnt}/7 · Nội địa: {inland_drought_cnt}/6",
        accent_color="#dc2626" if drought_cnt >= 6 else ("#f97316" if drought_cnt > 0 else PALETTE["teal"]),
        bg_tint=PALETTE["accent_pink"] if drought_cnt >= 6 else None,
    )
with k3:
    render_kpi_card(
        label="Tín hiệu Thượng nguồn Mê Kông",
        value=f"{up_spei:+.2f}",
        delta=f"Mưa TN: {up_precip:.1f} mm",
        help_text="SPEI-3m & lượng mưa lưu vực thượng nguồn",
        accent_color=PALETTE["primary"],
        bg_tint=PALETTE["primary_soft"] if up_spei >= 0 else None,
    )
with k4:
    render_kpi_card(
        label="Pha Khí hậu ENSO ONI",
        value=f"{enso_oni:+.2f}",
        delta=enso_phase,
        help_text="Chỉ số dao động nhiệt mặt biển Niño 3.4",
        accent_color=enso_accent,
        bg_tint=enso_tint,
    )

st.markdown("<div style='margin-top:0.85rem;'></div>", unsafe_allow_html=True)


# ==============================================================================
# 3. BỐ CỤC 2 CỘT CHÍNH (6.2 : 3.8) — BẢN ĐỒ GIS & CHI TIẾT TỈNH / TOÀN VÙNG
# ==============================================================================
period_key = (int(selected_year), int(selected_month))
all_provinces_sorted = sorted(prov_month_df["province"].tolist())
dropdown_options = [ALL_REGION_LABEL] + all_provinces_sorted

if "p1_map_key_version" not in st.session_state:
    st.session_state["p1_map_key_version"] = 0

if (
    st.session_state.get("p1_last_period") != period_key
    or st.session_state.pop("p1_reset_province", False)
    or st.session_state.get("p1_selected_province") not in dropdown_options
):
    st.session_state["p1_last_period"] = period_key
    if st.session_state.get("p1_selected_province") not in dropdown_options:
        st.session_state["p1_selected_province"] = ALL_REGION_LABEL
    st.session_state["p1_last_map_click"] = None
    st.session_state["p1_map_key_version"] = int(st.session_state.get("p1_map_key_version", 0)) + 1

current_selection = str(st.session_state["p1_selected_province"])

map_col, detail_col = st.columns([6.2, 3.8], gap="medium")

with map_col:
    with st.container(border=True):
        tb_left, tb_right = st.columns([3.8, 1.8], vertical_alignment="center")
        with tb_left:
            selected_layer = st.segmented_control(
                "Lớp dữ liệu bản đồ",
                options=list(MAP_LAYERS.keys()),
                default="Chỉ số Hạn (SPEI-3m)",
                label_visibility="collapsed",
                key="p1_map_layer",
            )
            if not selected_layer:
                selected_layer = "Chỉ số Hạn (SPEI-3m)"
        with tb_right:
            show_grid_cells = st.toggle(
                "Hiển thị 326 ô lưới ERA5-Land",
                value=False,
                key="p1_show_grid",
            )

        gis_fig = _build_gis_map(
            prov_month_df=prov_month_df,
            grid_month_df=grid_month_df,
            geojson_data=geojson_data,
            layer_name=selected_layer,
            show_grid_cells=show_grid_cells,
            selected_province=current_selection,
        )
        map_key = f"p1_gis_map_v{st.session_state['p1_map_key_version']}"
        map_event = st.plotly_chart(
            gis_fig,
            width="stretch",
            key=map_key,
            on_select="rerun",
            selection_mode="points",
            config={"scrollZoom": True, "displaylogo": False},
            alt=f"Bản đồ GIS {selected_layer} 13 tỉnh ĐBSCL kỳ {selected_month:02d}/{selected_year}",
        )

        # Đồng bộ 2 chiều: click lên tỉnh / ô lưới trên bản đồ -> cập nhật dropdown & làm nổi bật tỉnh
        clicked_prov, click_sig = _extract_clicked_province(map_event, set(all_provinces_sorted))
        if clicked_prov and click_sig != st.session_state.get("p1_last_map_click"):
            st.session_state["p1_last_map_click"] = click_sig
            if st.session_state.get("p1_selected_province") != clicked_prov:
                st.session_state["p1_selected_province"] = clicked_prov
                st.rerun()

        st.caption(
            "💡 Nhấp trực tiếp vào một tỉnh hoặc ô lưới ERA5-Land trên bản đồ để xem chi tiết bên phải, "
            "hoặc chọn \"Toàn vùng ĐBSCL (13 tỉnh thành)\" để xem sáng đều toàn bản đồ."
        )

with detail_col:
    with st.container(border=True):
        dd_col, reset_col = st.columns([3.1, 1.35], vertical_alignment="bottom")
        with dd_col:
            selected_province = st.selectbox(
                "Tỉnh / Thành phố phân tích chi tiết",
                options=dropdown_options,
                key="p1_selected_province",
                on_change=_on_dropdown_province_change,
            )
        with reset_col:
            st.button(
                "Xem cả 13 tỉnh",
                key="p1_btn_all_region",
                width="stretch",
                disabled=(selected_province == ALL_REGION_LABEL),
                on_click=_reset_to_all_region,
            )

        is_all_region = selected_province == ALL_REGION_LABEL

        if is_all_region:
            # Chế độ Toàn vùng ĐBSCL (13 tỉnh thành)
            disp_spei = float(grid_month_df["spei_3m"].mean())
            disp_precip = float(grid_month_df["precip_monthly_mm"].mean())
            disp_temp = float(grid_month_df["temp_mean_celsius"].mean())
            disp_swvl1 = float(grid_month_df["soil_moisture_surface"].mean())
            disp_swvl_root = float(grid_month_df["soil_moisture_rootzone"].mean())
            zone_text = "7 Ven biển · 6 Nội địa"
            zone_bg, zone_fg, zone_bd = "#ecfdf5", "#0f766e", "#a7f3d0"
            drought_note_html = (
                f"<span style='font-size:12px; font-weight:700; color:#b45309; margin-left:0.45rem;'>"
                f"({drought_cnt}/13 tỉnh đang hạn vừa trở lên)</span>"
                if drought_cnt > 0
                else "<span style='font-size:12px; font-weight:600; color:#15803d; margin-left:0.45rem;'>"
                "(Chưa có tỉnh nào hạn vừa trở lên)</span>"
            )
            profile_icon = "🗺️"
            rec_target = "Toàn vùng ĐBSCL"
        else:
            prov_row = prov_month_df[prov_month_df["province"] == selected_province].iloc[0]
            disp_spei = float(prov_row["spei_3m"])
            disp_precip = float(prov_row["precip_monthly_mm"])
            disp_temp = float(prov_row["temp_mean_celsius"])
            disp_swvl1 = float(prov_row["soil_moisture_surface"])
            disp_swvl_root = float(prov_row["soil_moisture_rootzone"])
            is_coastal = int(prov_row["is_coastal_zone"]) == 1
            zone_text = "Ven biển" if is_coastal else "Nội địa"
            zone_bg = "#fff0f5" if is_coastal else "#e0f2fe"
            zone_fg = "#9d174d" if is_coastal else "#0369a1"
            zone_bd = "#fbcfe8" if is_coastal else "#bae6fd"
            drought_note_html = ""
            profile_icon = "📍"
            rec_target = selected_province

        wmo_badge_html = render_wmo_badge(disp_spei, show_value=True, inline=True)
        _render_html(
            f"""
            <div class="dl-profile-card">
                <div class="dl-profile-head">
                    <div class="dl-profile-name">{profile_icon} {html.escape(selected_province)}</div>
                    <span class="dl-zone-pill" style="background:{zone_bg}; color:{zone_fg}; border:1px solid {zone_bd};">
                        {zone_text}
                    </span>
                </div>
                <div style="margin-bottom:0.45rem; display:flex; flex-wrap:wrap; align-items:center;">
                    {wmo_badge_html}{drought_note_html}
                </div>
                <div class="dl-mini-grid">
                    <div class="dl-mini-stat">
                        <div class="dl-mini-stat-label">SPEI-3m {'TB vùng' if is_all_region else ''}</div>
                        <div class="dl-mini-stat-val">{disp_spei:+.2f}</div>
                    </div>
                    <div class="dl-mini-stat">
                        <div class="dl-mini-stat-label">Lượng mưa tháng</div>
                        <div class="dl-mini-stat-val">{disp_precip:.1f} mm</div>
                    </div>
                    <div class="dl-mini-stat">
                        <div class="dl-mini-stat-label">Nhiệt độ TB</div>
                        <div class="dl-mini-stat-val">{disp_temp:.1f} °C</div>
                    </div>
                    <div class="dl-mini-stat">
                        <div class="dl-mini-stat-label">Ẩm đất (Mặt / Rễ)</div>
                        <div class="dl-mini-stat-val">{disp_swvl1:.2f} / {disp_swvl_root:.2f}</div>
                    </div>
                </div>
            </div>
            """
        )

        # Biểu đồ xu hướng SPEI-3m 24 tháng gần nhất (Toàn vùng hoặc tỉnh đang chọn)
        start_24m = selected_time - pd.DateOffset(months=23)
        if is_all_region:
            trend_24m_df = (
                prov_monthly_df[
                    (prov_monthly_df["valid_time"] >= start_24m)
                    & (prov_monthly_df["valid_time"] <= selected_time)
                ]
                .groupby("valid_time", as_index=False)["spei_3m"]
                .mean()
                .sort_values("valid_time")
            )
        else:
            trend_24m_df = prov_monthly_df[
                (prov_monthly_df["province"] == selected_province)
                & (prov_monthly_df["valid_time"] >= start_24m)
                & (prov_monthly_df["valid_time"] <= selected_time)
            ].sort_values("valid_time")

        trend_fig = _build_province_24m_trend(trend_24m_df, selected_province, selected_time)
        st.plotly_chart(
            trend_fig,
            width="stretch",
            config={"displayModeBar": False},
            alt=f"Biểu đồ xu hướng SPEI-3m 24 tháng gần nhất — {selected_province}",
        )

        # Khối Khuyến nghị Hành động Nông nghiệp & Thủy lợi theo 3 tab
        rec = get_structured_recommendations(disp_spei, rec_target)
        rec_heading = (
            "**Khuyến nghị ứng phó chung toàn vùng ĐBSCL**"
            if is_all_region
            else "**Khuyến nghị ứng phó nông nghiệp & thủy lợi**"
        )
        st.markdown(rec_heading)
        tab_rice, tab_fruit, tab_water = st.tabs(
            ["Lúa & Hoa màu", "Cây ăn trái", "Thủy lợi & Ngăn mặn"]
        )
        with tab_rice:
            st.markdown(rec["rice_crops"])
        with tab_fruit:
            st.markdown(rec["fruit_trees"])
        with tab_water:
            st.markdown(rec["irrigation_salinity"])
        st.caption(rec["disclaimer"])


# ==============================================================================
# 4. BẢNG XẾP HẠNG NHANH 13 TỈNH CÓ SPARKLINE & NÚT XUẤT BÁO CÁO
# ==============================================================================
st.markdown("<div style='margin-top:0.65rem;'></div>", unsafe_allow_html=True)

start_12m = selected_time - pd.DateOffset(months=11)
window_12m_df = prov_monthly_df[
    (prov_monthly_df["valid_time"] >= start_12m)
    & (prov_monthly_df["valid_time"] <= selected_time)
].sort_values(["province", "valid_time"])

sparkline_map: dict[str, list[float]] = (
    window_12m_df.groupby("province")["spei_3m"]
    .apply(lambda s: [round(float(x), 3) for x in s.tolist()])
    .to_dict()
)

ranking_df = prov_month_df.copy()
ranking_df["Cấp độ hạn (WMO)"] = ranking_df["spei_3m"].apply(
    lambda v: f"{classify_wmo_level(v)['code']} · {classify_wmo_level(v)['label']}"
)
ranking_df["Xu hướng 12 tháng"] = ranking_df["province"].map(sparkline_map)

display_table = ranking_df[
    [
        "province",
        "zone_label",
        "Cấp độ hạn (WMO)",
        "spei_3m",
        "precip_monthly_mm",
        "temp_mean_celsius",
        "soil_moisture_surface",
        "Xu hướng 12 tháng",
    ]
].rename(
    columns={
        "province": "Tỉnh / TP",
        "zone_label": "Vùng sinh thái",
        "spei_3m": "SPEI-3m",
        "precip_monthly_mm": "Lượng mưa (mm)",
        "temp_mean_celsius": "Nhiệt độ (°C)",
        "soil_moisture_surface": "Độ ẩm đất (SWVL1)",
    }
)

export_csv_df = display_table.drop(columns=["Xu hướng 12 tháng"]).copy()
export_csv_df.insert(0, "Kỳ dữ liệu", f"{selected_year}-{selected_month:02d}")
csv_bytes = export_csv_df.to_csv(index=False).encode("utf-8-sig")

hdr_left, hdr_right = st.columns([4.5, 1.5], vertical_alignment="center")
with hdr_left:
    st.subheader(f"Bảng xếp hạng hạn hán 13 tỉnh ĐBSCL — Tháng {selected_month:02d}/{selected_year}")
with hdr_right:
    st.download_button(
        label="Tải báo cáo tháng (.csv)",
        data=csv_bytes,
        file_name=f"droughtlens_dbscl_{selected_year}_{selected_month:02d}.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )

st.dataframe(
    display_table,
    width="stretch",
    hide_index=True,
    alt=f"Bảng xếp hạng mức độ hạn 13 tỉnh ĐBSCL tháng {selected_month:02d}/{selected_year}",
    column_config={
        "Tỉnh / TP": st.column_config.TextColumn("Tỉnh / TP", width="medium"),
        "Vùng sinh thái": st.column_config.TextColumn("Vùng sinh thái", width="small"),
        "Cấp độ hạn (WMO)": st.column_config.TextColumn("Cấp độ hạn (WMO)", width="medium"),
        "SPEI-3m": st.column_config.NumberColumn("SPEI-3m", format="%+.2f"),
        "Lượng mưa (mm)": st.column_config.NumberColumn("Lượng mưa (mm)", format="%.1f"),
        "Nhiệt độ (°C)": st.column_config.NumberColumn("Nhiệt độ (°C)", format="%.1f"),
        "Độ ẩm đất (SWVL1)": st.column_config.ProgressColumn(
            "Độ ẩm đất (SWVL1)",
            min_value=0.0,
            max_value=0.55,
            format="%.3f",
        ),
        "Xu hướng 12 tháng": st.column_config.LineChartColumn(
            "Xu hướng 12 tháng",
            y_min=-2.5,
            y_max=2.0,
            width="medium",
        ),
    },
)
