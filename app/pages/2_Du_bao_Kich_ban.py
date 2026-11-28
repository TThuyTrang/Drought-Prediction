"""Trang 2: Dự báo AI & Mô phỏng Kịch bản Thượng nguồn Mê Kông (Basin-Aware v2)."""

from __future__ import annotations

import html
import importlib
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.config import DEMO_MODE
from app.components.theme import PALETTE, classify_wmo_level
from app.components.ui_cards import (
    render_callout_card,
    render_kpi_card,
    render_page_header,
    render_wmo_badge,
)
from drought_prediction.analytics import recommendations as _rec_mod
from drought_prediction.database.db_manager import (
    DatabaseManager,
    ROLE_LABELS,
    has_permission,
)
from drought_prediction.models.future_forecaster import (
    load_basin_gold_data,
    load_basin_v2_models,
    run_scenario_forecast,
)

if not hasattr(_rec_mod, "get_structured_recommendations"):
    _rec_mod = importlib.reload(_rec_mod)

get_structured_recommendations = _rec_mod.get_structured_recommendations

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_OPTIONS: dict[str, str] = {
    "XGBoost v2 (Khuyên dùng - R²=0.9391)": "XGBoost v2",
    "Weighted Ensemble v2 (Bias thấp nhất -0.0161)": "Weighted Ensemble v2",
    "LSTM v2 (Học sâu tuần tự)": "LSTM v2",
    "Random Forest v2": "Random Forest v2",
}


@st.cache_data(show_spinner="Đang nạp danh sách kỳ dữ liệu lưu vực...")
def _get_gold_and_months() -> tuple[pd.DataFrame, list[str]]:
    df = load_basin_gold_data()
    months = sorted(
        pd.to_datetime(df["valid_time"]).dt.strftime("%Y-%m").unique().tolist(),
        reverse=True,
    )
    return df, months


@st.cache_data(show_spinner="Đang chạy suy luận thời gian thực Basin-Aware v2...")
def _run_cached_scenario(
    base_month_str: str,
    canonical_model: str,
    upstream_precip_pct: float,
    enso_oni_override: float | None,
    pet_pct: float,
) -> pd.DataFrame:
    gold_df = load_basin_gold_data()
    base_ts = pd.Timestamp(f"{base_month_str}-01")
    df_month = gold_df[gold_df["valid_time"] == base_ts].copy()
    return run_scenario_forecast(
        df_month=df_month,
        model_name=canonical_model,
        upstream_precip_pct=float(upstream_precip_pct),
        enso_oni_override=enso_oni_override,
        pet_pct=float(pet_pct),
        history_df=gold_df,
    )


def _upgrade_to_specialist(db: DatabaseManager) -> None:
    """Chuyển nhanh 1-click sang vai trò Chuyên viên Thủy văn (chỉ hoạt động khi DEMO_MODE = True)."""
    if not DEMO_MODE:
        return
    actor = str(st.session_state.get("current_user", {}).get("username", "guest"))
    spec_user, msg = db.demo_switch_to_user("chuyenvien_kttv", actor_username=actor, demo_mode=DEMO_MODE)
    if spec_user:
        st.session_state["current_user"] = spec_user
        st.session_state["auth_notice"] = msg


def _apply_preset(
    preset_name: str,
    up_precip_pct: int,
    enso_oni_val: float,
    pet_pct: int,
) -> None:
    st.session_state["p2_active_preset"] = preset_name
    st.session_state["p2_up_precip_pct"] = int(up_precip_pct)
    st.session_state["p2_enso_oni"] = float(round(max(-2.0, min(2.0, enso_oni_val)), 1))
    st.session_state["p2_pet_pct"] = int(pet_pct)


def _enso_phase_meta(oni: float) -> tuple[str, str, str, str]:
    if oni >= 0.5:
        return ("El Niño", "#9a3412", "#ffedd5", "#fdba74")
    if oni <= -0.5:
        return ("La Niña", "#0369a1", "#e0f2fe", "#bae6fd")
    return ("Trung tính", "#475569", "#f1f5f9", "#cbd5e1")


def _build_province_comparison_chart(
    prov_df: pd.DataFrame,
    base_label: str,
    target_label: str,
) -> go.Figure:
    """Biểu đồ cột nhóm so sánh 13 tỉnh: Hiện tại (t), Dự báo cơ sở (t+1), Dự báo kịch bản (t+1)."""
    fig = go.Figure()
    provs = prov_df["province"].tolist()

    fig.add_trace(
        go.Bar(
            name=f"Hiện tại ({base_label})",
            x=provs,
            y=prov_df["current_spei"],
            marker_color="#94a3b8",
            hovertemplate="<b>%{x}</b><br>Hiện tại: %{y:+.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"Dự báo Cơ sở ({target_label})",
            x=provs,
            y=prov_df["baseline_spei"],
            marker_color=PALETTE["primary"],
            hovertemplate="<b>%{x}</b><br>Dự báo Cơ sở: %{y:+.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"Dự báo Kịch bản ({target_label})",
            x=provs,
            y=prov_df["pred_spei"],
            marker_color="#e11d48",
            hovertemplate="<b>%{x}</b><br>Dự báo Kịch bản: %{y:+.2f}<extra></extra>",
        )
    )

    fig.add_hline(
        y=-1.0,
        line_dash="dash",
        line_color="#eab308",
        line_width=1.4,
        annotation_text="Ngưỡng Hạn vừa (-1.0)",
        annotation_position="bottom right",
        annotation_font=dict(size=10, color="#a16207"),
    )
    fig.add_hline(
        y=-1.5,
        line_dash="dash",
        line_color="#dc2626",
        line_width=1.4,
        annotation_text="Ngưỡng Hạn nặng (-1.5)",
        annotation_position="bottom right",
        annotation_font=dict(size=10, color="#b91c1c"),
    )

    y_vals = pd.concat([prov_df["current_spei"], prov_df["baseline_spei"], prov_df["pred_spei"]])
    y_min = min(-2.1, float(y_vals.min()) - 0.3)
    y_max = max(1.2, float(y_vals.max()) + 0.35)

    fig.update_layout(
        title=dict(
            text=f"Đối chiếu SPEI-3m theo 13 tỉnh ĐBSCL ({base_label} → {target_label})",
            font=dict(size=14, color=PALETTE["text_primary"]),
            x=0.0,
        ),
        barmode="group",
        bargap=0.22,
        bargroupgap=0.06,
        height=410,
        margin=dict(l=10, r=10, t=48, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            font=dict(size=11),
        ),
        xaxis=dict(
            tickangle=-30,
            tickfont=dict(size=10.5, color=PALETTE["text_secondary"]),
        ),
        yaxis=dict(
            title="Chỉ số SPEI-3m",
            range=[y_min, y_max],
            showgrid=True,
            gridcolor="#f1f5f9",
            zeroline=True,
            zerolinecolor="#cbd5e1",
        ),
    )
    return fig


def _build_zone_vulnerability_chart(prov_df: pd.DataFrame) -> go.Figure:
    """Biểu đồ so sánh mức độ tổn thương giữa 7 tỉnh ven biển và 6 tỉnh nội địa."""
    zones = ["Ven biển", "Nội địa"]
    zone_rows = []
    for z in zones:
        sub = prov_df[prov_df["zone_label"] == z]
        zone_rows.append(
            {
                "zone": f"{z} ({len(sub)} tỉnh)",
                "base_mean": float(sub["baseline_spei"].mean()) if not sub.empty else 0.0,
                "scen_mean": float(sub["pred_spei"].mean()) if not sub.empty else 0.0,
                "base_drought": int((sub["baseline_spei"] < -1.0).sum()),
                "scen_drought": int((sub["pred_spei"] < -1.0).sum()),
                "total": int(len(sub)),
            }
        )
    zdf = pd.DataFrame(zone_rows)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="SPEI-3m Cơ sở (t+1)",
            x=zdf["zone"],
            y=zdf["base_mean"],
            marker_color=PALETTE["primary"],
            text=[
                f"{r.base_mean:+.2f}<br>({r.base_drought}/{r.total} tỉnh hạn)"
                for r in zdf.itertuples()
            ],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>SPEI-3m Cơ sở: %{y:+.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="SPEI-3m Kịch bản (t+1)",
            x=zdf["zone"],
            y=zdf["scen_mean"],
            marker_color="#e11d48",
            text=[
                f"{r.scen_mean:+.2f}<br>({r.scen_drought}/{r.total} tỉnh hạn)"
                for r in zdf.itertuples()
            ],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>SPEI-3m Kịch bản: %{y:+.2f}<extra></extra>",
        )
    )

    fig.add_hline(y=-1.0, line_dash="dash", line_color="#eab308", line_width=1.3)
    fig.add_hline(y=-1.5, line_dash="dash", line_color="#dc2626", line_width=1.3)

    all_y = pd.concat([zdf["base_mean"], zdf["scen_mean"]])
    y_min = min(-2.1, float(all_y.min()) - 0.55)
    y_max = max(1.1, float(all_y.max()) + 0.55)

    fig.update_layout(
        title=dict(
            text="Tổn thương Ven biển (7 tỉnh) vs Nội địa (6 tỉnh)",
            font=dict(size=14, color=PALETTE["text_primary"]),
            x=0.0,
        ),
        barmode="group",
        bargap=0.32,
        height=410,
        margin=dict(l=10, r=10, t=48, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            font=dict(size=11),
        ),
        yaxis=dict(
            title="SPEI-3m trung bình nhóm",
            range=[y_min, y_max],
            showgrid=True,
            gridcolor="#f1f5f9",
            zeroline=True,
            zerolinecolor="#cbd5e1",
        ),
    )
    return fig


# ==============================================================================
# 0. TIÊU ĐỀ TRANG & KIỂM SOÁT PHÂN QUYỀN RBAC MỀM MẠI
# ==============================================================================
render_page_header(
    title="Dự báo AI & Mô phỏng Kịch bản Thượng nguồn",
    subtitle="Suy luận phần dư ΔSPEI thời gian thực với bộ mô hình Basin-Aware v2 để đánh giá tác động biến động mưa thượng nguồn Mê Kông, ENSO ONI và bốc thoát hơi PET.",
    badge_text="Basin-Aware v2 · Residual ΔSPEI · 29 đặc trưng",
)

db: DatabaseManager = st.session_state.get("db_manager") or DatabaseManager(
    PROJECT_ROOT / "data" / "drought_app.db"
)
user = st.session_state.get("current_user", {"username": "nongdan_dbscl", "role": "guest"})
role = user.get("role", "guest")

if not has_permission(role, "run_scenario"):
    with st.container(border=True):
        render_callout_card(
            title="Chức năng Mô phỏng Kịch bản dành cho Chuyên viên Thủy văn & Quản trị viên",
            body=(
                "Tài khoản hiện tại không có thẩm quyền truy cập phân hệ mô phỏng kịch bản lưu vực và lưu nhật ký dự báo. "
                "Vui lòng đăng nhập bằng tài khoản Chuyên viên Thủy văn hoặc Quản trị viên để tiếp tục."
            ),
            variant="pink",
        )
        if DEMO_MODE:
            col_btn, col_info = st.columns([2.2, 3.8], vertical_alignment="center")
            with col_btn:
                st.button(
                    "🌊 Chuyển nhanh sang Chuyên viên Thủy văn",
                    key="p2_quick_upgrade_specialist",
                    type="primary",
                    width="stretch",
                    on_click=_upgrade_to_specialist,
                    args=(db,),
                )
            with col_info:
                st.caption("Chế độ Demo đang bật (`DROUGHTLENS_DEMO_MODE=true`).")
        else:
            b_home, b_login = st.columns(2, gap="medium")
            with b_home:
                if st.button("Quay lại Trang chủ", key="p2_back_home_btn", icon=":material/home:", width="stretch"):
                    st.switch_page("pages/0_Trang_chu.py")
            with b_login:
                if st.button("Đăng nhập tài khoản Chuyên viên", key="p2_goto_login_btn", type="primary", icon=":material/login:", width="stretch"):
                    st.session_state["home_auth_panel"] = "login"
                    st.switch_page("pages/0_Trang_chu.py")
    st.stop()


# ==============================================================================
# 1. NẠP DỮ LIỆU & BẢNG ĐIỀU KHIỂN MÔ HÌNH / KỊCH BẢN THƯỢNG NGUỒN
# ==============================================================================
gold_df, month_options = _get_gold_and_months()
_ = load_basin_v2_models()

if "p2_base_month" not in st.session_state or st.session_state["p2_base_month"] not in month_options:
    st.session_state["p2_base_month"] = month_options[0]

# Lấy giá trị ENSO ONI thực tế của tháng gốc đang chọn
cur_base_month = st.session_state["p2_base_month"]
base_ts_preview = pd.Timestamp(f"{cur_base_month}-01")
base_slice_preview = gold_df[gold_df["valid_time"] == base_ts_preview]
actual_oni_raw = float(base_slice_preview["enso_oni"].iloc[0])
actual_oni_clamped = float(round(max(-2.0, min(2.0, actual_oni_raw)), 1))

# Khởi tạo & đồng bộ ONI mặc định khi đổi tháng gốc
if st.session_state.get("p2_last_base_month") != cur_base_month:
    st.session_state["p2_last_base_month"] = cur_base_month
    st.session_state["p2_up_precip_pct"] = 0
    st.session_state["p2_enso_oni"] = actual_oni_clamped
    st.session_state["p2_pet_pct"] = 0
    st.session_state["p2_active_preset"] = "1. Kịch bản Thực tế (Baseline)"

if "p2_up_precip_pct" not in st.session_state:
    st.session_state["p2_up_precip_pct"] = 0
if "p2_enso_oni" not in st.session_state:
    st.session_state["p2_enso_oni"] = actual_oni_clamped
if "p2_pet_pct" not in st.session_state:
    st.session_state["p2_pet_pct"] = 0
if "p2_active_preset" not in st.session_state:
    st.session_state["p2_active_preset"] = "1. Kịch bản Thực tế (Baseline)"

with st.container(border=True):
    st.markdown("**1. Cấu hình mô hình suy luận & tháng gốc**")
    m_col1, m_col2 = st.columns([2.6, 1.4], vertical_alignment="bottom")
    with m_col1:
        selected_model_label = st.selectbox(
            "Mô hình Basin-Aware v2 (Residual ΔSPEI)",
            options=list(MODEL_OPTIONS.keys()),
            key="p2_model_label",
        )
    with m_col2:
        selected_base_month = st.selectbox(
            "Tháng gốc (t) để dự báo (t+1)",
            options=month_options,
            format_func=lambda ym: f"Tháng {ym[5:]}/{ym[:4]}",
            key="p2_base_month",
        )

    # Cập nhật lại tham chiếu thực tế nếu người dùng vừa đổi tháng gốc
    base_ts = pd.Timestamp(f"{selected_base_month}-01")
    target_ts = base_ts + pd.offsets.MonthBegin(1)
    base_label = base_ts.strftime("%m/%Y")
    target_label = target_ts.strftime("%m/%Y")

    base_month_df = gold_df[gold_df["valid_time"] == base_ts]
    actual_oni = float(base_month_df["enso_oni"].iloc[0])
    actual_oni_slider = float(round(max(-2.0, min(2.0, actual_oni)), 1))
    actual_up_spei = float(base_month_df["upstream_spei_3m"].iloc[0])
    actual_up_precip = float(base_month_df["upstream_precip_mm"].iloc[0])

    st.markdown("<div style='margin-top:0.35rem;'></div>", unsafe_allow_html=True)
    st.markdown("**2. Dải nút kịch bản mẫu (Quick Scenario Presets)**")
    presets: list[tuple[str, int, float, int]] = [
        ("1. Kịch bản Thực tế (Baseline)", 0, actual_oni_slider, 0),
        ("2. El Niño mạnh + Thiếu mưa TN (-25%)", -25, 1.8, 5),
        ("3. Hạn kiệt cực đoan (-30%, PET +10%)", -30, 2.0, 10),
        ("4. La Niña + Mưa thượng nguồn (+20%)", 20, -1.5, -5),
    ]
    p_cols = st.columns(4)
    for idx, (p_label, p_rain, p_oni, p_pet) in enumerate(presets):
        is_sel = st.session_state.get("p2_active_preset") == p_label
        with p_cols[idx]:
            st.button(
                p_label,
                key=f"p2_preset_btn_{idx}",
                width="stretch",
                type="primary" if is_sel else "secondary",
                on_click=_apply_preset,
                args=(p_label, p_rain, p_oni, p_pet),
            )

    st.markdown("<div style='margin-top:0.45rem;'></div>", unsafe_allow_html=True)
    st.markdown("**3. Điều chỉnh biến số ngoại sinh lưu vực Mê Kông**")
    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        up_precip_pct = st.slider(
            "Biến động lượng mưa thượng nguồn Mê Kông (%)",
            min_value=-30,
            max_value=30,
            step=5,
            format="%+d%%",
            key="p2_up_precip_pct",
        )
    with s2:
        enso_oni_input = st.slider(
            f"Chỉ số dao động ENSO ONI (Thực tế {base_label}: {actual_oni:+.2f})",
            min_value=-2.0,
            max_value=2.0,
            step=0.1,
            format="%+.1f",
            key="p2_enso_oni",
        )
    with s3:
        pet_pct = st.slider(
            "Biến động bốc thoát hơi tiềm năng PET (%)",
            min_value=-15,
            max_value=15,
            step=5,
            format="%+d%%",
            key="p2_pet_pct",
        )

    # Chuẩn bị tham số gọi Engine suy luận thực
    canonical_model = MODEL_OPTIONS[selected_model_label]
    enso_override = None if abs(enso_oni_input - actual_oni_slider) < 1e-6 else float(enso_oni_input)

    forecast_df = _run_cached_scenario(
        base_month_str=selected_base_month,
        canonical_model=canonical_model,
        upstream_precip_pct=float(up_precip_pct),
        enso_oni_override=enso_override,
        pet_pct=float(pet_pct),
    )

    sim_up_spei = float(forecast_df["upstream_spei_3m"].iloc[0])
    sim_up_precip = float(forecast_df["upstream_precip_mm"].iloc[0])
    sim_oni = float(forecast_df["enso_oni"].iloc[0])
    phase_name, phase_fg, phase_bg, phase_bd = _enso_phase_meta(sim_oni)

    st.markdown(
        f"""
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:0.8rem;
                    background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px;
                    padding:0.65rem 0.9rem; margin-top:0.4rem; font-size:0.84rem; color:#334155;">
            <span><b>Kỳ dự báo:</b> {base_label} → <b>{target_label}</b></span>
            <span>|</span>
            <span><b>SPEI-3m thượng nguồn:</b> {actual_up_spei:+.2f} → <b>{sim_up_spei:+.2f}</b></span>
            <span>|</span>
            <span><b>Mưa thượng nguồn:</b> {actual_up_precip:.1f} → <b>{sim_up_precip:.1f} mm</b></span>
            <span>|</span>
            <span><b>Pha ENSO:</b>
                <span style="display:inline-block; padding:0.12rem 0.55rem; border-radius:999px;
                             background:{phase_bg}; color:{phase_fg}; border:1px solid {phase_bd}; font-weight:600;">
                    {phase_name} (ONI {sim_oni:+.2f})
                </span>
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 2. TỔNG HỢP KẾT QUẢ & HÀNG 4 THẺ KPI SO SÁNH TRƯỚC – SAU KỊCH BẢN
# ==============================================================================
prov_df = (
    forecast_df.groupby(["province", "is_coastal_zone"], as_index=False)
    .agg(
        current_spei=("spei_3m", "mean"),
        baseline_spei=("baseline_pred_spei_3m", "mean"),
        pred_spei=("pred_spei_3m", "mean"),
        impact_spei=("scenario_impact_spei", "mean"),
    )
    .sort_values("pred_spei", ascending=True)
    .reset_index(drop=True)
)
prov_df["zone_label"] = prov_df["is_coastal_zone"].map({1: "Ven biển", 0: "Nội địa"})

avg_base_spei = float(forecast_df["baseline_pred_spei_3m"].mean())
avg_scen_spei = float(forecast_df["pred_spei_3m"].mean())
avg_impact = avg_scen_spei - avg_base_spei

base_wmo = classify_wmo_level(avg_base_spei)
scen_wmo = classify_wmo_level(avg_scen_spei)

base_drought_cnt = int((prov_df["baseline_spei"] < -1.0).sum())
scen_drought_cnt = int((prov_df["pred_spei"] < -1.0).sum())
delta_drought_cnt = scen_drought_cnt - base_drought_cnt

worst_row = prov_df.iloc[0]
worst_prov = str(worst_row["province"])
worst_spei = float(worst_row["pred_spei"])
worst_wmo = classify_wmo_level(worst_spei)

st.markdown("<div style='margin-top:0.85rem;'></div>", unsafe_allow_html=True)
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        label=f"SPEI-3m Dự báo Cơ sở ({target_label})",
        value=f"{avg_base_spei:+.2f}",
        delta=f"{base_wmo['code']} · {base_wmo['label']}",
        help_text=f"Mô hình {canonical_model}",
        accent_color=PALETTE["primary"],
    )
with k2:
    render_kpi_card(
        label=f"SPEI-3m Dự báo Kịch bản ({target_label})",
        value=f"{avg_scen_spei:+.2f}",
        delta=f"Δ {avg_impact:+.3f} so với cơ sở",
        help_text=f"{scen_wmo['code']} · {scen_wmo['label']}",
        accent_color=scen_wmo["dot"],
        bg_tint=PALETTE["accent_pink"] if avg_scen_spei <= -1.0 else PALETTE["primary_soft"],
    )
with k3:
    d_sign = f"{delta_drought_cnt:+d} tỉnh" if delta_drought_cnt != 0 else "Không đổi"
    render_kpi_card(
        label="Số tỉnh Cảnh báo Hạn (<-1.0)",
        value=f"{scen_drought_cnt} / 13 tỉnh",
        delta=f"Cơ sở: {base_drought_cnt} → Kịch bản: {scen_drought_cnt}",
        help_text=f"Biến động: {d_sign}",
        accent_color="#dc2626" if scen_drought_cnt >= 6 else ("#f97316" if scen_drought_cnt > 0 else PALETTE["teal"]),
        bg_tint=PALETTE["accent_pink"] if scen_drought_cnt > base_drought_cnt else None,
    )
with k4:
    render_kpi_card(
        label="Tỉnh Chịu Tác động Nặng Nhất",
        value=worst_prov,
        delta=f"SPEI {worst_spei:+.2f} ({worst_wmo['code']})",
        help_text=f"{worst_row['zone_label']} · {worst_wmo['label']}",
        accent_color=worst_wmo["dot"],
        bg_tint=PALETTE["accent_pink"] if worst_spei <= -1.5 else None,
    )

st.markdown("<div style='margin-top:0.9rem;'></div>", unsafe_allow_html=True)


# ==============================================================================
# 3. BỐ CỤC 2 BIỂU ĐỒ TRỰC QUAN (PLOTLY)
# ==============================================================================
ch_left, ch_right = st.columns([6.3, 3.7], gap="medium")
with ch_left:
    with st.container(border=True):
        fig_provs = _build_province_comparison_chart(prov_df, base_label, target_label)
        st.plotly_chart(
            fig_provs,
            width="stretch",
            config={"displayModeBar": False},
            alt=f"Biểu đồ cột nhóm so sánh SPEI-3m 13 tỉnh giữa hiện tại, cơ sở và kịch bản kỳ {target_label}",
        )

with ch_right:
    with st.container(border=True):
        fig_zones = _build_zone_vulnerability_chart(prov_df)
        st.plotly_chart(
            fig_zones,
            width="stretch",
            config={"displayModeBar": False},
            alt="Biểu đồ so sánh mức độ tổn thương hạn hán giữa 7 tỉnh ven biển và 6 tỉnh nội địa",
        )


# ==============================================================================
# 4. BẢNG CHI TIẾT 13 TỈNH, LƯU NHẬT KÝ CSDL & XUẤT BÁO CÁO CSV
# ==============================================================================
st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)

table_df = prov_df.copy()
table_df["Cấp độ hạn WMO dự báo"] = table_df["pred_spei"].apply(
    lambda v: f"{classify_wmo_level(v)['code']} · {classify_wmo_level(v)['label']}"
)
table_df["Khuyến nghị trọng tâm"] = [
    get_structured_recommendations(float(r.pred_spei), str(r.province))["irrigation_salinity"]
    for r in table_df.itertuples()
]

display_df = table_df[
    [
        "province",
        "zone_label",
        "current_spei",
        "baseline_spei",
        "pred_spei",
        "impact_spei",
        "Cấp độ hạn WMO dự báo",
        "Khuyến nghị trọng tâm",
    ]
].rename(
    columns={
        "province": "Tỉnh / TP",
        "zone_label": "Vùng sinh thái",
        "current_spei": f"SPEI-3m hiện tại ({base_label})",
        "baseline_spei": f"Dự báo cơ sở ({target_label})",
        "pred_spei": f"Dự báo kịch bản ({target_label})",
        "impact_spei": "Chênh lệch (Δ)",
    }
)

st.subheader(f"Chi tiết dự báo 13 tỉnh ĐBSCL — Kỳ dự báo {target_label}")

with st.container(border=True):
    act_c1, act_c2, act_c3 = st.columns([3.2, 1.5, 1.3], vertical_alignment="bottom")
    with act_c1:
        default_note = (
            f"Mô phỏng {st.session_state.get('p2_active_preset', 'tùy chỉnh')} "
            f"(Mưa TN {up_precip_pct:+d}%, ONI {sim_oni:+.2f}, PET {pet_pct:+d}%)."
        )
        sim_notes = st.text_input(
            "Ghi chú lưu nhật ký mô phỏng",
            value=default_note,
            key="p2_sim_notes",
        )
    with act_c2:
        save_clicked = st.button(
            "Lưu kết quả mô phỏng vào Nhật ký CSDL",
            key="p2_save_log_btn",
            type="primary",
            icon=":material/save:",
            width="stretch",
        )
    with act_c3:
        export_df = display_df.copy()
        export_df.insert(0, "Mô hình", canonical_model)
        export_df.insert(1, "Kỳ dự báo", target_label)
        csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Tải báo cáo kịch bản (.csv)",
            data=csv_bytes,
            file_name=f"droughtlens_scenario_{selected_base_month}_to_{target_ts.strftime('%Y-%m')}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    if save_clicked:
        new_log_id = db.log_forecast(
            username=str(user.get("username", "chuyenvien_kttv")),
            role=str(role),
            model_name=canonical_model,
            base_month=selected_base_month,
            upstream_rain_delta=float(up_precip_pct),
            enso_oni_input=float(sim_oni),
            avg_pred_spei=float(avg_scen_spei),
            drought_provinces_count=int(scen_drought_cnt),
            notes=sim_notes,
        )
        st.toast(
            f"Đã lưu bản ghi mô phỏng #{new_log_id} ({canonical_model}, {base_label} → {target_label}) vào CSDL!",
            icon="✅",
        )

st.dataframe(
    display_df,
    width="stretch",
    hide_index=True,
    alt=f"Bảng chi tiết dự báo kịch bản hạn hán 13 tỉnh ĐBSCL kỳ {target_label}",
    column_config={
        "Tỉnh / TP": st.column_config.TextColumn("Tỉnh / TP", width="small"),
        "Vùng sinh thái": st.column_config.TextColumn("Vùng sinh thái", width="small"),
        f"SPEI-3m hiện tại ({base_label})": st.column_config.NumberColumn(format="%+.2f"),
        f"Dự báo cơ sở ({target_label})": st.column_config.NumberColumn(format="%+.2f"),
        f"Dự báo kịch bản ({target_label})": st.column_config.NumberColumn(format="%+.2f"),
        "Chênh lệch (Δ)": st.column_config.NumberColumn(format="%+.3f"),
        "Cấp độ hạn WMO dự báo": st.column_config.TextColumn(width="medium"),
        "Khuyến nghị trọng tâm": st.column_config.TextColumn(width="large"),
    },
)
