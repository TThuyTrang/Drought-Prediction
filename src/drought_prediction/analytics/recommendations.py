"""Khuyến nghị ứng phó nông nghiệp và thủy lợi theo cấp độ hạn WMO và vùng sinh thái ĐBSCL."""

from __future__ import annotations

import math
from typing import Any

COASTAL_PROVINCES = {
    "Cà Mau", "Bạc Liêu", "Sóc Trăng", "Trà Vinh", "Bến Tre", "Tiền Giang", "Kiên Giang",
}

PROVINCE_DISPLAY_MAP = {
    "AnGiang": "An Giang", "BạcLiêu": "Bạc Liêu", "BếnTre": "Bến Tre",
    "CàMau": "Cà Mau", "CầnThơ": "Cần Thơ", "ĐồngTháp": "Đồng Tháp",
    "HậuGiang": "Hậu Giang", "KiênGiang": "Kiên Giang", "LongAn": "Long An",
    "SócTrăng": "Sóc Trăng", "TiềnGiang": "Tiền Giang", "TràVinh": "Trà Vinh",
    "VĩnhLong": "Vĩnh Long",
}

ALL_MEKONG_PROVINCES: list[str] = sorted(PROVINCE_DISPLAY_MAP.values())

FARMING_TYPES: list[str] = [
    "Lúa",
    "Cây ăn trái",
    "Nuôi trồng thủy sản / Tôm - lúa",
    "Trữ nước sinh hoạt",
]

FARMING_TYPE_ALIASES: dict[str, str] = {
    "Hoa màu & Trữ nước": "Trữ nước sinh hoạt",
}

DISCLAIMER = "*(Thông tin tham khảo hỗ trợ quyết định, không thay thế văn bản chỉ đạo nông nghiệp chính thức)*"


def format_province_name(raw_name: str) -> str:
    if not raw_name or str(raw_name) == "nan":
        return "Ngoài ranh giới ĐBSCL"
    return PROVINCE_DISPLAY_MAP.get(str(raw_name), str(raw_name))


def get_agricultural_recommendation(severity: str, province: str = "") -> str:
    display_prov = format_province_name(province)
    is_coastal = display_prov in COASTAL_PROVINCES

    if severity in ("Bình thường", "Bình thường / Ẩm"):
        base = "Duy trì lịch canh tác và chế độ tưới tiêu định kỳ; tiếp tục theo dõi bản tin khí tượng thủy văn."
    elif severity == "Hạn nhẹ":
        base = (
            "Theo dõi chặt chẽ độ mặn tại các cửa sông; tranh thủ lấy nước ngọt vào ao chứa/kênh nội đồng khi triều thấp."
            if is_coastal else
            "Giám sát độ ẩm đất tầng rễ; áp dụng kỹ thuật tưới ngập khô xen kẽ (AWD) để tiết kiệm nước."
        )
    elif severity == "Hạn vừa":
        base = (
            "Đóng kín các cống ngăn mặn đầu mối; hạn chế xuống giống lúa vụ mới tại vùng ven biển; ưu tiên cấp nước sinh hoạt và vườn cây ăn trái."
            if is_coastal else
            "Ưu tiên nguồn nước tưới cho diện tích lúa đang giai đoạn đòng - trỗ; nạo vét kênh mương nội đồng và điều tiết bơm luân phiên."
        )
    elif severity in ("Hạn nặng", "Hạn cực đoan", "Hạn nặng đến cực đoan"):
        base = (
            "BÁO ĐỘNG ĐỎ: Kích hoạt phương án phòng chống hạn mặn khẩn cấp; dừng xuống giống hoàn toàn ở vùng thiếu nước; sử dụng giống chịu mặn (ST24, ST25)."
            if is_coastal else
            "BÁO ĐỘNG ĐỎ: Tạm ngưng mở rộng diện tích xuống giống; huy động trạm bơm dã chiến tận dụng nguồn nước ngọt còn lại; chuyển đổi cơ cấu cây trồng cạn ngắn ngày."
        )
    else:
        base = "Chưa đủ dữ liệu để đưa ra khuyến nghị cụ thể."
    return f"{base} {DISCLAIMER}"


def _wmo_tier_from_spei(spei_value: float | None) -> tuple[str, str]:
    if spei_value is None:
        return ("N/A", "Chưa có dữ liệu")
    try:
        val = float(spei_value)
    except (TypeError, ValueError):
        return ("N/A", "Chưa có dữ liệu")
    if math.isnan(val) or math.isinf(val):
        return ("N/A", "Chưa có dữ liệu")
    if val > -0.5:
        return ("D0", "Bình thường / Ẩm")
    if val > -1.0:
        return ("D1", "Hạn nhẹ")
    if val > -1.5:
        return ("D2", "Hạn vừa")
    if val > -2.0:
        return ("D3", "Hạn nặng")
    return ("D4", "Hạn cực đoan")


def get_structured_recommendations(spei_value: float | None, province: str = "") -> dict[str, Any]:
    """Trả về bộ khuyến nghị chi tiết theo 3 nhóm ngành (Lúa & Hoa màu, Cây ăn trái, Thủy lợi & Ngăn mặn)."""
    display_prov = format_province_name(province)
    is_coastal = display_prov in COASTAL_PROVINCES
    zone_label = "Ven biển" if is_coastal else "Nội địa"
    wmo_code, wmo_label = _wmo_tier_from_spei(spei_value)

    if wmo_code == "D0":
        rice = (
            "Duy trì lịch xuống giống theo khuyến cáo vụ mùa; bón phân cân đối và theo dõi dự báo triều cường cuối tháng."
            if is_coastal
            else "Duy trì chế độ tưới tiêu bình thường; chủ động kiểm tra sâu bệnh và giữ mực nước ruộng tối ưu theo giai đoạn sinh trưởng."
        )
        fruit = (
            "Chăm sóc vườn cây định kỳ, giữ lớp thảm thực vật che phủ gốc để ổn định ẩm độ đất."
            if is_coastal
            else "Tỉa cành thông thoáng, bón phân hữu cơ tăng khả năng giữ ẩm đất trước khi bước vào cao điểm mùa khô."
        )
        water = (
            "Kiểm tra định kỳ độ mặn tại các cửa cống ven biển; duy tu bảo dưỡng cống đập và kênh dẫn nội đồng."
            if is_coastal
            else "Vận hành hệ thống kênh mương bình thường; chủ động nạo vét bùn lắng để sẵn sàng trữ nước ngọt."
        )
    elif wmo_code == "D1":
        rice = (
            "Áp dụng tưới ngập khô xen kẽ (AWD), ưu tiên giống ngắn ngày chịu mặn nhẹ (OM18, Đài Thơm 8); không xuống giống tự phát vùng ngoài đê bao."
            if is_coastal
            else "Áp dụng kỹ thuật tưới tiết kiệm AWD; gia cố bờ bao tránh thất thoát nước mặt ruộng và hạn chế mở rộng diện tích lúa vụ 3."
        )
        fruit = (
            "Tủ gốc bằng rơm rạ hoặc lục bình khô dày 10–15 cm; đo độ mặn nước mương vườn (< 1‰) trước khi tưới."
            if is_coastal
            else "Tưới nhỏ giọt hoặc phun mưa cục bộ vào sáng sớm/chiều mát; bổ sung kali giúp cây tăng sức chịu hạn."
        )
        water = (
            "Tranh thủ mở cống lấy nước ngọt tích trữ vào ao hồ, kênh nội đồng vào thời điểm triều thấp, độ mặn xuống dưới ngưỡng cho phép."
            if is_coastal
            else "Lập lịch bơm tưới luân phiên theo tiểu vùng; khơi thông dòng chảy kênh cấp 2–3 để duy trì nguồn nước mặt."
        )
    elif wmo_code == "D2":
        rice = (
            "Hạn chế xuống giống vụ mới tại khu vực ven biển thiếu nguồn ngọt; tập trung cứu lúa giai đoạn đòng – trỗ bằng nguồn nước đã trữ."
            if is_coastal
            else "Ưu tiên nước tưới cho diện tích lúa đang trỗ bông; chuyển đổi diện tích gò cao sang cây màu ngắn ngày ít tốn nước (mè, đậu xanh, bắp)."
        )
        fruit = (
            "Cắt tỉa bớt trái non, giảm tán lá để hạn chế thoát hơi nước; tuyệt đối không tưới nước có độ mặn vượt quá 0.5–1‰ cho sầu riêng, chôm chôm."
            if is_coastal
            else "Tủ kín gốc, áp dụng tưới tiết kiệm chu kỳ 3–5 ngày/lần kết hợp phun phân bón lá vi lượng chống rụng trái non."
        )
        water = (
            "Đóng kín các cống ngăn mặn đầu mối khi triều lên; ưu tiên phân bổ nước ngọt cho sinh hoạt và vùng chuyên canh cây ăn trái giá trị cao."
            if is_coastal
            else "Tăng cường đắp đập tạm trữ ngọt trên kênh nội đồng; tổ chức trạm bơm chuyền hai cấp cho các vùng cuối nguồn."
        )
    elif wmo_code in ("D3", "D4"):
        prefix = "KHẨN CẤP (D4): " if wmo_code == "D4" else "CẢNH BÁO CAO (D3): "
        rice = (
            f"{prefix}Dừng xuống giống lúa hoàn toàn tại vùng nguy cơ xâm nhập mặn sâu; thu hoạch sớm diện tích đạt độ chín và chuyển sang mô hình lúa – tôm hoặc giống chịu mặn (ST24, ST25) cho vụ tới."
            if is_coastal
            else f"{prefix}Tạm ngưng xuống giống mở rộng; tập trung toàn bộ nguồn nước ngọt còn lại cứu diện tích lúa giai đoạn nhạy cảm và chuyển đổi mạnh sang cây cạn ngắn ngày."
        )
        fruit = (
            f"{prefix}Ngưng kích thích ra hoa trái vụ; huy động túi trữ nước ngọt/bồn chứa tưới cầm chừng giữ sống cây đầu dòng (sầu riêng, bưởi, măng cụt)."
            if is_coastal
            else f"{prefix}Cắt tỉa cành cấp 2, tỉa bỏ phần lớn trái non để bảo vệ thân cây; ưu tiên tưới giữ ẩm tầng rễ vào ban đêm giảm bốc hơi."
        )
        water = (
            f"{prefix}Kích hoạt kịch bản phòng chống hạn mặn cấp tỉnh; đóng chặt toàn tuyến cống ngăn mặn, vận hành điểm cấp nước ngọt tập trung và xà lan chở nước sinh hoạt cho vùng ven biển."
            if is_coastal
            else f"{prefix}Huy động trạm bơm dã chiến khai thác tối đa nguồn nước kênh trục chính; điều tiết liên vùng ưu tiên nước sinh hoạt và ngăn cạn kiệt tầng nước mặt."
        )
    else:
        rice = "Chưa đủ dữ liệu quan trắc để đưa ra khuyến nghị cho lúa và hoa màu."
        fruit = "Chưa đủ dữ liệu quan trắc để đưa ra khuyến nghị cho vườn cây ăn trái."
        water = "Chưa đủ dữ liệu quan trắc để đưa ra khuyến nghị vận hành thủy lợi."

    return {
        "province": display_prov,
        "is_coastal": is_coastal,
        "zone_label": zone_label,
        "wmo_code": wmo_code,
        "wmo_label": wmo_label,
        "summary": get_agricultural_recommendation(wmo_label, display_prov),
        "rice_crops": rice,
        "fruit_trees": fruit,
        "irrigation_salinity": water,
        "disclaimer": DISCLAIMER,
    }


def get_farmer_advisory(
    spei_value: float | None,
    province: str,
    farming_type: str,
) -> dict[str, Any]:
    """Khuyến nghị dễ hiểu, trực diện cho nông dân theo Tỉnh/TP và Loại hình canh tác.

    Cấu trúc trả về trả lời rõ 3 câu hỏi thực tế của nông hộ:
    1. Đang cảnh báo mức nào?
    2. Nguy cơ gì cần lưu ý?
    3. Cần làm gì ngay?
    """
    display_prov = format_province_name(province)
    is_coastal = display_prov in COASTAL_PROVINCES
    zone_label = "Ven biển (nhạy cảm xâm nhập mặn)" if is_coastal else "Nội địa (phụ thuộc nguồn nước kênh rạch)"
    wmo_code, wmo_label = _wmo_tier_from_spei(spei_value)
    canonical_ftype = FARMING_TYPE_ALIASES.get(farming_type, farming_type)
    ftype = canonical_ftype if canonical_ftype in FARMING_TYPES else FARMING_TYPES[0]
    has_sufficient_data = wmo_code != "N/A"

    # 1. Nguy cơ trọng tâm theo mức hạn & vùng sinh thái
    risk_by_tier: dict[str, tuple[str, str]] = {
        "D0": (
            "Nguồn nước tương đối thuận lợi, chưa có nguy cơ hạn mặn diện rộng.",
            "Chủ động duy trì lịch canh tác bình thường và theo dõi bản tin triều cường định kỳ."
            if is_coastal
            else "Độ ẩm đất ổn định; tiếp tục chăm sóc cây trồng và chuẩn bị nguồn nước cho giai đoạn chuyển mùa.",
        ),
        "D1": (
            "Bắt đầu xuất hiện khô hạn cục bộ, lượng bốc hơi tăng dần.",
            "Độ mặn tại các cửa sông có xu hướng tăng khi triều cường; đất ven biển dễ thiếu ẩm tầng mặt."
            if is_coastal
            else "Mực nước kênh nội đồng hạ thấp dần; ruộng gò cao có nguy cơ thiếu nước nhẹ vào giữa trưa.",
        ),
        "D2": (
            "Cảnh báo thiếu nước rõ rệt, ảnh hưởng trực tiếp năng suất nếu không điều tiết kịp thời.",
            "Nguy cơ xâm nhập mặn lấn sâu vào kênh rạch nội đồng, đe dọa trà lúa đang làm đòng và vườn cây ăn trái nhạy cảm mặn."
            if is_coastal
            else "Thiếu hụt nguồn nước tưới ở vùng cuối kênh; cây trồng dễ bị sốc nhiệt và rụng bông/trái non.",
        ),
        "D3": (
            "Cảnh báo hạn nặng — nguy cơ thiệt hại cao cho sản xuất nông nghiệp và nguồn nước sinh hoạt.",
            "Xâm nhập mặn sâu kéo dài nhiều ngày; nguồn nước ngọt trên kênh trục suy giảm nghiêm trọng."
            if is_coastal
            else "Kênh mương nội đồng cạn kiệt nhanh, độ ẩm đất tầng rễ xuống thấp, nguy cơ mất trắng trà lúa muộn.",
        ),
        "D4": (
            "BÁO ĐỘNG ĐỎ (Hạn cực đoan) — ưu tiên hàng đầu là bảo vệ vườn cây lâu năm và nước sinh hoạt.",
            "Mặn xâm nhập rất sâu, hầu hết cống đầu mối phải đóng kín kéo dài; không thể cấp nước tưới đại trà."
            if is_coastal
            else "Khô hạn khắc nghiệt diện rộng, cạn kiệt nguồn nước mặt kéo dài; cần kích hoạt phương án cứu hạn khẩn cấp.",
        ),
    }
    alert_headline, risk_summary = risk_by_tier.get(
        wmo_code,
        ("Chưa đủ dữ liệu cảnh báo.", "Vui lòng theo dõi thêm bản tin từ Đài KTTV địa phương."),
    )

    # 2. Hành động cụ thể theo 4 loại hình canh tác
    actions_map: dict[str, dict[str, list[str]]] = {
        "Lúa": {
            "D0": [
                "Duy trì lịch xuống giống đồng loạt theo khuyến cáo địa phương để né rầy và tận dụng nguồn nước.",
                "Giữ mực nước ruộng hợp lý theo từng giai đoạn sinh trưởng, bón phân cân đối giúp rễ ăn sâu.",
                "Kiểm tra bờ bao, cống bọng nội đồng để sẵn sàng trữ nước khi bước vào mùa khô.",
            ],
            "D1": [
                "Áp dụng ngay kỹ thuật tưới ngập khô xen kẽ (AWD) giúp tiết kiệm 20–30% lượng nước tưới.",
                "Ưu tiên giống lúa ngắn ngày, chịu mặn nhẹ (OM18, Đài Thơm 8); không xuống giống tự phát ngoài vùng đê bao.",
                "Đo độ mặn nước kênh trước khi bơm vào ruộng (đảm bảo < 1‰ ở giai đoạn mạ/trỗ).",
            ],
            "D2": [
                "Ưu tiên toàn bộ nguồn nước ngọt đã trữ để cứu diện tích lúa giai đoạn làm đòng – trỗ bông.",
                "Không xuống giống lúa vụ mới tại các ô bao thiếu nguồn ngọt; cân nhắc chuyển sang cây màu ngắn ngày.",
                "Gia cố bờ ruộng tránh rò rỉ nước, bổ sung phân bón lá chứa Kali/Silic giúp cây lúa cứng cây, chịu hạn.",
            ],
            "D3": [
                "Dừng hoàn toàn việc xuống giống lúa mới ở vùng nguy cơ thiếu nước/mặn sâu.",
                "Thu hoạch sớm các trà lúa đã đạt độ chín 80–85% để giảm thất thoát do khô cháy hoặc nhiễm mặn.",
                "Phối hợp tổ hợp tác bơm chuyền nước luân phiên cho diện tích còn khả năng cứu; chuẩn bị giống chịu mặn (ST24, ST25) cho vụ sau.",
            ],
            "D4": [
                "KHẨN CẤP: Ngưng xuống giống hoàn toàn; tuyệt đối không bơm nước nhiễm mặn (> 2‰) vào ruộng.",
                "Tập trung thu hoạch dứt điểm diện tích lúa chín, giữ ẩm tối thiểu cho vùng trọng điểm theo điều tiết của xã/HTX.",
                "Liên hệ chính quyền địa phương và Trạm Khuyến nông để cập nhật lịch cấp nước hỗ trợ và kế hoạch chuyển đổi vụ tới.",
            ],
        },
        "Cây ăn trái": {
            "D0": [
                "Duy trì chế độ chăm sóc định kỳ, tỉa cành tạo tán thông thoáng và bón phân hữu cơ tăng độ giữ ẩm đất.",
                "Nạo vét mương vườn, kiểm tra hệ thống tưới nhỏ giọt/phun mưa trước cao điểm nắng nóng.",
                "Giữ lớp cỏ thấp hoặc thảm phủ hữu cơ trong vườn để hạn chế bốc hơi nước mặt đất.",
            ],
            "D1": [
                "Tủ gốc bằng rơm rạ, lục bình khô hoặc cỏ khô dày 10–15 cm để giữ ẩm vùng rễ.",
                "Đo độ mặn nước mương vườn trước mỗi lần tưới (sầu riêng, chôm chôm, măng cụt chỉ chịu < 0.5–1‰).",
                "Tranh thủ lấy nước ngọt vào mương vườn khi triều thấp và tưới vào sáng sớm hoặc chiều mát.",
            ],
            "D2": [
                "Cắt tỉa bớt trái non, hoa trái vụ và cành vượt để giảm nhu cầu nước của cây.",
                "Chuyển sang tưới tiết kiệm chu kỳ 3–5 ngày/lần kết hợp phun phân bón lá vi lượng (Canxi-Bo, Kali) chống rụng trái.",
                "Đóng kín cống mương vườn khi độ mặn sông vượt ngưỡng; phủ bạt nilon/túi trữ nước ngọt dự phòng.",
            ],
            "D3": [
                "Ngưng hoàn toàn việc xử lý ra hoa trái vụ; tỉa bỏ phần lớn trái trên cây để ưu tiên giữ sống cây lâu năm.",
                "Sử dụng nguồn nước ngọt trong ao/túi trữ tưới cầm chừng giữ ẩm vùng rễ vào ban đêm giảm bốc hơi.",
                "Che lưới giảm nắng cho vườn cây con, tuyệt đối không bón phân hóa học khi đất đang khô kiệt hoặc nhiễm mặn.",
            ],
            "D4": [
                "KHẨN CẤP: Cắt tỉa mạnh tán lá và bỏ toàn bộ trái non để cứu thân cây đầu dòng (sầu riêng, bưởi, măng cụt).",
                "Huy động bồn/túi trữ nước ngọt tưới nhỏ giọt tối thiểu duy trì sự sống bộ rễ.",
                "Đóng chặt toàn bộ cống vườn ngăn mặn xâm nhập; theo dõi thông báo tiếp nước ngọt tập trung từ địa phương.",
            ],
        },
        "Nuôi trồng thủy sản / Tôm - lúa": {
            "D0": [
                "Duy trì quản lý chất lượng nước ao nuôi (độ mặn, pH, oxy hòa tan) ổn định theo lịch thả giống.",
                "Chủ động gia cố bờ ao, cống cấp – thoát nước và dự phòng ao lắng sẵn sàng cấp nước sạch.",
                "Theo dõi biến động nhiệt độ ngày – đêm để điều chỉnh lượng thức ăn phù hợp.",
            ],
            "D1": [
                "Kiểm tra độ mặn và nhiệt độ nước ao nuôi 2 lần/ngày; nâng mực nước ao lên 1.2–1.5 m để ổn định nhiệt độ.",
                "Chuẩn bị ao lắng trữ nước có độ mặn phù hợp, tránh cấp nước trực tiếp từ kênh khi mặn tăng đột ngột.",
                "Bổ sung vitamin C, khoáng chất và men vi sinh tăng sức đề kháng cho tôm/cá khi thời tiết nắng nóng.",
            ],
            "D2": [
                "Giảm 20–30% lượng thức ăn vào những ngày nắng gắt, tăng cường chạy quạt nước cung cấp oxy ban đêm.",
                "Với mô hình tôm – lúa: kiểm tra độ mặn chặt chẽ (< 15–20‰ tùy giai đoạn tôm), tránh sốc mặn khi thay nước.",
                "Thu tỉa tôm/cá đạt kích cỡ thương phẩm để giảm mật độ nuôi và giảm rủi ro môi trường ao suy giảm.",
            ],
            "D3": [
                "Hạn chế thả giống mới mật độ cao trong giai đoạn nắng nóng kéo dài và độ mặn tăng cao bất thường.",
                "Che lưới lan giảm nhiệt mặt ao, cấp nước bổ sung qua ao lắng vào ban đêm để tránh sốc nhiệt cho vật nuôi.",
                "Chủ động thu hoạch sớm ao nuôi đạt kích cỡ nếu nguồn nước cấp có dấu hiệu cạn kiệt hoặc mặn vượt ngưỡng.",
            ],
            "D4": [
                "KHẨN CẤP: Tạm ngưng thả nuôi mới ở vùng nguồn nước cạn kiệt hoặc độ mặn vượt quá ngưỡng chịu đựng (> 25–30‰).",
                "Thu hoạch khẩn cấp diện tích thủy sản có nguy cơ thiệt hại do cạn nước/sốc nhiệt.",
                "Bảo vệ bờ bao ao lắng, dự trữ nguồn nước sạch cho sinh hoạt và chuẩn bị cải tạo ao chờ mưa đầu mùa.",
            ],
        },
        "Trữ nước sinh hoạt": {
            "D0": [
                "Vệ sinh bồn chứa, lu khạp, ao hồ gia đình để sẵn sàng tích trữ nước mưa và nước ngọt sạch.",
                "Kiểm tra hệ thống đường ống dẫn nước trong nhà nhằm tránh rò rỉ âm thầm gây thất thoát.",
                "Duy trì lịch gieo trồng hoa màu ngắn ngày phù hợp mùa vụ và sử dụng màng phủ giữ ẩm đất.",
            ],
            "D1": [
                "Tranh thủ bơm tích trữ nước ngọt đầy ao gia đình, bồn chứa vào các đợt triều thấp có độ mặn thấp.",
                "Tái sử dụng nước sinh hoạt hợp lý (nước rửa rau dùng tưới cây), hạn chế tưới vào giữa trưa nắng gắt.",
                "Ưu tiên rau màu ngắn ngày chịu hạn tốt (đậu xanh, mè, bắp) và che phủ gốc giữ ẩm.",
            ],
            "D2": [
                "Kiểm tra độ mặn nước giếng/kênh trước khi lấy vào bồn trữ hoặc sử dụng cho sinh hoạt.",
                "Dự trữ nước ngọt sạch đủ dùng tối thiểu 15–30 ngày bằng bồn, túi trữ nước chuyên dụng.",
                "Tập trung nguồn nước cho sinh hoạt và đàn vật nuôi; thu hẹp diện tích hoa màu tốn nhiều nước.",
            ],
            "D3": [
                "Ưu tiên nguồn nước ngọt dự trữ cho ăn uống, sinh hoạt gia đình và chăn nuôi thiết yếu.",
                "Chủ động cập nhật lịch cấp nước sạch từ các điểm cấp nước công cộng của UBND xã/ấp.",
                "Tạm dừng xuống giống mới các loại hoa màu ăn lá cần tưới hàng ngày.",
            ],
            "D4": [
                "KHẨN CẤP: Dành 100% nguồn nước ngọt dự trữ cho nước uống và sinh hoạt thiết yếu của hộ gia đình.",
                "Liên hệ chính quyền địa phương/Trạm cấp nước để tiếp nhận hỗ trợ bồn chứa và lịch tiếp nước ngọt.",
                "Tuyệt đối không dùng nước nhiễm mặn vượt ngưỡng để ăn uống hoặc tưới cây nhạy cảm mặn.",
            ],
        },
    }

    avoid_map: dict[str, dict[str, list[str]]] = {
        "Lúa": {
            "D0": [
                "Tránh xuống giống tự phát lệch lịch khuyến cáo làm tăng nguy cơ thiếu nước cuối vụ.",
                "Tránh bơm nước tràn lan gây lãng phí điện/nhiên liệu và rửa trôi phân bón.",
            ],
            "D1": [
                "Tránh mở rộng diện tích lúa vụ 3 ở khu vực ngoài đê bao hoặc cuối kênh tưới.",
                "Không lấy nước kênh vào ruộng khi chưa kiểm tra độ mặn lúc triều lên.",
            ],
            "D2": [
                "Tránh xuống giống trà lúa mới tại vùng ven biển đang có cảnh báo xâm nhập mặn.",
                "Tránh bón thừa đạm làm cây lúa mềm yếu, tăng nhu cầu thoát hơi nước.",
            ],
            "D3": [
                "Tuyệt đối không bơm nước nhiễm mặn (> 2‰) vào ruộng lúa đang làm đòng – trỗ.",
                "Không cố duy trì diện tích lúa ngoài vùng có khả năng cấp nước cứu hạn.",
            ],
            "D4": [
                "Không xuống giống lúa vụ mới dưới mọi hình thức khi chưa có thông báo có nguồn nước ngọt trở lại.",
                "Không bơm vét cạn kiệt nguồn nước kênh nội đồng dùng chung cho sinh hoạt.",
            ],
        },
        "Cây ăn trái": {
            "D0": [
                "Tránh để mặt đất vườn trống trơn không che phủ khi sắp bước vào mùa khô.",
                "Tránh lạm dụng phân hóa học làm giảm độ tơi xốp và khả năng giữ ẩm của đất.",
            ],
            "D1": [
                "Tránh tưới nước vào buổi trưa nắng gắt gây sốc nhiệt và thất thoát bốc hơi cao.",
                "Không lấy nước mương vườn khi chưa đo độ mặn (đặc biệt với sầu riêng, chôm chôm).",
            ],
            "D2": [
                "Tránh để quá nhiều trái non hoặc kích thích ra hoa trái vụ trong giai đoạn thiếu nước.",
                "Tuyệt đối không tưới nước có độ mặn vượt quá 0.5–1‰ cho cây ăn trái nhạy cảm mặn.",
            ],
            "D3": [
                "Không bón phân hóa học nồng độ cao khi đất đang khô kiệt vì dễ gây cháy rễ.",
                "Tránh mở cống mương vườn lúc triều cường làm mặn tràn vào lưu trữ lâu ngày.",
            ],
            "D4": [
                "Không cố giữ sản lượng trái bằng mọi giá dẫn đến suy kiệt và chết cây lâu năm.",
                "Không dùng nước nhiễm mặn tưới trực tiếp lên tán lá hoặc vùng rễ non.",
            ],
        },
        "Nuôi trồng thủy sản / Tôm - lúa": {
            "D0": [
                "Tránh cấp nước trực tiếp từ kênh ngoài vào ao nuôi mà không qua ao lắng xử lý.",
                "Tránh thả giống vượt mật độ khuyến cáo làm tăng rủi ro thiếu oxy khi nắng nóng.",
            ],
            "D1": [
                "Tránh thay nước đột ngột vào buổi trưa nắng gắt gây sốc nhiệt và sốc độ mặn cho tôm/cá.",
                "Tránh cho ăn dư thừa làm ô nhiễm đáy ao khi mực nước kênh hạ thấp.",
            ],
            "D2": [
                "Tránh thả giống mới mật độ dày khi độ mặn ngoài kênh biến động mạnh theo triều.",
                "Tránh cắt quạt nước vào ban đêm khiến hàm lượng oxy hòa tan giảm sâu.",
            ],
            "D3": [
                "Không cố kéo dài thời gian nuôi khi nguồn nước cấp cạn kiệt hoặc mặn tăng cao bất thường.",
                "Tránh lấy nước từ kênh đang có hiện tượng phú dưỡng, tảo nở hoa hoặc phèn nổi.",
            ],
            "D4": [
                "Không thả nuôi vụ mới ở các ao không chủ động được nguồn nước sạch có độ mặn phù hợp.",
                "Tránh xả thải nước ao nuôi ô nhiễm ra kênh chung đang cạn dòng.",
            ],
        },
        "Trữ nước sinh hoạt": {
            "D0": [
                "Tránh để trống bồn chứa, ao trữ khi vẫn còn nguồn nước ngọt dồi dào cuối mùa mưa.",
                "Tránh sử dụng nước sạch lãng phí vào các hoạt động không thiết yếu.",
            ],
            "D1": [
                "Tránh bơm trữ nước vào thời điểm triều cường khi chưa kiểm tra độ mặn.",
                "Tránh để nước dự trữ hở nắp dễ bốc hơi, nhiễm bẩn hoặc phát sinh lăng quăng.",
            ],
            "D2": [
                "Tránh dùng nước ngọt dự trữ cho sinh hoạt để tưới tràn lan diện tích cây trồng không thiết yếu.",
                "Tránh sử dụng nước giếng/kênh có vị lợ để nấu ăn hoặc pha sữa cho trẻ nhỏ.",
            ],
            "D3": [
                "Tránh tích trữ nước trong dụng cụ không đảm bảo vệ sinh gây rủi ro bệnh đường ruột.",
                "Không tự ý khoan khai thác nước ngầm quá mức gây sụt lún và nhiễm mặn tầng chứa nước.",
            ],
            "D4": [
                "Tuyệt đối không dùng nước nhiễm mặn hoặc nước ao tù chưa xử lý cho ăn uống.",
                "Tránh lãng phí bất kỳ nguồn nước ngọt nào trong thời điểm cấp nước khẩn cấp.",
            ],
        },
    }

    actions = actions_map[ftype].get(
        wmo_code,
        ["Chưa đủ dữ liệu để tạo khuyến nghị hành động cụ thể; vui lòng theo dõi bản tin từ Đài KTTV địa phương."],
    )
    avoid_actions = avoid_map[ftype].get(
        wmo_code,
        ["Tránh đưa ra quyết định xuống giống hoặc lấy nước quy mô lớn khi chưa có bản tin độ mặn tại chỗ."],
    )
    structured = get_structured_recommendations(spei_value, display_prov)

    return {
        "province": display_prov,
        "is_coastal": is_coastal,
        "zone_label": zone_label,
        "farming_type": ftype,
        "wmo_code": wmo_code,
        "wmo_label": wmo_label,
        "has_sufficient_data": has_sufficient_data,
        "alert_headline": alert_headline,
        "risk_summary": risk_summary,
        "immediate_actions": actions,
        "avoid_actions": avoid_actions,
        "water_tip": structured["irrigation_salinity"],
        "disclaimer": DISCLAIMER,
    }
