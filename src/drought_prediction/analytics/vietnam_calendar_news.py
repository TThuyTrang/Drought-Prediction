"""Lịch Vạn Sự Việt Nam (Âm lịch, Can Chi, Tiết khí, Con nước ĐBSCL) và Tin tức Thời tiết/Hạn mặn RSS."""

from __future__ import annotations

import base64
import html
import math
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
NEWS_COVERS_DIR = PROJECT_ROOT / "app" / "assets" / "news_covers"
COVER_FILES: list[str] = [
    "cover_01_irrigation.svg",
    "cover_02_mekong.svg",
    "cover_03_rice.svg",
    "cover_04_orchard.svg",
    "cover_05_enso.svg",
    "cover_06_aquaculture.svg",
]
_IMG_SRC_RE = re.compile(r"""<img[^>]+src=["']([^"']+)["']""", re.IGNORECASE)

# ==============================================================================
# 1. THUẬT TOÁN ÂM LỊCH VIỆT NAM (UTC+7 — HỒ NGỌC ĐỨC), CAN CHI & 24 TIẾT KHÍ
# ==============================================================================
CAN: list[str] = ["Giáp", "Ất", "Bính", "Đinh", "Mậu", "Kỷ", "Canh", "Tân", "Nhâm", "Quý"]
CHI: list[str] = ["Tý", "Sửu", "Dần", "Mão", "Thìn", "Tỵ", "Ngọ", "Mùi", "Thân", "Dậu", "Tuất", "Hợi"]
WEEKDAYS_VI: list[str] = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]

# 24 Tiết khí theo kinh độ Mặt Trời (mỗi 15°, bắt đầu từ 0° = Xuân Phân)
SOLAR_TERMS_24: list[tuple[int, str]] = [
    (0, "Xuân Phân"),
    (15, "Thanh Minh"),
    (30, "Cốc Vũ"),
    (45, "Lập Hạ"),
    (60, "Tiểu Mãn"),
    (75, "Mang Chủng"),
    (90, "Hạ Chí"),
    (105, "Tiểu Thử"),
    (120, "Đại Thử"),
    (135, "Lập Thu"),
    (150, "Xử Thử"),
    (165, "Bạch Lộ"),
    (180, "Thu Phân"),
    (195, "Hàn Lộ"),
    (210, "Sương Giáng"),
    (225, "Lập Đông"),
    (240, "Tiểu Tuyết"),
    (255, "Đại Tuyết"),
    (270, "Đông Chí"),
    (285, "Tiểu Hàn"),
    (300, "Đại Hàn"),
    (315, "Lập Xuân"),
    (330, "Vũ Thủy"),
    (345, "Kinh Trập"),
]


def _jd_from_date(dd: int, mm: int, yy: int) -> int:
    a = (14 - mm) // 12
    y = yy + 4800 - a
    m = mm + 12 * a - 3
    jd = dd + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    if jd < 2299161:
        jd = dd + (153 * m + 2) // 5 + 365 * y + y // 4 - 32083
    return jd


def _new_moon(k: int) -> float:
    t = k / 1236.85
    t2 = t * t
    t3 = t2 * t
    dr = math.pi / 180.0
    jd1 = 2415020.75933 + 29.53058868 * k + 0.0001178 * t2 - 0.000000155 * t3
    jd1 += 0.00033 * math.sin((166.56 + 132.87 * t - 0.009173 * t2) * dr)
    m = 359.2242 + 29.10535608 * k - 0.0000333 * t2 - 0.00000347 * t3
    mpr = 306.0253 + 385.81691806 * k + 0.0107306 * t2 + 0.00001236 * t3
    f = 21.2964 + 390.67050646 * k - 0.0016528 * t2 - 0.00000239 * t3
    c1 = (0.1734 - 0.000393 * t) * math.sin(m * dr) + 0.0021 * math.sin(2 * dr * m)
    c1 -= 0.4068 * math.sin(mpr * dr) + 0.0161 * math.sin(dr * 2 * mpr)
    c1 -= 0.0004 * math.sin(dr * 3 * mpr)
    c1 += 0.0104 * math.sin(dr * 2 * f) - 0.0051 * math.sin(dr * (m + mpr))
    c1 -= 0.0074 * math.sin(dr * (m - mpr)) + 0.0004 * math.sin(dr * (2 * f + m))
    c1 -= 0.0004 * math.sin(dr * (2 * f - m)) - 0.0006 * math.sin(dr * (2 * f + mpr))
    c1 += 0.0010 * math.sin(dr * (2 * f - mpr)) + 0.0005 * math.sin(dr * (2 * mpr + m))
    if t < -11:
        deltat = 0.001 + 0.000839 * t + 0.0002261 * t2 - 0.00000845 * t3 - 0.000000081 * t * t3
    else:
        deltat = -0.000278 + 0.000265 * t + 0.000262 * t2
    return jd1 + c1 - deltat


def _sun_longitude_deg(jdn: float) -> float:
    t = (jdn - 2451545.0) / 36525.0
    t2 = t * t
    dr = math.pi / 180.0
    m = 357.52910 + 35999.05030 * t - 0.0001559 * t2 - 0.00000048 * t * t2
    l0 = 280.46645 + 36000.76983 * t + 0.0003032 * t2
    dl = (1.914600 - 0.004817 * t - 0.000014 * t2) * math.sin(dr * m)
    dl += (0.019993 - 0.000101 * t) * math.sin(dr * 2 * m) + 0.000290 * math.sin(dr * 3 * m)
    l_deg = (l0 + dl) % 360.0
    return l_deg


def _get_sun_longitude_sector(day_number: int, time_zone: float = 7.0) -> int:
    deg = _sun_longitude_deg(day_number - 0.5 - time_zone / 24.0)
    return int(deg // 30.0)


def _get_new_moon_day(k: int, time_zone: float = 7.0) -> int:
    return int(_new_moon(k) + 0.5 + time_zone / 24.0)


def _get_lunar_month_11(yy: int, time_zone: float = 7.0) -> int:
    off = _jd_from_date(31, 12, yy) - 2415021
    k = int(off / 29.530588853)
    nm = _get_new_moon_day(k, time_zone)
    if _get_sun_longitude_sector(nm, time_zone) >= 9:
        nm = _get_new_moon_day(k - 1, time_zone)
    return nm


def _get_leap_month_offset(a11: int, time_zone: float = 7.0) -> int:
    k = int((a11 - 2415021.076998695) / 29.530588853 + 0.5)
    last = 0
    i = 1
    arc = _get_sun_longitude_sector(_get_new_moon_day(k + i, time_zone), time_zone)
    while arc != last and i < 14:
        last = arc
        i += 1
        arc = _get_sun_longitude_sector(_get_new_moon_day(k + i, time_zone), time_zone)
    return i - 1


def solar_to_lunar_vn(dd: int, mm: int, yy: int, time_zone: float = 7.0) -> tuple[int, int, int, bool]:
    """Chuyển đổi Dương lịch sang Âm lịch chuẩn Việt Nam (UTC+7)."""
    day_number = _jd_from_date(dd, mm, yy)
    k = int((day_number - 2415021.076998695) / 29.530588853)
    month_start = _get_new_moon_day(k + 1, time_zone)
    if month_start > day_number:
        month_start = _get_new_moon_day(k, time_zone)
    a11 = _get_lunar_month_11(yy, time_zone)
    b11 = a11
    if a11 >= month_start:
        lunar_year = yy
        a11 = _get_lunar_month_11(yy - 1, time_zone)
    else:
        lunar_year = yy + 1
        b11 = _get_lunar_month_11(yy + 1, time_zone)

    lunar_day = day_number - month_start + 1
    diff = int((month_start - a11) / 29)
    lunar_leap = False
    lunar_month = diff + 11
    if b11 - a11 > 365:
        leap_month_diff = _get_leap_month_offset(a11, time_zone)
        if diff >= leap_month_diff:
            lunar_month = diff + 10
            if diff == leap_month_diff:
                lunar_leap = True
    if lunar_month > 12:
        lunar_month -= 12
    if lunar_month >= 11 and diff < 4:
        lunar_year -= 1
    return lunar_day, lunar_month, lunar_year, lunar_leap


def get_vietnam_calendar_info(target_date: date | None = None) -> dict[str, Any]:
    """Trả về thông tin Lịch Vạn Sự (Dương lịch, Âm lịch, Can Chi, Tiết khí, Con nước ĐBSCL)."""
    d = target_date or datetime.now().date()
    jd = _jd_from_date(d.day, d.month, d.year)
    l_day, l_month, l_year, l_leap = solar_to_lunar_vn(d.day, d.month, d.year, time_zone=7.0)

    year_can_chi = f"{CAN[(l_year + 6) % 10]} {CHI[(l_year + 8) % 12]}"
    day_can_chi = f"{CAN[(jd + 9) % 10]} {CHI[(jd + 1) % 12]}"

    # Tiết khí hiện tại theo kinh độ Mặt Trời (UTC+7)
    sun_deg = _sun_longitude_deg(jd - 0.5 - 7.0 / 24.0)
    term_idx = int(sun_deg // 15.0) % 24
    solar_term = SOLAR_TERMS_24[term_idx][1]

    # Nhịp triều cường – xâm nhập mặn theo lịch Âm ĐBSCL
    if l_day in (1, 2, 3, 4, 29, 30):
        tide_phase = "Triều cường đầu tháng Âm lịch"
        tide_level = "Cảnh báo cao"
        tide_color = "#dc2626"
        tide_bg = "#fef2f2"
        tide_advice = (
            "Đỉnh triều cường đầu tháng dễ đẩy nước mặn lấn sâu vào các cửa sông Tiền, sông Hậu và kênh nội đồng. "
            "Nông hộ ven biển cần đóng cống khi triều lên và đo độ mặn trước khi lấy nước."
        )
    elif l_day in (14, 15, 16, 17, 18):
        tide_phase = "Triều cường rằm (giữa tháng Âm lịch)"
        tide_level = "Cảnh báo cao"
        tide_color = "#ea580c"
        tide_bg = "#fff7ed"
        tide_advice = (
            "Con nước lớn giữa tháng làm biên độ triều tăng mạnh, nguy cơ xâm nhập mặn dâng cao tại 7 tỉnh ven biển ĐBSCL. "
            "Hạn chế lấy nước trực tiếp vào giờ đỉnh triều."
        )
    elif l_day in (7, 8, 9, 10, 11, 22, 23, 24, 25, 26):
        tide_phase = "Con nước kém (Triều thấp)"
        tide_level = "Thuận lợi lấy ngọt"
        tide_color = "#15803d"
        tide_bg = "#f0fdf4"
        tide_advice = (
            "Giai đoạn triều kém, độ mặn tại nhiều cửa sông thường hạ thấp hơn so với kỳ triều cường. "
            "Khuyến nghị tranh thủ kiểm tra độ mặn và bơm trữ nước ngọt vào ao, mương vườn."
        )
    else:
        tide_phase = "Con nước chuyển tiếp"
        tide_level = "Theo dõi thường xuyên"
        tide_color = "#0369a1"
        tide_bg = "#f0f9ff"
        tide_advice = (
            "Mực nước đang chuyển giao giữa kỳ triều thấp và triều cường. "
            "Cần theo dõi lịch đóng mở cống của địa phương và chuẩn bị trữ nước ngọt sớm."
        )

    leap_suffix = " (Nhuận)" if l_leap else ""
    return {
        "solar_weekday": WEEKDAYS_VI[d.weekday()],
        "solar_date_str": d.strftime("%d/%m/%Y"),
        "lunar_day": l_day,
        "lunar_month": l_month,
        "lunar_year": l_year,
        "lunar_date_str": f"Ngày {l_day:02d} tháng {l_month:02d}{leap_suffix} Âm lịch",
        "year_can_chi": year_can_chi,
        "day_can_chi": day_can_chi,
        "solar_term": solar_term,
        "tide_phase": tide_phase,
        "tide_level": tide_level,
        "tide_color": tide_color,
        "tide_bg": tide_bg,
        "tide_advice": tide_advice,
    }


# ==============================================================================
# 2. TIN TỨC THỜI TIẾT, HẠN MẶN & NÔNG NGHIỆP ĐBSCL (RSS + 6 BẢN TIN FALLBACK)
# ==============================================================================
RSS_FEEDS: list[tuple[str, str]] = [
    ("VnExpress Thời sự", "https://vnexpress.net/rss/thoi-su.rss"),
    ("VnExpress Khoa học", "https://vnexpress.net/rss/khoa-hoc.rss"),
    ("VnExpress Đời sống", "https://vnexpress.net/rss/doi-song.rss"),
]

NEWS_KEYWORDS: tuple[str, ...] = (
    "hạn hán",
    "xâm nhập mặn",
    "hạn mặn",
    "đbscl",
    "đồng bằng sông cửu long",
    "mê kông",
    "mekong",
    "mưa lớn",
    "mưa trái mùa",
    "lượng mưa",
    "nắng nóng",
    "triều cường",
    "thủy lợi",
    "el nino",
    "la nina",
    "trồng lúa",
    "vụ lúa",
    "cánh đồng",
    "nông nghiệp",
    "nước ngọt",
    "thời tiết",
    "khí hậu",
    "sạt lở",
    "mùa khô",
    "mùa lũ",
    "bão lũ",
    "cơn bão",
    "áp thấp nhiệt đới",
    "miền tây",
)

EXCLUDED_NEWS_KEYWORDS: tuple[str, ...] = (
    "chứng khoán",
    "cổ phiếu",
    "trái phiếu",
    "ngân hàng",
    "tỷ usd",
    "bán lẻ",
    "green sm",
    "ô tô",
    "bất động sản",
    "vn-index",
    "lãi suất",
    "tỷ giá",
    "vàng sjc",
    "doanh thu",
    "lợi nhuận",
    "niêm yết",
    "startup",
    "triển lãm",
    "quốc phòng",
    "bão chỉ trích",
)

FALLBACK_MEKONG_NEWS: list[dict[str, str]] = [
    {
        "title": "Chủ động vận hành cống ngăn mặn, tích trữ nước ngọt bảo vệ lúa Đông Xuân tại ĐBSCL",
        "source": "Bản tin Tham khảo Thủy lợi ĐBSCL",
        "published": "Cập nhật định kỳ mùa khô",
        "summary": "Các tỉnh ven biển ĐBSCL tăng cường kiểm tra độ mặn theo nhịp triều cường đầu và giữa tháng Âm lịch để đóng mở cống hợp lý.",
        "link": "https://vnexpress.net/chu-de/han-man-o-mien-tay-3130",
        "cover_file": "cover_01_irrigation.svg",
    },
    {
        "title": "Theo dõi diễn biến dòng chảy thượng nguồn Mê Kông và độ trễ 1–2 tháng về hạ lưu",
        "source": "Bản tin Tham khảo Lưu vực Mê Kông",
        "published": "Tư liệu chuyên môn",
        "summary": "Biến động lượng mưa thượng nguồn có tương quan chặt với chỉ số SPEI-3m tại 13 tỉnh ĐBSCL, là tín hiệu cảnh báo sớm quan trọng.",
        "link": "https://www.mrcmekong.org/",
        "cover_file": "cover_02_mekong.svg",
    },
    {
        "title": "Khuyến cáo kỹ thuật tưới ngập khô xen kẽ (AWD) giúp giảm 20–30% nhu cầu nước cho lúa",
        "source": "Bản tin Khuyến nông ĐBSCL",
        "published": "Hướng dẫn canh tác",
        "summary": "Áp dụng tưới tiết kiệm và ưu tiên giống ngắn ngày chịu mặn nhẹ giúp nông hộ giảm thiểu rủi ro khi độ ẩm đất tầng mặt suy giảm.",
        "link": "https://vnexpress.net/tag/dong-bang-song-cuu-long-64348",
        "cover_file": "cover_03_rice.svg",
    },
    {
        "title": "Bảo vệ vườn cây ăn trái đặc sản vùng ven biển trước ngưỡng mặn 0.5–1‰",
        "source": "Bản tin Nông nghiệp Nam Bộ",
        "published": "Khuyến nghị mùa vụ",
        "summary": "Sầu riêng, chôm chôm và măng cụt rất nhạy cảm với độ mặn; nhà vườn cần tủ gốc giữ ẩm và đo mặn mương vườn trước khi tưới.",
        "link": "https://vnexpress.net/tag/xam-nhap-man-412054",
        "cover_file": "cover_04_orchard.svg",
    },
    {
        "title": "Tác động của chu kỳ ENSO (El Niño / La Niña) tới phân bố mưa và mùa kiệt Tây Nam Bộ",
        "source": "Bản tin Khí tượng Thủy văn",
        "published": "Phân tích khí hậu",
        "summary": "Trong các pha El Niño mạnh, nền nhiệt tăng và mưa trái mùa giảm sâu làm tăng bốc thoát hơi tiềm năng và kéo dài đợt hạn mặn.",
        "link": "https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/ensostuff/ONI_v5.php",
        "cover_file": "cover_05_enso.svg",
    },
    {
        "title": "Giải pháp trữ nước sinh hoạt và điều tiết ao lắng cho mô hình Tôm – Lúa vùng bán đảo Cà Mau",
        "source": "Bản tin Thủy sản & Trữ nước",
        "published": "Sổ tay ứng phó hạn mặn",
        "summary": "Nông hộ cần duy trì ao lắng chủ động, dự phòng bồn/túi trữ nước ngọt tối thiểu 15–30 ngày trong các đợt nắng nóng kéo dài.",
        "link": "https://vnexpress.net/rss/thoi-su.rss",
        "cover_file": "cover_06_aquaculture.svg",
    },
]


@lru_cache(maxsize=16)
def load_local_cover_data_uri(cover_filename: str) -> str:
    """Đọc ảnh SVG bìa cục bộ từ `app/assets/news_covers/` sang Data URI (không bao giờ lỗi mạng)."""
    path = NEWS_COVERS_DIR / cover_filename
    if not path.exists():
        path = NEWS_COVERS_DIR / COVER_FILES[0]
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def _pick_cover_for_text(text: str, idx: int = 0) -> str:
    low = text.lower()
    if any(k in low for k in ("tôm", "thủy sản", "ao lắng", "trữ nước")):
        return "cover_06_aquaculture.svg"
    if any(k in low for k in ("cây ăn trái", "sầu riêng", "vườn", "măng cụt")):
        return "cover_04_orchard.svg"
    if any(k in low for k in ("enso", "el nino", "la nina", "nắng nóng", "nhiệt độ")):
        return "cover_05_enso.svg"
    if any(k in low for k in ("thượng nguồn", "mê kông", "mekong", "dòng chảy")):
        return "cover_02_mekong.svg"
    if any(k in low for k in ("lúa", "gạo", "awd", "vụ đông xuân")):
        return "cover_03_rice.svg"
    return COVER_FILES[idx % len(COVER_FILES)]


def extract_rss_image_url(item: ET.Element) -> str | None:
    """Trích xuất URL ảnh đại diện từ thẻ RSS theo ưu tiên: enclosure -> media:content -> img trong description."""
    # 1. Thẻ <enclosure url="..." type="image/...">
    enclosure = item.find("enclosure")
    if enclosure is not None:
        enc_url = (enclosure.attrib.get("url") or "").strip()
        enc_type = (enclosure.attrib.get("type") or "").lower()
        if enc_url and (not enc_type or enc_type.startswith("image/")):
            return enc_url

    # 2. Thẻ <media:content> hoặc <media:thumbnail> (hỗ trợ namespace mrss / media)
    for child in item:
        tag_local = child.tag.split("}")[-1].lower() if "}" in child.tag else child.tag.lower()
        if tag_local in ("content", "thumbnail"):
            m_url = (child.attrib.get("url") or "").strip()
            if m_url:
                return m_url

    # 3. Regex tìm <img src="..."> bên trong <description>
    raw_desc = item.findtext("description") or ""
    unescaped_desc = html.unescape(raw_desc)
    match = _IMG_SRC_RE.search(unescaped_desc)
    if match:
        img_url = match.group(1).strip()
        if img_url.startswith(("http://", "https://")):
            return img_url
    return None


def _clean_html_summary(raw_desc: str, max_len: int = 175) -> str:
    text = re.sub(r"<[^>]+>", " ", raw_desc or "")
    text = html.unescape(" ".join(text.split()))
    if len(text) > max_len:
        return text[: max_len - 1].rstrip() + "…"
    return text


def _format_pub_date(raw_date: str) -> str:
    if not raw_date:
        return "Mới cập nhật"
    try:
        dt = parsedate_to_datetime(raw_date)
        return dt.strftime("%d/%m/%Y %H:%M")
    except Exception:
        return raw_date[:22]


def _hydrate_fallback_items(max_items: int) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for idx, fb in enumerate(FALLBACK_MEKONG_NEWS[:max_items]):
        cover_uri = load_local_cover_data_uri(fb.get("cover_file", COVER_FILES[idx % len(COVER_FILES)]))
        src_label = fb["source"]
        if not src_label.startswith("Cẩm nang / Tham khảo"):
            src_label = f"Cẩm nang / Tham khảo · {src_label}"
        out.append(
            {
                "title": fb["title"],
                "source": src_label,
                "published": fb["published"],
                "summary": fb["summary"],
                "link": fb["link"],
                "image_url": cover_uri,
                "fallback_image_url": cover_uri,
            }
        )
    return out


def fetch_mekong_weather_news(
    max_items: int = 6,
    timeout: float = 4.0,
) -> tuple[list[dict[str, str]], bool]:
    """Lấy tin tức thời tiết/hạn mặn/nông nghiệp từ RSS (lọc chặt từ khóa, loại trừ tin tài chính) + cẩm nang tham khảo."""
    matched: list[dict[str, str]] = []
    seen_titles: set[str] = set()
    any_feed_ok = False
    art_idx = 0

    for source_name, url in RSS_FEEDS:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "DroughtLens-DBSCL/2.0 (+https://droughtlens.local)"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            any_feed_ok = True
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                desc = _clean_html_summary(item.findtext("description") or "")
                pub = _format_pub_date(item.findtext("pubDate") or "")
                if not title or title in seen_titles:
                    continue
                haystack = f"{title} {desc}".lower()
                # Loại trừ triệt để tin tài chính / doanh nghiệp lạc đề
                if any(bad_kw in haystack for bad_kw in EXCLUDED_NEWS_KEYWORDS):
                    continue
                # Bắt buộc khớp ít nhất 1 từ khóa thời tiết / hạn mặn / nông nghiệp ĐBSCL
                if not any(kw in haystack for kw in NEWS_KEYWORDS):
                    continue

                seen_titles.add(title)
                cover_uri = load_local_cover_data_uri(_pick_cover_for_text(haystack, art_idx))
                rss_img = extract_rss_image_url(item)
                art_idx += 1

                matched.append(
                    {
                        "title": title,
                        "source": source_name,
                        "published": pub,
                        "summary": desc or "Nhấn để xem nội dung chi tiết bài viết gốc.",
                        "link": link or url,
                        "image_url": rss_img or cover_uri,
                        "fallback_image_url": cover_uri,
                    }
                )
        except (urllib.error.URLError, TimeoutError, ET.ParseError, OSError):
            continue

    if not any_feed_ok:
        return _hydrate_fallback_items(max_items), False

    combined = matched[:max_items]
    # Nếu sau khi lọc có ít hơn max_items bài RSS liên quan, bổ sung Cẩm nang / Tham khảo ĐBSCL
    if len(combined) < max_items:
        for fb in _hydrate_fallback_items(len(FALLBACK_MEKONG_NEWS)):
            if len(combined) >= max_items:
                break
            if fb["title"] not in seen_titles:
                combined.append(fb)
    return combined[:max_items], bool(matched)

