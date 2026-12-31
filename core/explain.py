"""Model-aligned TreeSHAP contribution grouping and Thai/English security indicator localization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from core.contracts import IndicatorDirection, RiskIndicator

# Group correlated lexical features into clear, non-redundant security indicators.
_FEATURE_TO_INDICATOR_GROUP: dict[str, str] = {
    # Host structure & subdomain complexity
    "host_length": "domain_structure",
    "etld1_length": "domain_structure",
    "subdomain_length": "domain_structure",
    "subdomain_depth": "domain_structure",
    "host_label_count": "domain_structure",
    "max_label_length": "domain_structure",
    "tld_length": "domain_structure",
    "is_institutional_tld": "institutional_domain",
    "is_official_brand_root": "institutional_domain",
    "is_clean_docs_subdomain": "cloud_resource_path",
    # IP literals, ports, userinfo
    "is_ip_literal": "ip_or_address_obfuscation",
    "is_shorthand_ip": "ip_or_address_obfuscation",
    "has_non_standard_port": "ip_or_address_obfuscation",
    "has_userinfo": "ip_or_address_obfuscation",
    # IDN / Punycode homograph markers
    "has_punycode_or_idn": "punycode_homograph",
    # TLD & free hosting platforms
    "has_suspicious_tld": "tld_reputation",
    "is_free_hosting_suffix": "free_hosting_platform",
    # Entropy & lexical randomness
    "host_entropy": "host_randomness",
    "host_digit_ratio": "host_randomness",
    "host_hyphen_count": "host_randomness",
    "host_digit_count": "host_randomness",
    "host_max_char_run": "host_randomness",
    "host_vowel_ratio": "host_randomness",
    "host_max_consonant_run": "host_randomness",
    "host_hex_token_ratio": "host_randomness",
    # Credential & brand impersonation signals
    "host_keyword_count": "credential_keywords",
    "path_query_keyword_count": "credential_keywords",
    "brand_in_subdomain": "brand_impersonation",
    "brand_typosquat_etld1": "brand_impersonation",
    "brand_in_path_outside_etld1": "brand_impersonation",
    "has_brand_plus_risk_signal": "brand_impersonation",
    # Path & query complexity / obfuscation
    "path_length": "path_query_structure",
    "path_depth": "path_query_structure",
    "query_length": "path_query_structure",
    "query_param_count": "path_query_structure",
    "path_query_entropy": "path_query_structure",
    "path_query_percent_encoding_ratio": "path_query_structure",
    "path_uppercase_ratio": "path_query_structure",
    "path_digit_ratio": "path_query_structure",
    "path_max_segment_length": "path_query_structure",
    "has_opaque_resource_id_path": "cloud_resource_path",
    "has_suspicious_file_ext": "path_obfuscation",
    "has_redirect_or_obfuscation": "path_obfuscation",
    "has_wp_or_cms_path": "path_obfuscation",
    "has_tilde_in_path": "path_obfuscation",
    # Character N-Gram learned lexical patterns
    "ngram_host_logit": "ngram_host_pattern",
    "ngram_url_logit": "ngram_url_pattern",
}

_GROUP_LABELS: dict[str, tuple[str, str, str, str, str, str]] = {
    # group: (risk_th, risk_en, risk_detail_th, risk_detail_en, prot_th, prot_en)
    "domain_structure": (
        "โครงสร้างโดเมนหรือซับโดเมนซับซ้อน",
        "Complex domain or subdomain structure",
        "ความยาวชื่อโฮสต์หรือระดับซับโดเมนมีลักษณะคล้ายโดเมนฟิชชิงที่สร้างขึ้นเพื่อลวงตา",
        "Hostname length or subdomain depth resembles deceptive phishing structures.",
        "โครงสร้างชื่อโดเมนสั้นและเรียบง่าย",
        "Clean and concise domain structure",
    ),
    "ip_or_address_obfuscation": (
        "ใช้ IP โดยตรง พอร์ตผิดปกติ หรืออักขระ @ ลวง",
        "Direct IP literal, non-standard port, or @ userinfo",
        "URL หลีกเลี่ยงชื่อโดเมนปกติหรือใช้รูปแบบแอดเดรสที่มักพบในการลวง",
        "URL uses raw IP addressing, unusual ports, or @ authority tricks.",
        "ไม่พบการใช้ IP โดยตรงหรืออักขระ @ ลวง",
        "Standard domain addressing without IP or @ tricks",
    ),
    "punycode_homograph": (
        "พบเครื่องหมาย Punycode (xn--) หรืออักขระ IDN",
        "Punycode (xn--) or non-ASCII IDN host detected",
        "โดเมนใช้รหัส Punycode ซึ่งอาจใช้เลียนแบบตัวอักษรของแบรนด์จริง (Homograph)",
        "Hostname contains Punycode or non-ASCII characters often used in homograph attacks.",
        "ไม่พบเครื่องหมาย Punycode หรือการปลอมตัวอักษร IDN",
        "Standard ASCII hostname without Punycode markers",
    ),
    "tld_reputation": (
        "นามสกุลโดเมน (TLD) ที่มักถูกนำไปใช้ในฟิชชิง",
        "Frequently abused top-level domain (TLD)",
        "นามสกุลโดเมนอยู่ในกลุ่มที่สถิติการโจมตีแบบฟิชชิงพบได้บ่อย",
        "Domain suffix falls into a TLD group frequently seen in phishing campaigns.",
        "นามสกุลโดเมน (TLD) อยู่ในกลุ่มปกติ",
        "Common / non-flagged top-level domain (TLD)",
    ),
    "free_hosting_platform": (
        "โฮสต์บนแพลตฟอร์มสาธารณะ/ฟรีโฮสติ้ง",
        "Hosted on a multi-tenant free/SaaS hosting suffix",
        "ผู้โจมตีมักอาศัยแพลตฟอร์มฟรีโฮสติ้งสร้างหน้าล็อกอินปลอมอย่างรวดเร็ว",
        "Attackers frequently abuse multi-tenant hosting suffixes to host phishing pages.",
        "ไม่ได้โฮสต์บนซับโดเมนฟรีโฮสติ้งที่ถูกใช้งานในทางมิชอบบ่อย",
        "Not hosted on a commonly abused free-hosting suffix",
    ),
    "host_randomness": (
        "รูปแบบอักขระในชื่อโฮสต์มีความสุ่มหรือมีตัวเลข/ขีดสูง",
        "Elevated hostname randomness, digits, or hyphens",
        "ค่าเอนโทรปี สัดส่วนตัวเลข หรือเครื่องหมายขีดในชื่อโฮสต์สูงกว่าโดเมนทั่วไป",
        "Character entropy, digit ratio, or hyphenation in the host is elevated.",
        "รูปแบบอักขระในชื่อโฮสต์สม่ำเสมอและอ่านเข้าใจง่าย",
        "Natural hostname character distribution",
    ),
    "credential_keywords": (
        "พบคำสำคัญด้านการยืนยันตัวตนหรือเร่งด่วนใน URL",
        "Credential or urgency keywords in URL",
        "มีคำเช่น login, verify, secure, bank หรือ update ที่มักใช้ล่อให้กรอกรหัสผ่าน",
        "Contains credential or urgency terms (e.g., login, verify, secure, update).",
        "ไม่พบคำล่อให้ยืนยันตัวตนที่ผิดปกติ",
        "No suspicious credential-lure keywords detected",
    ),
    "brand_impersonation": (
        "พบชื่อแบรนด์หรือธนาคารนอกโดเมนหลัก (eTLD+1)",
        "Brand or banking token outside official eTLD+1",
        "พบชื่อแบรนด์/สถาบันการเงินในซับโดเมน พาธ หรือโดเมนผสมที่อาจแอบอ้าง",
        "A known global or Thai brand token appears outside its official registrable domain.",
        "ไม่พบสัญญาณการแอบอ้างชื่อแบรนด์นอกโดเมนหลัก",
        "No off-domain brand impersonation token detected",
    ),
    "path_query_structure": (
        "โครงสร้างพาธและพารามิเตอร์ซับซ้อนหรือถูกเข้ารหัส",
        "Complex or encoded path/query structure",
        "ความยาวพาธ พารามิเตอร์ หรือการเข้ารหัส %XX มีรูปแบบใกล้เคียงลิงก์ฟิชชิงในชุดข้อมูล",
        "Path/query length, parameter count, or percent-encoding aligns with phishing patterns.",
        "โครงสร้างพาธและพารามิเตอร์อยู่ในเกณฑ์ปกติ",
        "Normal path and query structure",
    ),
    "path_obfuscation": (
        "พบรูปแบบไฟล์เป้าหมายหรือพารามิเตอร์เปลี่ยนเส้นทาง (Redirect)",
        "Suspicious file extension or redirect/obfuscation pattern",
        "พาธมีนามสกุลไฟล์ที่มักใช้รันหน้าลวงหรือมีพารามิเตอร์เปลี่ยนเส้นทางที่น่าสงสัย",
        "Path contains a commonly abused script/file extension or redirect parameter.",
        "ไม่พบไฟล์เป้าหมายหรือพารามิเตอร์เปลี่ยนเส้นทางที่น่าสงสัย",
        "No suspicious file extension or redirect obfuscation",
    ),
    "institutional_domain": (
        "ไม่ได้ใช้นามสกุลโดเมนสถาบันหรือหน่วยงานภาครัฐ",
        "Non-institutional / non-government domain suffix",
        "โดเมนไม่ได้อยู่ในกลุ่มนามสกุลจดทะเบียนจำกัดสิทธิ์ เช่น .ac.th, .go.th, .edu, .gov",
        "Domain does not use a restricted institutional/government suffix.",
        "โดเมนสถาบันการศึกษาหรือหน่วยงานภาครัฐที่เชื่อถือได้",
        "Trusted institutional or government domain suffix",
    ),
    "cloud_resource_path": (
        "โครงสร้างพาธไม่ใช่รหัสอ้างอิงเอกสารคลาวด์ทั่วไป",
        "Non-standard cloud resource path structure",
        "พาธไม่ได้มีลักษณะเป็นลิงก์รหัสอ้างอิงเอกสารคลาวด์ที่ปลอดภัย",
        "Path does not match a clean cloud/document resource-ID structure.",
        "รูปแบบพาธรหัสอ้างอิงเอกสาร/คลาวด์ที่ไม่มีคำล่อล็อกอิน",
        "Clean cloud/document resource-ID path without credential lures",
    ),
    "ngram_host_pattern": (
        "รูปแบบชุดอักขระย่อยในชื่อโฮสต์คล้ายโดเมนฟิชชิง",
        "Host character n-gram pattern resembles phishing domains",
        "โมเดลลำดับอักขระ 3-5 ตัวบนชื่อโฮสต์พบรูปแบบที่ปรากฏบ่อยในโดเมนฟิชชิง",
        "Character 3-5 n-gram model on the hostname matches known phishing lexical patterns.",
        "รูปแบบชุดอักขระย่อยในชื่อโฮสต์คล้ายโดเมนปกติ",
        "Host character n-gram pattern aligns with benign domains",
    ),
    "ngram_url_pattern": (
        "รูปแบบชุดอักขระย่อยตลอดทั้ง URL คล้ายลิงก์ฟิชชิง",
        "Full-URL character n-gram pattern resembles phishing URLs",
        "โมเดลลำดับอักขระ 3-5 ตัวตลอดทั้ง URL พบรูปแบบที่สอดคล้องกับลิงก์ฟิชชิงในชุดฝึก",
        "Character 3-5 n-gram model across the full URL matches phishing lexical patterns.",
        "รูปแบบชุดอักขระย่อยตลอดทั้ง URL คล้ายเว็บไซต์ปกติ",
        "Full-URL character n-gram pattern aligns with benign URLs",
    ),
}

_PROTECTIVE_DETAILS: dict[str, tuple[str, str]] = {
    "domain_structure": (
        "ความยาวโฮสต์และระดับซับโดเมนใกล้เคียงเว็บไซต์ทั่วไป ช่วยลดคะแนนความเสี่ยง",
        "Hostname length and subdomain depth resemble benign domains, reducing risk.",
    ),
    "ip_or_address_obfuscation": (
        "ใช้ชื่อโดเมนปกติและไม่พบพอร์ตหรืออักขระลวง ช่วยลดความเสี่ยง",
        "Uses standard hostname addressing without raw IP or @ tricks.",
    ),
    "punycode_homograph": (
        "ใช้ชุดอักขระ ASCII ปกติ ไม่พบสัญญาณปลอมแปลงตัวอักษร",
        "Standard ASCII domain with no Punycode/IDN homograph indicators.",
    ),
    "tld_reputation": (
        "นามสกุลโดเมนไม่ได้อยู่ในกลุ่มความเสี่ยงสูง ช่วยลดคะแนนความเสี่ยง",
        "TLD is outside high-abuse groups, shifting score toward benign.",
    ),
    "free_hosting_platform": (
        "โดเมนไม่ได้อยู่บนซับโดเมนฟรีโฮสติ้งสาธารณะ",
        "Not hosted on a commonly abused multi-tenant free-hosting suffix.",
    ),
    "host_randomness": (
        "สัดส่วนตัวเลข ขีด และค่าความสุ่มในชื่อโดเมนอยู่ในระดับปกติ",
        "Host entropy, digits, and hyphen count stay within benign ranges.",
    ),
    "credential_keywords": (
        "ไม่พบคำที่เกี่ยวกับการขอรหัสผ่านหรือยืนยันตัวตนในจุดเสี่ยง",
        "Absence of credential-lure keywords shifts score toward benign.",
    ),
    "brand_impersonation": (
        "ไม่พบการนำชื่อแบรนด์ดังมาใส่ในซับโดเมนหรือโดเมนผสมที่น่าสงสัย",
        "No off-domain brand token found, reducing impersonation risk.",
    ),
    "path_query_structure": (
        "ความยาวและโครงสร้างพาธ/พารามิเตอร์ช่วยสนับสนุนฝั่งปลอดภัย",
        "Path and query characteristics align with benign patterns in the model.",
    ),
    "path_obfuscation": (
        "ไม่พบการซ่อนพาธหรือตัวแปรเปลี่ยนเส้นทางที่น่าสงสัย",
        "No redirect obfuscation or flagged file extension detected.",
    ),
    "institutional_domain": (
        "นามสกุลโดเมนอยู่ในกลุ่มสถาบันการศึกษาหรือหน่วยงานภาครัฐ (.ac.th/.go.th/.edu/.gov)",
        "Uses a restricted institutional or government TLD (.ac.th/.go.th/.edu/.gov).",
    ),
    "cloud_resource_path": (
        "พาธเป็นรหัสอ้างอิงเอกสารหรือไฟล์คลาวด์โดยไม่มีคำล่อขอรหัสผ่าน ช่วยลดความเสี่ยง",
        "Cloud/document resource-ID path with no credential-lure keywords lowers risk.",
    ),
    "ngram_host_pattern": (
        "ลำดับอักขระ 3-5 ตัวในชื่อโฮสต์มีลักษณะสอดคล้องกับโดเมนเว็บไซต์ปกติ",
        "Hostname character 3-5 n-gram profile aligns strongly with benign domains.",
    ),
    "ngram_url_pattern": (
        "ลำดับอักขระ 3-5 ตัวตลอดทั้ง URL มีลักษณะสอดคล้องกับลิงก์เว็บไซต์ปกติ",
        "Full-URL character 3-5 n-gram profile aligns strongly with benign URLs.",
    ),
}


def build_risk_indicators(
    *,
    feature_values: Mapping[str, float],
    contrib_log_odds: Sequence[float],
    feature_names: Sequence[str],
    platt_slope: float = 1.0,
    top_k: int = 3,
    min_abs_contribution: float = 0.02,
) -> list[RiskIndicator]:
    """Group model-aligned TreeSHAP contributions into top-K risk and top-K protective indicators.

    Scaling each raw TreeSHAP contribution by Platt slope `a` preserves exact additivity
    in calibrated log-odds space: sigmoid(a * (bias + sum(c_i)) + b) == probability.
    """
    if len(contrib_log_odds) != len(feature_names):
        raise ValueError(
            f"Contribution length ({len(contrib_log_odds)}) != feature count ({len(feature_names)})"
        )

    grouped_sums: dict[str, float] = {}
    for name, raw_contrib in zip(feature_names, contrib_log_odds, strict=True):
        group_key = _FEATURE_TO_INDICATOR_GROUP.get(name, "domain_structure")
        scaled = float(raw_contrib) * float(platt_slope)
        grouped_sums[group_key] = grouped_sums.get(group_key, 0.0) + scaled

    risk_groups = sorted(
        ((g, val) for g, val in grouped_sums.items() if val >= min_abs_contribution),
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]

    protective_groups = sorted(
        ((g, val) for g, val in grouped_sums.items() if val <= -min_abs_contribution),
        key=lambda item: item[1],
    )[:top_k]

    indicators: list[RiskIndicator] = []
    for direction, items in (("risk", risk_groups), ("protective", protective_groups)):
        dir_typed: IndicatorDirection = direction  # type: ignore[assignment]
        for group_key, contrib_val in items:
            labels = _GROUP_LABELS.get(group_key)
            if labels is None:
                continue
            risk_th, risk_en, risk_det_th, risk_det_en, prot_th, prot_en = labels
            if dir_typed == "risk":
                label_th, label_en = risk_th, risk_en
                detail_th, detail_en = _contextualize_risk_detail(
                    group_key, feature_values, risk_det_th, risk_det_en
                )
            else:
                label_th, label_en = prot_th, prot_en
                detail_th, detail_en = _PROTECTIVE_DETAILS.get(
                    group_key,
                    ("ปัจจัยนี้ช่วยลดความเสี่ยงตามโมเดล", "This factor lowers predicted risk."),
                )

            indicators.append(
                RiskIndicator(
                    feature_group=group_key,
                    direction=dir_typed,
                    contribution_log_odds=round(contrib_val, 4),
                    label_th=label_th,
                    label_en=label_en,
                    detail_th=detail_th,
                    detail_en=detail_en,
                )
            )
    return indicators


def _contextualize_risk_detail(
    group_key: str,
    fv: Mapping[str, float],
    default_th: str,
    default_en: str,
) -> tuple[str, str]:
    """Add numeric feature context (never echoing raw URLs) to risk explanations."""
    if group_key == "domain_structure":
        host_len = int(fv.get("host_length", 0))
        sub_depth = int(fv.get("subdomain_depth", 0))
        return (
            f"ชื่อโฮสต์ยาว {host_len} ตัวอักษร และมีซับโดเมนลึก {sub_depth} ระดับ",
            f"Hostname is {host_len} chars long with subdomain depth {sub_depth}.",
        )
    if group_key == "host_randomness":
        entropy = fv.get("host_entropy", 0.0)
        digits = int(fv.get("host_digit_count", 0))
        hyphens = int(fv.get("host_hyphen_count", 0))
        return (
            f"ค่าเอนโทรปีของโฮสต์ {entropy:.2f} บิต (ตัวเลข {digits} ตัว, ขีด {hyphens} ตัว)",
            f"Host Shannon entropy is {entropy:.2f} bits ({digits} digits, {hyphens} hyphens).",
        )
    if group_key == "credential_keywords":
        host_kw = int(fv.get("host_keyword_count", 0))
        path_kw = int(fv.get("path_query_keyword_count", 0))
        total_kw = host_kw + path_kw
        if total_kw > 0:
            return (
                f"พบคำสำคัญที่เกี่ยวกับการยืนยันตัวตน/ความเร่งด่วน {total_kw} จุดใน URL",
                f"Detected {total_kw} credential/urgency keyword match(es) in the URL.",
            )
    if group_key == "path_query_structure":
        path_len = int(fv.get("path_length", 0))
        query_len = int(fv.get("query_length", 0))
        return (
            f"ความยาวพาธ {path_len} ตัวอักษร และพารามิเตอร์ยาว {query_len} ตัวอักษร",
            f"Path length is {path_len} chars with query string length {query_len} chars.",
        )
    return default_th, default_en
