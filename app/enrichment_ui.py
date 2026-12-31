"""Isolated Streamlit @st.fragment component for opt-in passive eTLD+1 DNS + HTTPS RDAP enrichment."""

from __future__ import annotations

import hashlib
import os

import streamlit as st

from core.contracts import EnrichmentStatus, InputSource
from core.enrichment import PassiveEnricher, parse_enable_flag


def resolve_enrichment_master_switch() -> bool:
    """Read ENABLE_PASSIVE_ENRICHMENT from st.secrets first, then os.environ (default True)."""
    try:
        if "ENABLE_PASSIVE_ENRICHMENT" in st.secrets:
            return parse_enable_flag(st.secrets["ENABLE_PASSIVE_ENRICHMENT"], default=True)
    except Exception:
        # st.secrets raises if no secrets.toml is present locally; fall back cleanly to env.
        pass
    return parse_enable_flag(os.environ.get("ENABLE_PASSIVE_ENRICHMENT"), default=True)


@st.fragment
def render_enrichment_panel(
    *,
    enricher: PassiveEnricher,
    raw_url: str,
    source: InputSource,
    normalized_host: str,
) -> None:
    """Render opt-in passive DNS/RDAP panel inside an isolated fragment.

    Zero external network calls occur until the user explicitly enables the opt-in toggle.
    All external DNS/RDAP strings are rendered strictly via st.text or st.code.
    """
    st.subheader("ตรวจสอบข้อมูลโดเมนเพิ่มเติมแบบ Opt-In (Passive DNS / HTTPS RDAP)")

    master_enabled = resolve_enrichment_master_switch() and enricher.is_enabled()
    if not master_enabled:
        st.info(
            "สถานะ: ปิดใช้งาน (disabled) — ระบบปิดการค้นหา DNS/RDAP ผ่านค่า "
            "ENABLE_PASSIVE_ENRICHMENT=false ผลวิเคราะห์ ML ด้านบนยังคงทำงานแบบออฟไลน์เต็มรูปแบบ"
        )
        return

    st.caption(
        "ประกาศด้านความเป็นส่วนตัว (Privacy Notice): ฟีเจอร์นี้ปิดอยู่เป็นค่าเริ่มต้น "
        "เมื่อเปิดใช้งาน ระบบจะส่งเฉพาะชื่อโดเมนหลัก (eTLD+1) ไปยัง DNS Resolver และเซิร์ฟเวอร์ "
        "HTTPS RDAP ที่อยู่ในรายการอนุญาตเท่านั้น (ไม่ส่งพาธ/พารามิเตอร์ และไม่มีการส่ง HTTP ไปยังเว็บไซต์เป้าหมาย)"
    )

    # Key per analyzed URL so the toggle ALWAYS starts unchecked for every new URL.
    url_digest = hashlib.sha256(f"{source}:{raw_url}".encode()).hexdigest()[:12]
    opt_in = st.toggle(
        "เปิดการค้นหา Passive DNS + Allowlisted HTTPS RDAP สำหรับโดเมนนี้",
        value=False,
        key=f"passive_enrich_optin_{url_digest}",
    )

    if not opt_in:
        st.caption(
            "สถานะ: ปิดอยู่ (disabled) — ยังไม่มีการเชื่อมต่อเครือข่ายภายนอกสำหรับ URL นี้"
        )
        return

    with st.spinner("กำลังค้นหา DNS และ HTTPS RDAP (งบเวลาสูงสุด 2.5 วินาที)..."):
        result = enricher.lookup(raw_url, source=source, user_opted_in=True)

    # Map canonical EnrichmentStatus -> 4 explicit UI states.
    state_labels = {
        "disabled": "ปิดใช้งาน (disabled)",
        "succeeded": "ดึงข้อมูลสำเร็จ (succeeded)",
        "not_found": "ไม่พบข้อมูลหรือไม่รองรับ RDAP (not_found)",
        "unavailable": "ไม่สามารถดึงข้อมูลได้ชั่วคราวหรือถูกบล็อก (unavailable)",
    }
    cache_tag = "จากแคช (Cached)" if result.cached else "ค้นหาใหม่ (Live)"

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("สถานะ UI (UI State)", result.ui_state)
    with col2:
        st.metric("รหัสสถานะ (Status)", result.status.value)
    with col3:
        st.metric(
            "เวลาที่ใช้ (Latency)",
            f"{result.elapsed_ms:.1f} ms",
            delta=cache_tag,
            delta_color="off",
        )

    if result.ui_state == "succeeded":
        st.success(f"{state_labels[result.ui_state]} — {result.note_th or ''}")
    elif result.ui_state == "not_found":
        if result.status == EnrichmentStatus.UNSUPPORTED_TLD:
            st.warning(
                "ข้อจำกัดโดเมน .th / ccTLD (unsupported_tld): "
                f"{result.note_th or ''} ({result.note_en or ''})"
            )
        else:
            st.info(f"{state_labels[result.ui_state]} — {result.note_th or ''}")
    elif result.ui_state == "unavailable":
        st.error(f"{state_labels[result.ui_state]} — {result.note_th or ''}")
    else:
        st.info(f"{state_labels[result.ui_state]} — {result.note_th or ''}")

    # Render untrusted registration metadata strictly with st.text / st.code.
    if result.domain_created_at or result.registrar:
        st.markdown("**ข้อมูลจดทะเบียนจาก HTTPS RDAP (Registration Metadata)**")
        reg_lines: list[str] = []
        if result.domain_created_at:
            reg_lines.append(f"Created At : {result.domain_created_at}")
        if result.registrar:
            reg_lines.append(f"Registrar  : {result.registrar}")
        st.code("\n".join(reg_lines), language=None)

    if result.dns_records:
        st.markdown("**ระเบียน DNS ของโดเมนหลัก eTLD+1 (Public Global IPs Only)**")
        dns_lines: list[str] = []
        for rtype, values in result.dns_records.items():
            for val in values:
                dns_lines.append(f"{rtype:<5} {val}")
        st.code("\n".join(dns_lines), language=None)
    elif result.ui_state in ("succeeded", "not_found") and normalized_host:
        st.text("ไม่พบระเบียน DNS สาธารณะสำหรับโดเมนหลักนี้ (No public DNS records returned).")
