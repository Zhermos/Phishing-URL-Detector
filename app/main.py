"""Thin Streamlit entry point for the Modular Binary Phishing URL Detector."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when launched via `streamlit run app/main.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.enrichment_ui import (  # noqa: E402
    render_enrichment_panel,
    resolve_enrichment_master_switch,
)
from app.samples import get_demo_samples  # noqa: E402
from app.theme import apply_theme  # noqa: E402
from core.contracts import InputSource, UrlDetectionResult, UrlInput  # noqa: E402
from core.detector import ModelCompatibilityError, UrlDetector  # noqa: E402
from core.enrichment import PassiveEnricher  # noqa: E402

_ARTIFACTS_DIR = _REPO_ROOT / "artifacts"
_MODEL_PATH = _ARTIFACTS_DIR / "model.txt"
_META_PATH = _ARTIFACTS_DIR / "model_meta.json"
_EVAL_REPORT_PATH = _ARTIFACTS_DIR / "eval_report.json"


@st.cache_resource(show_spinner=False)
def get_detector() -> UrlDetector:
    """Load the single-threaded LightGBM Booster once per server process."""
    return UrlDetector.load(_MODEL_PATH, _META_PATH)


@st.cache_resource(show_spinner=False)
def get_enricher(master_enabled: bool) -> PassiveEnricher:
    """Hold process-level LRU TTL cache, semaphore, and RDAP host circuit breaker."""
    return PassiveEnricher(enabled=master_enabled)


@st.cache_data(show_spinner=False)
def load_eval_report() -> dict[str, Any] | None:
    if not _EVAL_REPORT_PATH.is_file():
        return None
    data: dict[str, Any] = json.loads(_EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    return data


def _render_verdict_section(result: UrlDetectionResult, *, decision_threshold: float) -> None:
    if result.error_code is not None:
        st.error(
            f"ไม่สามารถวิเคราะห์ URL ได้ ({result.error_code})\n\n"
            f"- ภาษาไทย: {result.error_message_th}\n"
            f"- English: {result.error_message_en}"
        )
        return

    threshold_pct = decision_threshold * 100.0
    if result.risk_tier == "high":
        st.error(
            f"ผลการวิเคราะห์: มีความเสี่ยงสูงว่าเป็น Phishing — ความเสี่ยงสูง (High) "
            f"(Decision Threshold: {threshold_pct:.1f}%)"
        )
    elif result.risk_tier == "medium":
        st.warning(
            f"ผลการวิเคราะห์: น่าสงสัย / ควรตรวจสอบเพิ่มเติม (Suspicious) — ความเสี่ยงปานกลาง (Medium) "
            f"(Decision Threshold: {threshold_pct:.1f}%)"
        )
    else:
        st.success(
            f"ผลการวิเคราะห์: มีแนวโน้มปลอดภัย (Benign) — ความเสี่ยงต่ำ (Low) "
            f"(Decision Threshold: {threshold_pct:.1f}%)"
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("ความน่าจะเป็น Phishing", f"{result.probability * 100:.1f}%")
    with c2:
        st.metric("ระดับความเสี่ยง (Risk Tier)", result.risk_tier.upper())
    with c3:
        st.metric("เวลาประมวลผล (Offline)", f"{result.inference_ms:.2f} ms")
    with c4:
        st.metric("เวอร์ชันโมเดล", result.model_version)

    # Strictly non-clickable defanged URL rendering via st.code / st.text.
    st.markdown("**URL ที่วิเคราะห์ (Defanged / ไม่สามารถคลิกได้เพื่อความปลอดภัย)**")
    st.code(result.defanged_url, language=None)
    st.text(f"Normalized Host: {result.normalized_host}")

    st.subheader("คำอธิบายปัจจัยจากโมเดล (Model-Aligned TreeSHAP Explanations)")
    st.caption(
        "หมายเหตุ: ค่าตัวเลขด้านล่างคือผลกระทบในหน่วย Calibrated Log-Odds จาก TreeSHAP ของ LightGBM "
        "(บวก = ดันคะแนนไปฝั่ง Phishing, ลบ = ดันคะแนนไปฝั่งปลอดภัย) ไม่ใช่เปอร์เซ็นต์ความน่าจะเป็นแบบบวกตรง"
    )

    risk_items = [ind for ind in result.indicators if ind.direction == "risk"]
    prot_items = [ind for ind in result.indicators if ind.direction == "protective"]

    col_risk, col_prot = st.columns(2)
    with col_risk:
        st.markdown("**ปัจจัยเพิ่มความเสี่ยง (Risk-Increasing Drivers)**")
        if not risk_items:
            st.info("ไม่พบปัจจัยเพิ่มความเสี่ยงที่เด่นชัดสำหรับ URL นี้")
        for ind in risk_items:
            with st.container(border=True):
                st.markdown(f"**{ind.label_th}** (`+{ind.contribution_log_odds:.3f}` log-odds)")
                st.caption(ind.label_en)
                st.text(ind.detail_th)
                st.caption(ind.detail_en)

    with col_prot:
        st.markdown("**ปัจจัยลดความเสี่ยง (Protective Drivers)**")
        if not prot_items:
            st.info("ไม่พบปัจจัยฝั่งปลอดภัยที่เด่นชัดสำหรับ URL นี้")
        for ind in prot_items:
            with st.container(border=True):
                st.markdown(f"**{ind.label_th}** (`{ind.contribution_log_odds:.3f}` log-odds)")
                st.caption(ind.label_en)
                st.text(ind.detail_th)
                st.caption(ind.detail_en)

    if result.indicators:
        chart_df = pd.DataFrame(
            [
                {
                    "ปัจจัย": ind.label_th,
                    "ผลกระทบ (Log-Odds)": ind.contribution_log_odds,
                    "ทิศทาง": "เพิ่มความเสี่ยง (Phishing)"
                    if ind.direction == "risk"
                    else "ลดความเสี่ยง (Benign)",
                }
                for ind in result.indicators
            ]
        )
        bars = (
            alt.Chart(chart_df)
            .mark_bar(size=22, cornerRadiusEnd=4)
            .encode(
                x=alt.X("ผลกระทบ (Log-Odds):Q", title="ผลกระทบต่อคะแนน (Calibrated Log-Odds)"),
                y=alt.Y(
                    "ปัจจัย:N",
                    sort="-x",
                    title=None,
                    axis=alt.Axis(labelLimit=340, labelPadding=10, labelOverlap=False),
                ),
                color=alt.Color(
                    "ทิศทาง:N",
                    scale=alt.Scale(
                        domain=["เพิ่มความเสี่ยง (Phishing)", "ลดความเสี่ยง (Benign)"],
                        range=["#DC2626", "#0F766E"],
                    ),
                    legend=alt.Legend(orient="bottom", title=None, padding=12),
                ),
                tooltip=["ปัจจัย", "ทิศทาง", "ผลกระทบ (Log-Odds)"],
            )
        )
        zero_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(
            color="#94A3B8", strokeWidth=1
        ).encode(x="x:Q")
        chart = (bars + zero_rule).properties(
            height=alt.Step(44),
            title=alt.TitleParams("กราฟสรุปปัจจัยหลักของ URL นี้", offset=16),
        )
        st.altair_chart(chart, width="stretch", theme=None)


def _render_analyzer_tab(detector: UrlDetector, enricher: PassiveEnricher) -> None:
    benign_samples, phishing_samples = get_demo_samples()

    st.markdown(
        "วางลิงก์ที่ต้องการตรวจสอบด้านล่าง หรือเลือกตัวอย่าง URL ที่คัดสรรไว้ "
        "ระบบประมวลผลด้วยโมเดล LightGBM แบบ **ออฟไลน์ 100%** โดยไม่ส่งคำขอ HTTP ไปยังเว็บไซต์ปลายทาง"
    )

    with st.expander("ตัวอย่าง URL ทดสอบแบบคลิกเดียว (One-Click Curated Samples)", expanded=True):
        st.caption("ตัวอย่างเว็บไซต์ปลอดภัย (ไทยและสากล — เก็บแบบ Defanged และแปลงกลับภายในเฉพาะตอนคำนวณ)")
        b_cols = st.columns(len(benign_samples))
        for col, sample in zip(b_cols, benign_samples, strict=True):
            if col.button(sample.title_th, key=sample.sample_id, use_container_width=True):
                st.session_state["active_raw_url"] = sample.defanged_url
                st.session_state["active_source"] = "sample"
                st.session_state["input_box_text"] = sample.defanged_url

        st.caption("ตัวอย่างรูปแบบ URL ฟิชชิงสมัยใหม่ (รูปแบบจำลองไม่ชี้ไปยังเว็บอันตรายจริง)")
        p_cols = st.columns(len(phishing_samples))
        for col, sample in zip(p_cols, phishing_samples, strict=True):
            if col.button(sample.title_th, key=sample.sample_id, use_container_width=True):
                st.session_state["active_raw_url"] = sample.defanged_url
                st.session_state["active_source"] = "sample"
                st.session_state["input_box_text"] = sample.defanged_url

    with st.form("url_analyzer_form", clear_on_submit=False):
        user_url = st.text_input(
            "กรอก URL ที่ต้องการวิเคราะห์ (สูงสุด 2,048 ตัวอักษร)",
            value=st.session_state.get("input_box_text", ""),
            placeholder="เช่น https://www.bu.ac.th/th หรือ example-verify.xyz/login",
        )
        submitted = st.form_submit_button("วิเคราะห์ URL (Analyze)", type="primary")

    if submitted:
        st.session_state["active_raw_url"] = user_url
        # If user pressed Analyze on an unmodified sample string still containing hxxp/[.], keep user mode
        # unless it matches a known curated sample exactly.
        known_sample_urls = {s.defanged_url for s in benign_samples + phishing_samples}
        st.session_state["active_source"] = "sample" if user_url in known_sample_urls else "user"
        st.session_state["input_box_text"] = user_url

    active_url = st.session_state.get("active_raw_url")
    active_source: InputSource = st.session_state.get("active_source", "user")

    if active_url is not None:
        result = detector.analyze(UrlInput(raw_url=active_url, source=active_source))
        st.divider()
        _render_verdict_section(result, decision_threshold=detector.decision_threshold)
        if result.error_code is None:
            st.divider()
            render_enrichment_panel(
                enricher=enricher,
                raw_url=active_url,
                source=active_source,
                normalized_host=result.normalized_host,
            )


def _render_evaluation_tab(report: dict[str, Any] | None) -> None:
    if report is None:
        st.warning(
            "ยังไม่มีไฟล์ artifacts/eval_report.json กรุณารัน pipeline/prepare_data.py, "
            "pipeline/train.py และ pipeline/evaluate.py ก่อน"
        )
        return

    grouped = report["grouped_test_metrics"]
    rand_cmp = report["random_split_comparison"]
    rand_test = rand_cmp["lgbm_random_test"]
    baseline = report["baseline_comparison"]["tfidf_logreg_grouped_test"]
    artifact = report["artifact_metrics"]
    overlap = report["split_integrity"]["grouped_split_overlap_assertions"]
    leakage = report["split_integrity"]["random_split_leakage_stats"]
    sanity = report["sanity_benchmark"]

    st.subheader("สรุปผลการประเมินบนชุดทดสอบแบบแยกโดเมน (eTLD+1 Domain-Grouped Test)")
    total_mb = artifact.get("total_artifact_size_mb", artifact["model_size_mb"])
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("PR-AUC (Grouped)", f"{grouped['pr_auc']:.4f}")
    k2.metric("F1 Score", f"{grouped['f1']:.4f}")
    k3.metric("Recall @ 5% FPR", f"{grouped['recall_at_5pct_fpr'] * 100:.1f}%")
    k4.metric("ECE (Calibration)", f"{grouped['ece']:.4f}")
    k5.metric("ขนาดไฟล์โมเดล", f"{total_mb:.2f} MB")

    st.info(
        f"การตรวจสอบ Domain Leakage: จำนวนโดเมนหลัก (eTLD+1 / IP) ที่ซ้ำกันระหว่าง Train/Val/Test = "
        f"**{overlap['train_val_overlap_groups']} / {overlap['train_test_overlap_groups']} / "
        f"{overlap['val_test_overlap_groups']}** (แยกโดเมนขาด 100%) — "
        f"เทียบกับการแบ่งแบบสุ่ม (Random Split) ที่มีข้อมูลทดสอบถึง "
        f"**{leakage['leaked_test_row_pct']:.1f}%** ซ้ำโดเมนกับชุดฝึก!"
    )

    # 1) Random vs. eTLD+1 Domain-Grouped Split Comparison Chart
    cmp_df = pd.DataFrame(
        [
            {"การแบ่งชุดข้อมูล": "Random Split (รั่วไหลโดเมน)", "ตัวชี้วัด": "PR-AUC", "ค่า": rand_test["pr_auc"]},
            {"การแบ่งชุดข้อมูล": "Random Split (รั่วไหลโดเมน)", "ตัวชี้วัด": "F1 Score", "ค่า": rand_test["f1"]},
            {"การแบ่งชุดข้อมูล": "Random Split (รั่วไหลโดเมน)", "ตัวชี้วัด": "Recall@5%FPR", "ค่า": rand_test["recall_at_5pct_fpr"]},
            {"การแบ่งชุดข้อมูล": "eTLD+1 Grouped (ไม่รั่วไหล)", "ตัวชี้วัด": "PR-AUC", "ค่า": grouped["pr_auc"]},
            {"การแบ่งชุดข้อมูล": "eTLD+1 Grouped (ไม่รั่วไหล)", "ตัวชี้วัด": "F1 Score", "ค่า": grouped["f1"]},
            {"การแบ่งชุดข้อมูล": "eTLD+1 Grouped (ไม่รั่วไหล)", "ตัวชี้วัด": "Recall@5%FPR", "ค่า": grouped["recall_at_5pct_fpr"]},
            {"การแบ่งชุดข้อมูล": "Baseline TF-IDF (Grouped)", "ตัวชี้วัด": "PR-AUC", "ค่า": baseline["pr_auc"]},
            {"การแบ่งชุดข้อมูล": "Baseline TF-IDF (Grouped)", "ตัวชี้วัด": "F1 Score", "ค่า": baseline["f1"]},
            {"การแบ่งชุดข้อมูล": "Baseline TF-IDF (Grouped)", "ตัวชี้วัด": "Recall@5%FPR", "ค่า": baseline["recall_at_5pct_fpr"]},
        ]
    )
    cmp_chart = (
        alt.Chart(cmp_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("ตัวชี้วัด:N", title=None),
            xOffset="การแบ่งชุดข้อมูล:N",
            y=alt.Y("ค่า:Q", scale=alt.Scale(domain=[0, 1.0]), title="คะแนน (0.0 - 1.0)"),
            color=alt.Color(
                "การแบ่งชุดข้อมูล:N",
                scale=alt.Scale(range=["#D97706", "#0F766E", "#64748B"]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["การแบ่งชุดข้อมูล", "ตัวชี้วัด", alt.Tooltip("ค่า:Q", format=".4f")],
        )
        .properties(
            height=340,
            title=alt.TitleParams(
                "เปรียบเทียบ Random Split vs. eTLD+1 Domain-Grouped Split และ Baseline",
                offset=16,
            ),
        )
    )
    st.altair_chart(cmp_chart, width="stretch", theme=None)

    # 2) Confusion Matrix & PR Curve side-by-side
    col_cm, col_pr = st.columns(2)
    with col_cm:
        cm = grouped["confusion_matrix"]
        cm_df = pd.DataFrame(
            [
                {
                    "ค่าจริง": "Benign (จริง)",
                    "ทำนาย": "ทำนาย Benign",
                    "จำนวน": cm["tn"],
                    "ป้ายกำกับ": f"TN: {cm['tn']:,}",
                },
                {
                    "ค่าจริง": "Benign (จริง)",
                    "ทำนาย": "ทำนาย Phishing",
                    "จำนวน": cm["fp"],
                    "ป้ายกำกับ": f"FP: {cm['fp']:,}",
                },
                {
                    "ค่าจริง": "Phishing (จริง)",
                    "ทำนาย": "ทำนาย Benign",
                    "จำนวน": cm["fn"],
                    "ป้ายกำกับ": f"FN: {cm['fn']:,}",
                },
                {
                    "ค่าจริง": "Phishing (จริง)",
                    "ทำนาย": "ทำนาย Phishing",
                    "จำนวน": cm["tp"],
                    "ป้ายกำกับ": f"TP: {cm['tp']:,}",
                },
            ]
        )
        base_cm = alt.Chart(cm_df).encode(
            x=alt.X(
                "ทำนาย:N",
                sort=["ทำนาย Benign", "ทำนาย Phishing"],
                title="ผลการทำนาย (Predicted)",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y(
                "ค่าจริง:N",
                sort=["Benign (จริง)", "Phishing (จริง)"],
                title="ป้ายกำกับจริง (Actual)",
            ),
        )
        heat = base_cm.mark_rect(cornerRadius=6).encode(
            color=alt.Color("จำนวน:Q", scale=alt.Scale(scheme="tealblues"), legend=None),
            tooltip=["ค่าจริง", "ทำนาย", "ป้ายกำกับ", "จำนวน"],
        )
        text = base_cm.mark_text(fontSize=15, fontWeight=700).encode(
            text="ป้ายกำกับ:N",
            color=alt.condition(
                alt.datum.จำนวน > (cm["tn"] + cm["tp"]) / 4,
                alt.value("white"),
                alt.value("#0F172A"),
            ),
        )
        st.altair_chart(
            (heat + text).properties(
                height=310,
                title=alt.TitleParams("Confusion Matrix (eTLD+1 Test Split)", offset=16),
            ),
            width="stretch",
            theme=None,
        )

    with col_pr:
        pr_df = pd.DataFrame(report["pr_curve_grouped_test"])
        pr_chart = (
            alt.Chart(pr_df)
            .mark_line(color="#0F766E", strokeWidth=3)
            .encode(
                x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1]), title="Recall"),
                y=alt.Y("precision:Q", scale=alt.Scale(domain=[0, 1]), title="Precision"),
                tooltip=[
                    alt.Tooltip("recall:Q", format=".3f"),
                    alt.Tooltip("precision:Q", format=".3f"),
                    alt.Tooltip("threshold:Q", format=".3f"),
                ],
            )
            .properties(
                height=310,
                title=alt.TitleParams(
                    f"Precision-Recall Curve (PR-AUC = {grouped['pr_auc']:.4f})",
                    offset=16,
                ),
            )
        )
        st.altair_chart(pr_chart, width="stretch", theme=None)

    # 3) Calibration Reliability Diagram & Metrics
    st.subheader("การสอบเทียบความน่าจะเป็น (Calibration & Platt Scaling)")
    cal_val = report["calibration_comparison_val"]
    cal_c1, cal_c2, cal_c3, cal_c4 = st.columns(4)
    cal_c1.metric("วิธีที่เลือก (Selected)", report["calibration"]["method"].upper())
    cal_c2.metric("Test Brier Score", f"{grouped['brier_score']:.4f}")
    cal_c3.metric("Test Log Loss", f"{grouped['log_loss']:.4f}")
    cal_c4.metric(
        "Platt (a, b)",
        f"{report['calibration']['a']:.2f}, {report['calibration']['b']:.2f}",
    )

    rel_df = pd.DataFrame(report["reliability_bins_grouped_test"])
    if not rel_df.empty:
        diag_df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
        ideal = (
            alt.Chart(diag_df)
            .mark_line(strokeDash=[5, 5], color="#94A3B8")
            .encode(x="x:Q", y="y:Q")
        )
        actual = (
            alt.Chart(rel_df)
            .mark_line(point=True, color="#0F766E", strokeWidth=2.5)
            .encode(
                x=alt.X("mean_predicted:Q", scale=alt.Scale(domain=[0, 1]), title="ค่าเฉลี่ยความน่าจะเป็นที่ทำนาย"),
                y=alt.Y("fraction_positive:Q", scale=alt.Scale(domain=[0, 1]), title="สัดส่วน Phishing จริงในกลุ่ม"),
                tooltip=["bin_label", "mean_predicted", "fraction_positive", "count"],
            )
        )
        st.altair_chart(
            (ideal + actual).properties(
                height=300,
                title=alt.TitleParams("Reliability Diagram (Test Split)", offset=16),
            ),
            width="stretch",
            theme=None,
        )

    st.caption(
        f"ผล Validation Calibration: Raw ECE = {cal_val['raw']['ece']:.4f} vs. "
        f"Platt ECE = {cal_val['platt']['ece']:.4f}"
    )

    # 4) Feature-Group Ablation Table
    st.subheader("การทดลองตัดกลุ่มคุณลักษณะและลดอคติโครงสร้าง (Feature-Group & Reweighting Ablation)")
    st.caption(
        "ข้อค้นพบสำคัญจากชุดข้อมูล Kaggle: 99.9% ของ URL ปลอดภัยมีพาธ/เครื่องหมาย '/' "
        "ในขณะที่ ~26% ของ URL ฟิชชิงเป็นโดเมนเปล่าไม่มีพาธ จึงทำให้โมเดล TF-IDF แบบดิบได้ PR-AUC สูงส่วนหนึ่งจากการจับรูปแบบโดเมนเปล่า "
        "ตารางด้านล่างเปรียบเทียบการตัดกลุ่มพาธและการถ่วงน้ำหนักตามช่วงความยาวพาธระหว่างการฝึก (In-Training Propensity Reweighting)"
    )
    ablation_df = pd.DataFrame(report["ablation_table"])
    st.dataframe(ablation_df, use_container_width=True, hide_index=True)

    # 5) Curated Modern Sanity Benchmark with 95% Wilson CI
    st.subheader("ชุดทดสอบความสมเหตุสมผลสมัยใหม่ (Curated Sanity Benchmark & 95% Wilson CI)")
    b_fpr = sanity["benign_fpr"]
    p_tpr = sanity["phishing_tpr"]
    s1, s2 = st.columns(2)
    s1.metric(
        f"Modern Benign FPR ({sanity['benign_false_positives']}/{sanity['n_benign']})",
        f"{b_fpr['rate'] * 100:.1f}%",
        help=f"95% Wilson CI: [{b_fpr['ci_low'] * 100:.1f}%, {b_fpr['ci_high'] * 100:.1f}%]",
    )
    s1.caption(
        f"95% Wilson CI: [{b_fpr['ci_low'] * 100:.1f}%, {b_fpr['ci_high'] * 100:.1f}%] "
        "(รายงานช่วงความเชื่อมั่นแทนการอ้างอิง FPR ระดับโลกจากตัวอย่างขนาดจำกัด)"
    )
    s2.metric(
        f"Modern Phishing Pattern TPR ({sanity['phishing_true_positives']}/{sanity['n_phishing']})",
        f"{p_tpr['rate'] * 100:.1f}%",
        help=f"95% Wilson CI: [{p_tpr['ci_low'] * 100:.1f}%, {p_tpr['ci_high'] * 100:.1f}%]",
    )
    s2.caption(
        f"95% Wilson CI: [{p_tpr['ci_low'] * 100:.1f}%, {p_tpr['ci_high'] * 100:.1f}%]"
    )

    cat_df = pd.DataFrame(sanity["category_breakdown"])
    st.dataframe(cat_df, use_container_width=True, hide_index=True)

    if sanity["misclassified_samples"]:
        with st.expander(
            f"รายการตัวอย่างใน Sanity Benchmark ที่ทำนายคลาดเคลื่อน ({len(sanity['misclassified_samples'])} รายการ)"
        ):
            for m in sanity["misclassified_samples"]:
                st.code(
                    f"[{m['category']}] expected={m['expected']} predicted={m['predicted']} "
                    f"p={m['probability']:.3f} | {m['defanged_url']}",
                    language=None,
                )

    # 6) Threat Model & Documented URL-Only Limitations
    st.subheader("ขอบเขตภัยคุกคามและข้อจำกัดที่ระบุอย่างตรงไปตรงมา (Threat Model & Limitations)")
    prov = report["dataset_provenance"]
    st.markdown(
        f"""
- **ความแตกต่างของสัดส่วนข้อมูลจริง (Base-Rate Shift):** ความน่าจะเป็นที่ผ่านการสอบเทียบสะท้อนสัดส่วน Phishing ของชุดข้อมูล Kaggle (`sid321axn/malicious-urls-dataset`, หลังกรองเฉพาะ `phishing`/`benign` เหลือ `{prov['final_unique_rows']:,}` URL ที่ไม่ซ้ำกัน, ลบคู่ที่ป้ายกำกับขัดแย้ง `{prov['conflict_urls_dropped']:,}` รายการ) ไม่ใช่สัดส่วนการโจมตีจริงในเครือข่ายองค์กร
- **ข้อจำกัดของการวิเคราะห์เฉพาะข้อความ URL (URL-Only Blind Spots):** โมเดลไม่ได้ดึงเนื้อหา HTML, DOM, หน้าฟอร์มกรอกรหัสผ่าน หรือ SSL Certificate ของเว็บเป้าหมาย ดังนั้นเว็บไซต์จริงที่ถูกแฮ็ก หรือหน้าฟิชชิงที่สร้างบนบริการ SaaS ยอดนิยม (เช่น Google Forms, Notion) จึงยังคงตรวจจับได้ยากจาก URL เพียงอย่างเดียว
- **ความต่างของตัวแยกวิเคราะห์ URL (Parser Differentials):** ระบบใช้ `urllib.parse` แบบเชิงเส้นพร้อมตัวตรวจจับ IP ย่อส่วน, Control/Bidi และการปฏิเสธ URL ที่ยาวเกิน `2,048` ตัวอักษร แต่อาจแตกต่างจาก WHATWG URL parser ของเว็บเบราว์เซอร์บางกรณี
- **ความครอบคลุม RDAP ของโดเมนไทย (`.th` / `.co.th`):** โดเมนระดับประเทศ `.th` ยังไม่มีปลายทาง IANA HTTPS RDAP มาตรฐาน ระบบจึงระบุสถานะ `unsupported_tld` อย่างชัดเจนแทนการคาดเดาอายุโดเมน
- **ความเป็นส่วนตัวของ Passive Enrichment:** เมื่อผู้ใช้กดเปิดการค้นหา DNS/RDAP ระบบจะส่งเฉพาะ `eTLD+1` ไปยังตัวแปลงชื่อและ RDAP ที่อนุญาตเท่านั้น และห้ามส่ง HTTP GET ไปยังเว็บไซต์เป้าหมายโดยเด็ดขาด
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Phishing URL Detector — BU Cybersec Portfolio",
        layout="wide",
    )
    apply_theme()

    st.title("ระบบตรวจจับ Phishing URL แบบโมดูลาร์ (Modular Binary Phishing URL Detector)")
    st.caption(
        "Bangkok University (BU) Cybersec Supertech Talent Portfolio • "
        "Offline LightGBM (Non-Pickle) • Domain-Isolated eTLD+1 Evaluation • Opt-In SSRF-Safe Enrichment"
    )

    try:
        detector = get_detector()
    except ModelCompatibilityError as exc:
        st.error(
            "ไม่สามารถโหลดโมเดลตรวจจับได้เนื่องจากไฟล์โมเดลหายไปหรือไม่ตรงกับสคีมาปัจจุบัน "
            f"(Fail-Closed): {exc}"
        )
        return

    master_enabled = resolve_enrichment_master_switch()
    enricher = get_enricher(master_enabled)
    report = load_eval_report()

    tab_analyzer, tab_eval = st.tabs(
        ["วิเคราะห์ URL (Analyzer)", "ผลประเมินและข้อจำกัด (Evaluation & Threat Model)"]
    )
    with tab_analyzer:
        _render_analyzer_tab(detector, enricher)
    with tab_eval:
        _render_evaluation_tab(report)


if __name__ == "__main__":
    main()
