"""Curated Thai and global one-click demo URLs stored defanged and re-fanged only in adapter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

_SANITY_FILE = Path(__file__).resolve().parent.parent / "data" / "sanity_urls.json"


@dataclass(frozen=True)
class DemoSample:
    """One-click sample URL metadata for the Streamlit Analyzer tab."""

    sample_id: str
    title_th: str
    title_en: str
    defanged_url: str
    expected_label: str
    category: str


_CURATED_BENIGN_NOTES: tuple[tuple[str, str, str], ...] = (
    ("Bangkok University curriculum deep path", "ม.กรุงเทพ (.ac.th)", "Bangkok Univ (.ac.th)"),
    ("Revenue Department e-Filing portal", "สรรพากร (.go.th)", "Thai Revenue (.go.th)"),
    ("SCB Easy official info page", "SCB ทางการ (.co.th)", "Official SCB (.co.th)"),
    ("Google Docs complex mixed-case ID path", "Google Docs", "Google Docs"),
    ("Google OAuth2 authorization URL", "Google OAuth2", "Google OAuth2"),
)

_CURATED_PHISHING_NOTES: tuple[tuple[str, str, str], ...] = (
    (
        "Synthetic Thai bank typosquat + suspicious TLD + PHP",
        "ปลอม SCB (.xyz)",
        "Fake SCB .xyz",
    ),
    (
        "Abused Vercel free hosting targeting KBank",
        "ปลอม KBank",
        "Fake KBank (vercel.app)",
    ),
    (
        "Deep brand-in-subdomain spoofing Apple ID",
        "ปลอม Apple",
        "Apple Subdomain Spoof",
    ),
    (
        "RFC 5737 TEST-NET raw IPv4 + non-standard port",
        "IP + พอร์ต 8080",
        "Raw IP + Port 8080",
    ),
    (
        "Punycode xn-- homograph impersonation",
        "Punycode (xn--)",
        "Punycode Homograph",
    ),
)


def get_demo_samples(sanity_path: Path | None = None) -> tuple[list[DemoSample], list[DemoSample]]:
    """Return curated (benign_samples, phishing_samples) loaded from data/sanity_urls.json."""
    path = sanity_path or _SANITY_FILE
    payload = json.loads(path.read_text(encoding="utf-8"))

    benign_by_note = {item["note"]: item for item in payload.get("benign", [])}
    phish_by_note = {item["note"]: item for item in payload.get("phishing", [])}

    benign_samples: list[DemoSample] = []
    for idx, (note, title_th, title_en) in enumerate(_CURATED_BENIGN_NOTES):
        item = benign_by_note.get(note)
        if item is not None:
            benign_samples.append(
                DemoSample(
                    sample_id=f"benign_{idx}",
                    title_th=title_th,
                    title_en=title_en,
                    defanged_url=item["url"],
                    expected_label="benign",
                    category=item["category"],
                )
            )

    phishing_samples: list[DemoSample] = []
    for idx, (note, title_th, title_en) in enumerate(_CURATED_PHISHING_NOTES):
        item = phish_by_note.get(note)
        if item is not None:
            phishing_samples.append(
                DemoSample(
                    sample_id=f"phishing_{idx}",
                    title_th=title_th,
                    title_en=title_en,
                    defanged_url=item["url"],
                    expected_label="phishing",
                    category=item["category"],
                )
            )

    return benign_samples, phishing_samples
