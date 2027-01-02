<div align="center">

# Modular Binary Phishing URL Detector

**Offline-first binary Phishing vs. Benign URL classification using domain-isolated (`eTLD+1`) evaluation, a compact `1.25 MB` non-pickle LightGBM + hashed char n-gram bundle, calibrated TreeSHAP explanations, and opt-in SSRF-hardened DNS/RDAP enrichment.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM 4.x](https://img.shields.io/badge/LightGBM-4.x-2DD4BF?style=flat-square)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Live_Demo-Streamlit_Cloud-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://phishing-url-detectorr.streamlit.app/)
[![Grouped PR-AUC](https://img.shields.io/badge/Grouped_PR--AUC-0.8388-0EA5E9?style=flat-square)](#dataset--evaluation)
[![Grouped ROC-AUC](https://img.shields.io/badge/Grouped_ROC--AUC-0.9532-6366F1?style=flat-square)](#dataset--evaluation)
[![Bundle Size](https://img.shields.io/badge/Bundle-1.25_MB_Non--Pickle-111827?style=flat-square)](#model-specification)
[![Tests](https://img.shields.io/badge/pytest-33_tests-16A34A?style=flat-square)](#testing)

<p>
  <a href="https://phishing-url-detectorr.streamlit.app/">Live Demo</a> &middot;
  <a href="#overview">Overview</a> &middot;
  <a href="#architecture--pipeline">Architecture</a> &middot;
  <a href="#dataset--evaluation">Evaluation</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#deployment">Deployment</a> &middot;
  <a href="#testing">Testing</a> &middot;
  <a href="#security--privacy-design">Security</a> &middot;
  <a href="#limitations">Limitations</a> &middot;
  <a href="#references">References</a>
</p>

</div>

> [!IMPORTANT]
> **Educational & Security Engineering Portfolio Demo — Not a Replacement for a Secure Web Gateway.**
> This system performs **offline-first URL lexical and structural analysis only**. It never fetches submitted target web pages during inference and cannot replace a full browser safe-browsing engine, Secure Web Gateway, or sandboxed dynamic analyzer. All untrusted URLs and external DNS/RDAP values render strictly defanged (`hxxp://`, `hxxps://`, `[.]`) inside `st.code` / `st.text`.

---

## Overview

**Modular Binary Phishing URL Detector** is an offline-first, Thai-font binary **Phishing vs. Benign** URL classifier built as a **Bangkok University (BU) Cybersec Supertech Talent — Admission Portfolio Project**. Designed around strict registrable-domain (`eTLD+1`) isolation to prevent train/test leakage, it combines 45 linear-time lexical/structural URL features with 2 `GroupKFold` Out-of-Fold hashed character n-gram features inside a compact **`1.25 MB` non-pickle serving bundle** (`LightGBM` native INI text + SHA-256-verified NumPy float32 weights + pure-JSON Platt calibration). Every prediction returns model-aligned TreeSHAP explanations in Thai and English, paired with an optional, strictly opt-in SSRF-hardened passive DNS and allowlisted HTTPS RDAP enrichment panel.

> **Live Demo:** [https://phishing-url-detectorr.streamlit.app/](https://phishing-url-detectorr.streamlit.app/)

### Key Features

- **Zero Domain Leakage Evaluation:** Filtered [`sid321axn/malicious-urls-dataset`](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) strictly to `phishing` and `benign` (excluding `defacement` and `malware`), dropped `4,041` conflicting-label URLs, and partitioned `512,012` unique URLs across `152,718` `eTLD+1` / canonical IP groups into 70/15/15 splits with **`0` overlapping groups** across all three split pairs.
- **Beats TF-IDF Baseline on Domain-Grouped Test:** Achieves **`0.8388` PR-AUC** (`0.9532` ROC-AUC, `84.38%` Precision, `2.27%` FPR, `0.0153` ECE) on the unmodified `eTLD+1` test split — outperforming the offline `TF-IDF Char N-Grams + Logistic Regression` baseline (`0.8113` PR-AUC, `+0.0275`).
- **Random-Split Leakage & Label-Noise Audit:** Demonstrates that a naive random split leaks **`74.75%`** (`57,406`) of test rows by `eTLD+1`, inflating PR-AUC by `+0.0965` (`0.9353` random vs. `0.8388` grouped). Documents and mitigates ISCX-URL-2016 label noise strictly inside `train`, keeping `val` and `test` 100% untouched.
- **Compact Non-Pickle Serving Bundle (`1.25 MB` Total):** Native LightGBM INI text (`artifacts/model.txt`, `0.79 MB`, `256` trees), pure-NumPy float32 hashed char n-gram weights (`artifacts/ngram_weights.npz`, `0.47 MB`, loaded with `allow_pickle=False` and SHA-256 verified), and JSON metadata (`artifacts/model_meta.json`) with a fail-closed SHA-256 `feature_schema_hash` and pure-JSON Platt scaling parameters `(a, b)`.
- **Fast Offline Inference & Safe Defanged Display:** Warm single-URL offline inference runs in **`~1.5–4 ms`** (well inside the `50 ms` p95 budget) with zero HTTP requests to target URLs. All untrusted inputs and external enrichment outputs render strictly defanged (`hxxp://`, `hxxps://`, `[.]`).
- **Opt-In SSRF-Hardened Passive Enrichment (`@st.fragment`):** Disabled by default behind `ENABLE_PASSIVE_ENRICHMENT` and an unchecked-per-URL toggle isolated in `@st.fragment`. Enforces `eTLD+1`-only DNS (`dnspython`), `ipaddress.is_global` (with IPv4-mapped IPv6 unwrap), static allowlisted HTTPS RDAP (`follow_redirects=False`, TLS verified, `64 KB` cap), `2.5 s` combined budget, semaphore (`4`), LRU TTL cache, and per-host circuit breaker.
- **Bundled SIL OFL Thai Typography (`Sarabun`):** Ships local `Sarabun-Regular.ttf` and `Sarabun-Bold.ttf` (`app/assets/fonts/`) loaded via `@font-face` data URIs and registered in the Altair chart theme for crisp Thai rendering without external font CDN dependency.

---

## Table of Contents

- [Overview](#overview)
  - [Key Features](#key-features)
- [Table of Contents](#table-of-contents)
- [Architecture & Pipeline](#architecture--pipeline)
  - [Model Specification](#model-specification)
  - [Project Structure](#project-structure)
- [Dataset & Evaluation](#dataset--evaluation)
  - [Baseline & Random-Split Comparison (Test Set, n = 76,802)](#baseline--random-split-comparison-test-set-n--76802)
  - [5-Way Ablation Study (Grouped Validation Set)](#5-way-ablation-study-grouped-validation-set)
  - [Curated Sanity Benchmark (n = 75 Defanged URLs)](#curated-sanity-benchmark-n--75-defanged-urls)
- [Quick Start](#quick-start)
- [Deployment](#deployment)
- [Testing](#testing)
- [Security & Privacy Design](#security--privacy-design)
- [Limitations](#limitations)
- [Dataset Credit & Acknowledgments](#dataset-credit--acknowledgments)
- [References](#references)
- [Author](#author)

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["Raw URL Input"] --> B["core/normalizer.py (Len <= 2048, Control/Bidi Reject, RFC 3986, PSL eTLD+1, Defang)"]
    B --> C["core/features.py (45 Lexical/Structural Features, 5 Groups)"]
    B --> D["core/ngram.py (CRC32 Hashed char_wb 3-5, 2^16 Buckets, allow_pickle=False)"]
    C --> E["core/detector.py (LightGBM 256 Trees, Schema/SHA-256 Check, Platt a=0.9674 b=0.0759)"]
    D --> E
    E --> F["core/explain.py (Calibrated Log-Odds TreeSHAP: Top-3 Risk & Protective TH/EN)"]
    F --> G["app/main.py (Defanged Verdict & Risk Tier)"]
    B -. "Opt-In @st.fragment" .-> H["core/enrichment.py (eTLD+1 DNS + Allowlisted HTTPS RDAP)"]
    H -. "Defanged Output" .-> G
```

### Model Specification

| Property | Value |
| :--- | :--- |
| Model version / config | `1.3.0` (`lexical_plus_char_ngram`, `47` features across `6` groups) |
| Feature groups | `host_domain`, `char_entropy`, `keyword_brand`, `path_security`, `path_query`, `char_ngram` |
| Feature schema hash (SHA-256 prefix) | `af01ae60be4f` *(verified fail-closed at startup)* |
| Tree booster artifact | `artifacts/model.txt` (`0.79 MB` / `823,353` bytes, `256` trees, native LightGBM INI text) |
| Char n-gram weights artifact | `artifacts/ngram_weights.npz` (`0.47 MB` / `489,645` bytes, `2^16` float32 buckets, `allow_pickle=False`) |
| N-gram weights SHA-256 (prefix) | `88035ae59dac` |
| Total serving bundle size | **`1.25 MB`** (`1,312,998` bytes — passes `<25 MB`, `<10 MB`, and `<5 MB` compact targets) |
| Calibration method | Pure-JSON Platt scaling (`a = 0.967425`, `b = 0.075925`) |
| Decision threshold & risk tiers | `0.645` (`low <= 0.3547`, `medium <= 0.775`, `high > 0.775`) |
| PSL snapshot | `bundled-psl-5.4.0` (`include_psl_private_domains=True`) |
| Training runtime versions | Python `3.14.6`, LightGBM `4.7.0`, NumPy `2.3.5` *(trained `2026-12-31`)* |
| Serving runtime isolation | `core/` has **zero** `streamlit`, `pandas`, or `scikit-learn` imports |
| Warm single-URL offline latency | `~1.5–4 ms` (`< 50 ms` p95 budget) |

### Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── main.py                        # Analyzer tab & Evaluation / Threat Model tab
│   ├── enrichment_ui.py               # Isolated @st.fragment opt-in passive DNS/RDAP panel
│   ├── samples.py                     # One-click curated Thai/global demo samples (defanged)
│   ├── theme.py                       # Local SIL OFL Sarabun @font-face CSS + Altair theme
│   └── assets/
│       └── fonts/
│           ├── OFL.txt                # SIL Open Font License 1.1
│           ├── Sarabun-Bold.ttf       # Bundled Thai/Latin bold font
│           └── Sarabun-Regular.ttf    # Bundled Thai/Latin regular font
├── artifacts/
│   ├── eval_report.json               # Full metrics, split overlap assertions, ablation & CIs
│   ├── model.txt                      # Native LightGBM Booster INI text (0.79 MB)
│   ├── model_meta.json                # Schema hash, Platt (a, b), thresholds & versions
│   └── ngram_weights.npz              # Non-pickle float32 hashed char n-gram weights (0.47 MB)
├── core/
│   ├── __init__.py
│   ├── contracts.py                   # UrlInput, UrlDetectionResult, RiskIndicator, EnrichmentStatus
│   ├── detector.py                    # Offline single-threaded LightGBM + fail-closed checks + Platt
│   ├── enrichment.py                  # Opt-in eTLD+1 DNS + allowlisted HTTPS RDAP + SSRF guards
│   ├── explain.py                     # Calibrated log-odds TreeSHAP grouping (TH / EN)
│   ├── features.py                    # 47 linear-time features across 6 groups + schema hash
│   ├── logging_utils.py               # Privacy-safe stdout logger (strips raw URL/path/query)
│   ├── ngram.py                       # Pure Python + NumPy CRC32 hashed char_wb scorer
│   └── normalizer.py                  # Validation, RFC 3986 host lowercase, defang, offline PSL eTLD+1
├── data/
│   └── sanity_urls.json               # 50 modern complex benign + 25 synthetic/RFC phishing patterns
├── docs/
│   └── designs/
│       └── phishing_url_detector.md   # Architecture & design specification
├── pipeline/
│   ├── __init__.py
│   ├── prepare_data.py                # Filtering, conflict drop & stratified 70/15/15 group splits
│   ├── train.py                       # TF-IDF baseline, GroupKFold OOF n-grams, ablation, LightGBM, Platt
│   └── evaluate.py                    # Grouped vs. random evaluation, calibration & Wilson CIs
├── tests/
│   ├── test_artifacts_smoke.py        # Artifact size, non-pickle format, overlap, latency & RSS
│   ├── test_detector_and_explain.py   # Schema fail-closed, Platt/TreeSHAP additivity, core import isolation
│   ├── test_enrichment.py             # Status mapping, SSRF/IPv4-mapped unwrap, cache, semaphore, breaker
│   ├── test_features.py               # Determinism, linear-time hostile input, ablation toggle, brand/cloud
│   └── test_normalizer.py             # Length/control/bidi reject, RFC 3986, punycode, defang, PSL
├── packages.txt                       # System library (libgomp1) for LightGBM on Debian/Ubuntu
├── pyproject.toml                     # Ruff, Mypy (strict untyped defs) & Pytest configuration
├── requirements.txt                   # Slim Streamlit serving dependencies
├── requirements-dev.txt               # Full training, evaluation, linting & testing dependencies
└── README.md
```

---

## Dataset & Evaluation

**Source:** [`sid321axn/malicious-urls-dataset`](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) (`malicious_phish.csv`, SHA-256 prefix `d83ce942075d`).

| Hygiene & Split Check | Count / Value |
| :--- | :---: |
| Raw rows (`benign` / `defacement` / `phishing` / `malware`) | `651,191` (`428,103` / `96,457` / `94,111` / `32,520`) |
| Excluded classes | `defacement` (`96,457`), `malware` (`32,520`) |
| Post-filter binary rows (`phishing` + `benign`) | `522,214` |
| Invalid rows dropped | `115` |
| Conflicting-label URLs dropped | `4,041` unique URLs (`8,240` rows) |
| Duplicate rows dropped | `1,847` |
| Final unique URLs / `eTLD+1` groups | `512,012` / `152,718` |
| Stratified 70 / 15 / 15 grouped splits | Train `358,408` · Val `76,802` · Test `76,802` |
| Domain overlap (`train/val`, `train/test`, `val/test`) | **`0 / 0 / 0`** |
| Naive random-split leakage (`train` ↔ `test`) | `14,539` groups · `57,406` test rows (**`74.75%`**) |

### Baseline & Random-Split Comparison (Test Set, n = 76,802)

| Model / Split | PR-AUC | ROC-AUC | F1 | Precision | Recall | FPR | Recall@5%FPR | ECE | Brier | Log Loss | Confusion Matrix `(TN / FP / FN / TP)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TF-IDF Char N-Grams (3–5, 20k) + LogReg` *(grouped)* | `0.8113` | `0.9402` | `0.6757` | `86.25%` | `55.55%` | **`1.74%`** | `72.47%` | `0.0260` | `0.0638` | `0.2176` | `63043 / 1119 / 5619 / 7021` |
| **`LightGBM + Char N-Gram` *(grouped — final)*** | **`0.8388`** | **`0.9532`** | **`0.7156`** | `84.38%` | **`62.12%`** | `2.27%` | **`72.85%`** | **`0.0153`** | **`0.0595`** | **`0.1941`** | `62708 / 1454 / 4788 / 7852` |
| `LightGBM` *(naive random split — leakage audit)* | `0.9353` | `0.9822` | `0.8504` | `89.79%` | `80.77%` | `1.93%` | `90.76%` | `0.0023` | `0.0362` | `0.1235` | `62234 / 1225 / 2566 / 10777` |

> [!NOTE]
> **Random-Split Inflation Audit:** Allowing registrable domains to overlap across train and test leaks **`74.75%`** of test rows and artificially inflates PR-AUC by **`+0.0965`** (`+0.1348` F1). All model selection and calibration in this repository strictly use the zero-overlap `eTLD+1` grouped splits.

### 5-Way Ablation Study (Grouped Validation Set)

| Configuration | Features | Best Iter | Val Threshold | Val PR-AUC | Val F1 | Val FPR | Recall@1%FPR | Recall@5%FPR | Sanity FPR / TPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `host_domain_only` | `17` | `40` | `0.430` | `0.2874` | `0.1160` | `1.10%` | `6.19%` | `14.56%` | `2.0% / 60.0%` |
| `host_lexical_no_path` | `29` | `110` | `0.425` | `0.3491` | `0.2186` | `1.91%` | `10.38%` | `17.00%` | `4.0% / 100.0%` |
| `lexical_only_all` | `45` | `225` | `0.490` | `0.5441` | `0.3459` | `1.94%` | `16.64%` | `35.88%` | `2.0% / 68.0%` |
| **`lexical_plus_char_ngram` *(selected)*** | **`47`** | **`256`** | **`0.635`** | **`0.8441`** | **`0.7021`** | `1.96%` | **`48.75%`** | **`74.57%`** | `8.0% / 92.0%` |
| `lexical_plus_char_ngram_reweighted` | `47` | `50` | `0.575` | `0.8190` | `0.6636` | `1.96%` | `45.44%` | `70.20%` | `10.0% / 80.0%` |

*(Selected final model calibration on `val`: Raw ECE `0.0090` / Brier `0.0601` / Log Loss `0.1987` → Platt ECE **`0.0083`** / Brier **`0.0600`** / Log Loss **`0.1983`**.)*

### Curated Sanity Benchmark (n = 75 Defanged URLs)

Evaluated separately on `data/sanity_urls.json` (`50` modern complex benign URLs + `25` synthetic/RFC phishing patterns, all stored defanged):

- **Modern Complex Benign FPR:** **`8.0%` (`4 / 50`)** — 95% Wilson CI `[3.15%, 18.84%]`
  - `7 / 7` Thai banking, `8 / 8` Thai government (`rd.go.th`, `efiling.rd.go.th`, etc.), `8 / 8` modern SaaS, `3 / 3` Thai services, `3 / 3` OAuth redirects, `9 / 10` Thai universities, `8 / 11` developer docs.
- **Modern Phishing Pattern TPR:** **`92.0%` (`23 / 25`)** — 95% Wilson CI `[75.03%, 97.78%]`
  - `8 / 8` abused free hosting (`vercel.app`, `pages.dev`, `web.app`, etc.), `3 / 3` subdomain spoofing, `2 / 2` global brand impersonation, `2 / 2` IP/port URLs, `1 / 1` punycode homograph, `1 / 1` redirect obfuscation, `1 / 1` userinfo obfuscation, `5 / 7` Thai brand impersonation.
- **Misclassified samples (`6 / 75`, reported transparently):**
  - *False Positives (`4`):* `docs[.]streamlit[.]io` (`0.9413`), `developers[.]cloudflare[.]com` (`0.8173`), `docs[.]python[.]org` (`0.7028`), `www[.]cmu[.]ac[.]th` (`0.6742`).
  - *False Negatives (`2`):* synthetic Thailand Post parcel-fee lure (`0.2260`) and synthetic Bualuang mBanking alert lure (`0.5380`, below the `0.645` threshold).

---

## Quick Start

### 1. Run the Web Demo Locally (Serving Runtime)

Requires **Python `3.11+`**. Install `requirements.txt` for the slim serving runtime (or `requirements-dev.txt` for training, linting, and testing):

```bash
git clone https://github.com/Zhermos/Phishing-URL-Detector.git
cd Phishing-URL-Detector
pip install -r requirements.txt
streamlit run app/main.py
```

The app launches with two tabs: **URL Analyzer** (with one-click defanged Thai/global demo samples, calibrated TreeSHAP explanations, and an opt-in `@st.fragment` passive DNS/RDAP panel) and **Evaluation / Threat Model**.

### 2. Reproduce Offline Training & Evaluation

Download `malicious_phish.csv` from [`sid321axn/malicious-urls-dataset`](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset), then run:

```bash
pip install -r requirements-dev.txt

python -m pipeline.prepare_data --input-csv path/to/malicious_phish.csv --output-dir data/processed
python -m pipeline.train --data-dir data/processed --sanity-path data/sanity_urls.json --artifacts-dir artifacts
python -m pipeline.evaluate --data-dir data/processed --sanity-path data/sanity_urls.json --artifacts-dir artifacts
```

---

## Deployment

Deploy directly from GitHub to **Streamlit Community Cloud**:

1. Push the repository to GitHub (keep `artifacts/model.txt`, `artifacts/ngram_weights.npz`, `artifacts/model_meta.json`, `artifacts/eval_report.json`, `packages.txt`, and `requirements.txt` tracked).
2. Open [share.streamlit.io](https://share.streamlit.io/) → **Create app**, select this repository, and set the main file path to **`app/main.py`**.
3. `packages.txt` automatically installs `libgomp1` required by LightGBM on Debian/Ubuntu containers.
4. *(Optional kill switch)* Set `ENABLE_PASSIVE_ENRICHMENT = "false"` in Streamlit App Secrets (or environment variables) to disable all outbound passive DNS/RDAP lookups globally without redeploying code. By default (`true`), lookups remain off until a user explicitly toggles them on for a URL.
5. Roll back any model update directly via `git revert` on `artifacts/`.

---

## Testing

Run static checks, strict type checking, and the full `pytest` suite (`33` test functions across `5` files):

```bash
ruff check core pipeline app tests
mypy core pipeline
pytest -v --cov=core --cov-report=term-missing
```

| Test Module | Tests | Coverage |
| :--- | :---: | :--- |
| `tests/test_artifacts_smoke.py` | `3` | Bundle size gates, non-pickle format, zero-overlap assertions, warm p95 latency & RSS budget |
| `tests/test_detector_and_explain.py` | `7` | Fail-closed schema hash mismatch, Platt + TreeSHAP additivity, privacy-safe logging, n-gram SHA-256, zero `streamlit`/`pandas`/`sklearn` imports in `core/` |
| `tests/test_enrichment.py` | `8` | 9→4 status mapping, `is_global` + IPv4-mapped IPv6 unwrap, SSRF blocking, NXDOMAIN / `.th` `unsupported_tld`, redirects/oversize/timeout/circuit breaker, LRU TTL cache & semaphore |
| `tests/test_features.py` | `6` | Deterministic feature order, scheme invariance, linear-time hostile input, ablation toggle, schema hash sensitivity, brand/institutional/cloud/n-gram features |
| `tests/test_normalizer.py` | `9` | Bare domain handling, RFC 3986 host-only lowercasing, `> 2,048` rejection, control/bidi rejection, punycode/userinfo/IP detection, defang/re-fang, PSL private domains |
| **Total** | **`33`** | **Core ML, normalization, explainability, SSRF controls & artifact smoke checks** |

---

## Security & Privacy Design

- **Zero Target HTTP Fetches:** Inference operates purely on normalized URL strings and local `artifacts/` — no outbound requests are ever sent to submitted target URLs, preventing SSRF and attacker callbacks.
- **Non-Pickle Artifacts & Fail-Closed Verification:** Serves native LightGBM INI text (`model.txt`), pure-NumPy float32 weights (`ngram_weights.npz`, loaded with `allow_pickle=False` and SHA-256 verified), and JSON metadata (`model_meta.json`). Startup fails closed if `feature_schema_hash` or weight SHA-256 mismatches.
- **Strict Defanged Display:** All untrusted URLs and external DNS/RDAP strings render defanged (`hxxp://`, `hxxps://`, `[.]`) inside `st.code` / `st.text`.
- **Privacy-Safe Logging (`core/logging_utils.py`):** Stdlib stdout logger strips raw URLs, userinfo, paths, queries, and fragments from operational logs.
- **SSRF-Hardened Opt-In Enrichment (`core/enrichment.py`):** Off by default per URL and isolated inside `@st.fragment`; restricts DNS lookups to `eTLD+1`, checks `ipaddress.is_global` (unwrapping IPv4-mapped IPv6), allows only static allowlisted HTTPS RDAP endpoints (`follow_redirects=False`, TLS verified, `64 KB` response cap), and enforces a `2.5 s` combined budget, process semaphore (`4`), LRU TTL cache, and per-host circuit breaker.

---

## Limitations

1. **URL-Only Blind Spots:** Cannot inspect rendered HTML/DOM login forms, JavaScript redirects, or TLS certificates. Compromised legitimate sites and phishing pages hosted on legitimate SaaS platforms (e.g., Google Forms, Notion) remain inherently challenging for lexical-only detectors.
2. **Base-Rate Shift:** Calibrated probabilities reflect the binary phishing prevalence of the filtered historical Kaggle dataset (`~17%`), not live enterprise email or browser traffic.
3. **Parser Differentials:** Linear-time parsing via Python `urllib.parse` plus shorthand IPv4 and control/bidi validation does not guarantee 100% parity with browser WHATWG URL parsers.
4. **Thai ccTLD RDAP Coverage:** `.th`, `.co.th`, `.ac.th`, and `.go.th` lack standard IANA HTTPS RDAP endpoints and are explicitly reported as `unsupported_tld` rather than estimating domain age.

---

## Dataset Credit & Acknowledgments

- **Malicious URLs Dataset (Kaggle):** Credit to [`sid321axn`](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) for publishing `malicious_phish.csv` (`651,191` rows; source SHA-256 recorded in `artifacts/eval_report.json`). Raw dataset files are excluded from Git and must be downloaded directly from Kaggle to reproduce training.
- **Thai Typography:** Bundled `Sarabun` Regular & Bold fonts (`app/assets/fonts/Sarabun-*.ttf`) are licensed under the **SIL Open Font License 1.1** — see `app/assets/fonts/OFL.txt`.

---

## References

1. [`sid321axn`](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset). *Malicious URLs Dataset.* Kaggle.
2. Mamun, M. S. I., Rathore, M. A., Lashkari, A. H., Stakhanova, N., & Ghorbani, A. A. (2016). *Detecting Malicious URLs Using Lexical Analysis (ISCX-URL-2016).* Network and System Security (NSS).
3. Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* Advances in Neural Information Processing Systems (NeurIPS 30).
4. Lundberg, S. M., et al. (2020). *From local explanations to global understanding with explainable AI for trees (TreeSHAP).* Nature Machine Intelligence, 2, 56–67.
5. Platt, J. C. (1999). *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.* Advances in Large Margin Classifiers.
6. IETF RFC 3986 (*Uniform Resource Identifier Generic Syntax*) & RFC 7480–7484 (*Registration Data Access Protocol / RDAP*).
7. Mozilla Foundation. *Public Suffix List (PSL).* <https://publicsuffix.org/>

---

## Author

**Zedrayami** — [github.com/Zhermos](https://github.com/Zhermos) *(Bangkok University Cybersecurity Scholarship Portfolio)*
