# Modular Binary Phishing URL Detector

**Bangkok University (BU) Cybersec Supertech Talent — Admission Portfolio Project**

A Thai-font, offline-first binary **Phishing vs. Benign** URL detector built around strict domain-isolated (`eTLD+1`) evaluation, a compact non-pickle LightGBM + hashed character n-gram bundle (`1.25 MB` total), model-aligned TreeSHAP explanations in calibrated log-odds space, and an opt-in SSRF-hardened passive DNS + allowlisted HTTPS RDAP enrichment panel.

---

## Key Security & ML Engineering Highlights

- **Zero Domain Leakage Evaluation:** Filtered [`sid321axn/malicious-urls-dataset`](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) strictly to `type in ('phishing', 'benign')` (excluding `defacement` and `malware`), removed `4,041` conflicting-label URLs, and partitioned `512,012` unique URLs across `152,718` registrable domain (`eTLD+1` / canonical IP) groups into `70/15/15` train/val/test splits with **`0` overlapping groups** across all three pairs.
- **Beats TF-IDF Baseline on Domain-Grouped Test:** Combines 45 lexical/structural URL features (including monotone constraints and institutional/cloud-resource signals) with two leakage-free `GroupKFold` Out-of-Fold hashed character n-gram log-odds features (`ngram_host_logit`, `ngram_url_logit`), achieving **`0.8388` PR-AUC** (`0.9532` ROC-AUC, `84.4%` Precision, `2.27%` FPR, `0.0153` ECE) on the unmodified `eTLD+1` test split — beating the offline `TF-IDF Char N-Grams + Logistic Regression` baseline (`0.8113` PR-AUC).
- **Exposing Random-Split Inflation & Dataset Label Noise:** Quantifies that a naive random split leaks **`74.75%`** of test rows by `eTLD+1`, inflating PR-AUC by `+0.0965` (`0.9353` random vs. `0.8388` grouped). Also documents and mitigates ISCX-URL-2016 label noise strictly inside `train` (where benign developer/documentation URLs on `github.com`, `python.org`, `microsoft.com`, etc. were mislabeled as phishing), leaving `val` and `test` 100% untouched.
- **Compact Non-Pickle Serving Bundle (`1.25 MB` Total):** Native LightGBM INI text format (`artifacts/model.txt`, **`0.79 MB`**, `256` trees) paired with pure-NumPy float32 hashed char n-gram weights (`artifacts/ngram_weights.npz`, **`0.47 MB`**, loaded strictly with `allow_pickle=False` and SHA-256 verified) and pure-JSON metadata (`artifacts/model_meta.json`) containing a SHA-256 `feature_schema_hash` verified fail-closed at startup and pure-JSON Platt scaling parameters `(a, b)`.
- **Fast Offline Inference & Safe Display:** Warm single-URL offline inference runs in **~1.5–4 ms** (well under the `50 ms` p95 budget) without sending HTTP requests to submitted target URLs. All untrusted URLs and external DNS/RDAP values render strictly defanged (`hxxp://`, `hxxps://`, `[.]`) inside `st.code` / `st.text`.
- **Opt-In SSRF-Safe Passive Enrichment:** Strictly off by default behind `ENABLE_PASSIVE_ENRICHMENT` and an unchecked-per-URL toggle isolated in `@st.fragment`. Enforces `eTLD+1`-only DNS (`dnspython`), `ipaddress.is_global` (with IPv4-mapped IPv6 unwrap), static allowlisted HTTPS RDAP (`follow_redirects=False`, TLS verified, `64 KB` response cap), `2.5s` combined budget, process semaphore (`4`), LRU TTL cache, and per-host circuit breaker.
- **Bundled SIL OFL Thai Typography:** Ships local `Sarabun` `.ttf` fonts (`app/assets/fonts/`) loaded via `@font-face` data URIs and registered in the Altair chart theme so Thai UI text and charts render crisply without external font CDN dependency.

---

## Architecture

```text
phishing-url-detector/
├── core/                  # Pure Python + numpy/lightgbm/tldextract/dnspython/httpx (ZERO streamlit/pandas/sklearn)
│   ├── contracts.py       # UrlInput, UrlDetectionResult, RiskIndicator, EnrichmentResult, EnrichmentStatus
│   ├── normalizer.py      # Validation (>2,048 reject, control/bidi reject), RFC 3986 host-only lowercase, defang/re-fang, offline PSL eTLD+1
│   ├── ngram.py           # Pure Python + NumPy non-pickle hashed char_wb n-gram scorer (host + full-URL, allow_pickle=False)
│   ├── features.py        # 47 linear-time lexical, structural, and char n-gram features across 6 ablation groups + schema hash
│   ├── explain.py         # Calibrated log-odds TreeSHAP grouping (top-3 risk & top-3 protective, TH/EN)
│   ├── detector.py        # Offline single-threaded LightGBM Booster + fail-closed schema/SHA-256 checks + Platt calibration
│   ├── enrichment.py      # Opt-in eTLD+1 DNS + static allowlisted HTTPS RDAP + SSRF/cache/circuit-breaker controls
│   └── logging_utils.py   # Stdlib stdout logger stripping raw URLs, userinfo, path, query, and fragment
├── pipeline/              # Offline training & evaluation only (requirements-dev.txt)
│   ├── prepare_data.py    # Binary filter, normalization, conflict drop, eTLD+1 70/15/15 split + overlap assertions
│   ├── train.py           # TF-IDF baseline, GroupKFold OOF char n-grams, 5-way ablation, monotone LightGBM, Platt, export
│   └── evaluate.py        # Grouped vs. random metrics, calibration, curated sanity benchmark + 95% Wilson CIs
├── app/                   # Thin Streamlit presentation layer (requirements.txt)
│   ├── main.py            # Analyzer tab & Evaluation / Threat Model tab
│   ├── enrichment_ui.py   # Isolated @st.fragment opt-in passive DNS/RDAP panel
│   ├── theme.py           # Local SIL OFL Sarabun @font-face CSS + Altair Thai font theme
│   ├── samples.py         # One-click curated Thai/global demo samples (stored defanged)
│   └── assets/fonts/      # Bundled Sarabun-Regular.ttf, Sarabun-Bold.ttf, OFL.txt
├── data/
│   └── sanity_urls.json   # 50 modern complex benign URLs + 25 synthetic/RFC phishing patterns (all defanged)
├── artifacts/             # Committed active serving bundle (rollback via git revert)
│   ├── model.txt          # Native LightGBM Booster INI text (0.79 MB)
│   ├── ngram_weights.npz  # Non-pickle float32 hashed char n-gram weights (0.47 MB, SHA-256 verified)
│   ├── model_meta.json    # Schema fingerprint, Platt (a, b), decision threshold, risk tiers, versions
│   └── eval_report.json   # Full metrics, split overlap assertions, ablation table, sanity Wilson CIs
└── tests/                 # Unit, mocked enrichment, security boundary, latency, and RSS smoke tests
```

---

## Measured Evaluation Summary (`artifacts/eval_report.json`)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Dataset (`sid321axn/malicious-urls-dataset`)** | `512,012` unique URLs | Filtered from `651,191` rows (`defacement`/`malware` dropped; `4,041` label conflicts dropped) |
| **Domain Overlap (`train/val`, `train/test`, `val/test`)** | `0 / 0 / 0` | Strict `eTLD+1` / IP isolation (`152,718` unique groups; `include_psl_private_domains=True`) |
| **Random-Split Leakage** | `74.75%` of test rows | Inflates PR-AUC by `+0.0965` (`0.9353` random vs. `0.8388` grouped) |
| **TF-IDF + LogReg Baseline (Grouped Test)** | PR-AUC `0.8113` | Offline comparison baseline |
| **LightGBM + Char N-Gram (Grouped Test)** | PR-AUC **`0.8388`** / ROC-AUC **`0.9532`** | Beats baseline (`+0.0275` PR-AUC); Precision `84.4%`, F1 `0.7156`, FPR `2.27%`, Recall@5%FPR `72.8%` |
| **Calibration (Grouped Test)** | ECE **`0.0153`** / Brier **`0.0595`** | Pure-JSON Platt scaling `(a=0.9674, b=0.0759)`, Log Loss `0.1941` |
| **Curated Modern Benign FPR (50 URLs)** | `8.0%` (`4/50`) | 95% Wilson CI: `[3.15%, 18.84%]`; `0` FP on Google Docs/Drive/Sheets, `rd.go.th`, `efiling.rd.go.th`, `github.com`, Thai banks (`7/7`) |
| **Curated Modern Phishing TPR (25 patterns)** | **`92.0%`** (`23/25`) | 95% Wilson CI: `[75.03%, 97.78%]`; catches `ปลอม SCB (.xyz)`, `DHL`, `8/8` abused free-hosting (`vercel.app`, `pages.dev`, `web.app`, etc.) |
| **Combined Serving Artifacts Size** | **`1.25 MB`** (`model.txt` `0.79 MB` + `ngram_weights.npz` `0.47 MB`) | Passes `<25 MB` gate, `<10 MB` stretch goal, and `<5 MB` compact target (100% non-pickle) |

---

## Local Setup & Reproduction

### 1. Install Dependencies

```bash
pip install -r requirements-dev.txt
```

### 2. Run the Web Demo Locally

```bash
streamlit run app/main.py
```

### 3. Reproduce Offline Training & Evaluation

Download `malicious_phish.csv` from [`sid321axn/malicious-urls-dataset`](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) (e.g., via Kaggle CLI or `kagglehub`), then run:

```bash
python -m pipeline.prepare_data --input-csv path/to/malicious_phish.csv --output-dir data/processed
python -m pipeline.train --data-dir data/processed --sanity-path data/sanity_urls.json --artifacts-dir artifacts
python -m pipeline.evaluate --data-dir data/processed --sanity-path data/sanity_urls.json --artifacts-dir artifacts
```

### 4. Run Static Checks & Test Suite

```bash
ruff check core pipeline app tests
mypy core pipeline
pytest -v --cov=core --cov-report=term-missing
```

---

## Streamlit Community Cloud Deployment

1. Push the repository (including `artifacts/model.txt`, `artifacts/ngram_weights.npz`, `artifacts/model_meta.json`, `artifacts/eval_report.json`, `packages.txt`, and `requirements.txt`) to GitHub.
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io/) pointing to **`app/main.py`**.
3. `packages.txt` automatically installs `libgomp1` required by LightGBM on Debian/Ubuntu containers.
4. Optional kill switch: set `ENABLE_PASSIVE_ENRICHMENT = "false"` in Streamlit App Secrets (or environment variables) to disable all outbound passive DNS/RDAP lookups globally without redeploying code. By default (`true`), lookups remain off until a reviewer explicitly toggles them on for a URL.
5. Rollback is handled directly via `git revert` on `artifacts/`.

---

## Documented Limitations & Threat Model

- **URL-Only Blind Spots:** Because the detector never fetches target web pages (avoiding SSRF and attacker callbacks), it cannot inspect HTML/DOM login forms, JavaScript redirects, or TLS certificates. Compromised legitimate domains and phishing pages hosted on legitimate SaaS platforms (e.g., Google Forms, Notion) remain inherently difficult for URL-only models.
- **Base-Rate Shift:** Calibrated probabilities reflect the binary phishing prevalence of the filtered Kaggle dataset (`~17%`), not real-world enterprise email or browser traffic.
- **Parser Differentials:** Linear-time parsing via Python `urllib.parse` plus shorthand IPv4 and control/bidi validation does not guarantee 100% parity with browser WHATWG URL parsers.
- **`.th` / `.co.th` RDAP Coverage:** Thai ccTLDs (`.th`, `.co.th`, `.ac.th`, `.go.th`) do not expose standard IANA HTTPS RDAP endpoints; the enricher reports `unsupported_tld` explicitly instead of guessing domain age.

---

## Licenses & Attributions

- **Thai Typography:** Bundled `Sarabun` Regular & Bold fonts (`app/assets/fonts/Sarabun-*.ttf`) are licensed under the **SIL Open Font License 1.1** — see [app/assets/fonts/OFL.txt](app/assets/fonts/OFL.txt).
- **Dataset:** Trained on [`sid321axn/malicious-urls-dataset`](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) (dataset SHA-256 recorded in `artifacts/eval_report.json`).
