# Modular Binary Phishing URL Detector

* **Author:** Zedrayami
* **Status:** Draft
* **Date:** 2026-12-31

---

## Overview

This project builds a binary Phishing URL Detector (Phishing vs. Benign) for the **Bangkok University (BU) Cybersec Supertech Talent** admission portfolio, deployed as a live Thai-font **Streamlit Community Cloud** web application.

Instead of wrapping an unverified notebook model inside a UI, the application gives admissions reviewers an interactive tool backed by domain-isolated evaluation, a compact non-pickle model artifact, per-URL feature explanations aligned with the model output, and clear module boundaries that isolate the URL detector from future security detectors.

## The Problem

Common machine learning URL-detection tutorials break down when cybersecurity reviewers test them on live URLs:

- **Domain leakage in evaluation:** Random 80/20 train/test splits place URLs from the same registrable domain in both sets, inflating reported Accuracy while hiding performance drops on unseen domains.
- **Collection bias in public datasets:** Historical Kaggle URL datasets omit `http://`/`https://` prefixes unevenly across classes and skew toward bare benign domains versus deep phishing paths. Models trained without addressing these asymmetries raise false positives on legitimate modern URLs such as Google Docs, OAuth redirects, and `.ac.th`/`.go.th` portals.
- **Artifact size, memory, and serialization risk:** Unconstrained `RandomForestClassifier` models trained on 500k+ rows can exceed GitHub's `100 MB` file limit (estimated `100-300 MB` depending on tree depth and sample count) and strain Streamlit Community Cloud's `~1 GB` RAM ceiling. Using `pickle`/`joblib` to store custom Python objects also carries arbitrary code execution risk and breaks across Python or library version upgrades.
- **Contradictory explanations and unsafe rendering:** Displaying hardcoded heuristic rules alongside a black-box ML score produces conflicting verdicts (for example, a high phishing probability with zero flagged rules). Rendering untrusted user-submitted URLs as clickable links also exposes reviewers to accidental clicks.

## Goals

- **Binary classification with domain-isolated evaluation:** Train a Phishing vs. Benign classifier on [`sid321axn/malicious-urls-dataset`](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) filtered to `type in ('phishing', 'benign')` (explicitly excluding `defacement` and `malware`). Split data into train, validation, and test sets grouped by registrable domain (`eTLD+1`), verify zero registrable-domain overlap across all three splits, and report PR-AUC, F1, Precision, Recall, False Positive Rate (FPR), Confusion Matrix, and calibration metrics (Brier score, Expected Calibration Error, and log loss).
- **Structural bias mitigation and curated sanity check:** Evaluate and mitigate structural path/query asymmetry during training (not only after training). Pair the historical test split with a curated sanity benchmark consisting of 50 modern complex benign URLs (`.ac.th`, `.go.th`, banking portals, Google Docs, OAuth links) and a separate documented set of modern abused-host phishing patterns, reporting confidence intervals rather than claiming universal real-world FPR.
- **Compact, non-pickle serving artifact:** Export the model in a non-pickle native format under `25 MB` (stretch goal: under `10 MB`), serving warm single-URL offline inference under `50 ms` (p95) and keeping peak runtime memory under `400 MB` RSS within Streamlit Community Cloud's `~1 GB` cap.
- **Model-aligned explanations and calibrated risk tiers:** Surface per-URL additive contributions (both risk-increasing and protective) from the LightGBM model alongside calibrated probabilities and defined risk tiers, translated into Thai and English security indicators.
- **Thai-font interactive web demo:** Deploy on Streamlit Community Cloud with Thai typography across UI text and browser-rendered charts, one-click curated samples (re-fanged internally before scoring), non-clickable defanged URL display (`hxxp://`, `hxxps://`, `[.]`), and an Evaluation & Threat Model tab showing random vs. `eTLD+1` domain-grouped split comparisons and documented URL-only limitations.
- **Clear module boundaries:** Separate core detection logic (`core/`), offline training (`pipeline/`), and the Streamlit interface (`app/`) with no `streamlit` imports in `core/`, so future security detectors (such as a malware file scanner) can be added without modifying the URL detector.

## Non-Goals

- Malware file scanning, PE/ELF/YARA inspection, or file uploads in v1.
- Live HTTP GET requests, page scraping, headless browser rendering, or screenshot capture of submitted URLs.
- Paid third-party threat-intelligence API dependencies (such as VirusTotal or Google Safe Browsing) requiring secret keys for public demo operation.
- User accounts, authentication, persistent databases, or external SIEM/log-aggregator integrations.
- Deep learning or transformer URL models.

## Open Questions

None. Both architectural scope questions were resolved prior to drafting the Technical Plan:

- **Passive Enrichment Scope (Resolved):** Include opt-in `eTLD+1` DNS plus allowlisted HTTPS RDAP with the full SSRF, redirect, `is_global`, byte-cap, timeout, semaphore, LRU TTL cache, and circuit-breaker control set.
- **Detector Interface Scope (Resolved):** Expose a concrete typed `UrlDetector` (`UrlInput` -> `UrlDetectionResult`) inside `core/` in v1; defer generic multi-detector protocols and registries until a second detector is built.

## Critical User Journeys (CUJs)

### CUJ 1: Evaluating a Live URL in the Thai-Font Web Demo

- **Given:** A reviewer opens the deployed Streamlit Community Cloud app in a browser.
- **When:** The reviewer pastes a suspicious or benign URL and submits it for analysis.
- **Then:** Within `50 ms` (p95, warm) and without contacting the target host over HTTP, the app renders the submitted URL in defanged non-clickable monospace text, displays a calibrated phishing probability and risk tier, and lists the top risk-increasing and protective feature contributions translated into plain Thai and English.

### CUJ 2: Reviewing Curated Samples & Evaluation Evidence

- **Given:** A reviewer has no test URLs on hand and wants to evaluate both detection behavior and methodology.
- **When:** The reviewer selects one-click Thai/global sample URLs and opens the Evaluation & Threat Model tab.
- **Then:** Sample URLs are scored in their original (re-fanged) form while staying defanged on screen; the Evaluation tab renders Thai-font charts comparing random vs. `eTLD+1` domain-grouped splits, confusion matrix, PR curve, calibration metrics, curated sanity-benchmark results with confidence intervals, and documented URL-only limitations.

### CUJ 3: Submitting Malformed, Overlong, or Non-Public Input

- **Given:** A user submits an empty string, malformed URL, URL containing control/bidirectional Unicode characters, or a URL longer than `2,048` characters.
- **When:** The submission enters the URL validation and normalization boundary.
- **Then:** URLs over `2,048` characters are rejected (never silently truncated), malformed inputs return clear Thai and English error messages without crashing the app, and raw submitted URLs (including userinfo, path, query, and fragment) are excluded from application logs and error output.

## Technical Plan (Architecture)

### Package Layout & Dependency Rules

The repository is split into three code packages plus offline artifact and test directories:

```text
phishing-url-detector/
├── core/                  # Pure Python + numpy/lightgbm/tldextract/dnspython/httpx; ZERO streamlit/pandas/sklearn
│   ├── contracts.py       # UrlInput, UrlDetectionResult, RiskIndicator, EnrichmentResult, EnrichmentStatus
│   ├── normalizer.py      # URLNormalizer (validation, canonicalization, defang/re-fang, eTLD+1 helper)
│   ├── ngram.py           # Pure Python + NumPy non-pickle hashed char_wb n-gram scorer (host + full-URL)
│   ├── features.py        # LexicalFeatureExtractor (shared by pipeline/ and core/detector.py)
│   ├── explain.py         # TreeSHAP contribution grouping + Thai/English indicator mapping
│   ├── detector.py        # UrlDetector (offline LightGBM Booster + ngram_weights.npz + model_meta.json)
│   ├── enrichment.py      # Opt-in PassiveEnricher (eTLD+1 DNS + allowlisted HTTPS RDAP + protections)
│   └── logging_utils.py   # Stdlib logging wrapper stripping userinfo, path, query, and fragment
├── pipeline/              # Offline training only (requirements-dev.txt); never imported by app/
│   ├── prepare_data.py    # Filtering, normalization, conflict resolution, eTLD+1 70/15/15 split
│   ├── train.py           # Baseline vs. LightGBM, feature-group ablation, Platt check, exports
│   └── evaluate.py        # Random vs. grouped split, calibration metrics, sanity benchmark + Wilson CI
├── app/                   # Thin Streamlit UI (requirements.txt)
│   ├── main.py            # Page layout, Analyzer tab, Evaluation & Threat Model tab
│   ├── enrichment_ui.py   # @st.fragment panel for opt-in passive DNS/RDAP lookups
│   ├── theme.py           # Single CSS module + bundled SIL OFL Thai font registration + Altair theme
│   ├── samples.py         # Defanged curated Thai/global demo URLs (re-fanged only inside adapter)
│   └── assets/fonts/      # Bundled SIL OFL Thai .ttf font files
├── artifacts/             # Single active serving bundle (committed to Git; Git revert handles rollback)
│   ├── model.txt          # Native LightGBM Booster via save_model() (INI text, non-pickle)
│   ├── ngram_weights.npz  # Non-pickle float32 hashed char n-gram weights (allow_pickle=False, SHA-256 verified)
│   ├── model_meta.json    # Schema fingerprint, threshold, risk-tier cutoffs, optional Platt (a, b), versions
│   └── eval_report.json   # Metrics, split overlap assertions, ablation table, sanity benchmark + CIs
└── tests/                 # Unit, mocked enrichment, artifact-size, and memory-budget checks
```

Dependency isolation keeps serving lean: `requirements.txt` contains runtime packages only (pinned exact/minor versions including `streamlit>=1.37` for `@st.fragment`), `requirements-dev.txt` adds training and testing tools (`pandas`, `scikit-learn`, `pytest`), and `packages.txt` declares `libgomp1` required by LightGBM on Streamlit Community Cloud Linux containers. `core/` never imports `streamlit` or `pandas`.

### Data Flows

#### 1. Offline Training Flow (`pipeline/`)

```text
Kaggle CSV (sid321axn/malicious-urls-dataset)
  -> Filter type in ('phishing', 'benign') [drop 'defacement', 'malware']
  -> core.normalizer.URLNormalizer (RFC 3986 host-only lowercasing, scheme normalization, raw Punycode flag)
  -> Deduplicate & drop identical normalized URLs with opposing labels (record counts)
  -> Group by eTLD+1 (offline bundled PSL, include_psl_private_domains=True; IP literals grouped by IP)
  -> Assert 0 overlapping groups across train (70%) / val (15%) / test (15%)
  -> core.features.LexicalFeatureExtractor -> Host/Domain vs. Path/Query feature-group ablation
  -> Train baseline (TF-IDF char n-grams + Logistic Regression) and bounded LightGBM (n_jobs=1)
  -> Check native log-loss calibration on val split; fit pure-JSON Platt scaling (a, b) if ECE improves
  -> Select decision threshold & Low/Medium/High cutoffs on val split
  -> Export artifacts/model.txt (save_model), artifacts/model_meta.json, artifacts/eval_report.json
  -> Compare against random 70/15/15 split & 50-benign + 25-phishing sanity benchmark (Wilson CI)
```

#### 2. Online Inference Flow (`app/` -> `core/`)

```text
User URL (or defanged curated sample -> re-fanged by input adapter)
  -> UrlDetector.analyze(UrlInput)
  -> Validate length (reject >2,048 chars; never truncate) & strip/reject disallowed control/bidi chars
  -> URLNormalizer -> LexicalFeatureExtractor (single-row numpy array; no pandas)
  -> LightGBM Booster raw margin + pred_contrib=True (single-threaded, loaded once via @st.cache_resource)
  -> Pure-JSON calibration: p = sigmoid(a * margin + b) [or sigmoid(margin) if uncalibrated]
  -> Group/deduplicate correlated features -> top-K risk-increasing & protective RiskIndicators (TH/EN)
  -> Return UrlDetectionResult (<50 ms p95 warm) -> UI renders defanged URL via st.text/st.code
```

#### 3. Opt-In Passive Enrichment Flow (`app/enrichment_ui.py` `@st.fragment` -> `core/enrichment.py`)

```text
User clicks opt-in toggle (requires ENABLE_PASSIVE_ENRICHMENT=true)
  -> Check global circuit breaker (per RDAP host) & thread-safe LRU TTL cache
  -> Process-level semaphore (max concurrent lookups) + bounded worker pool (combined 2.5s budget)
  -> Extract eTLD+1 (skip raw IP literals to avoid attacker PTR/beacon probes)
  -> DNS query (dnspython, A/AAAA/NS/MX/TXT, lifetime <= 1.5s) -> validate resolved IPs with is_global (+ ipv4_mapped unwrap)
  -> RDAP HTTPS query (static pinned allowlist; .th/.co.th -> unsupported_tld; follow_redirects=False; TLS verified; <=64 KB cap)
  -> Update LRU cache (positive TTL=1800s; negative 429/timeout TTL=120s) & circuit breaker state
  -> Map canonical EnrichmentStatus -> 4 UI buckets inside @st.fragment without blocking ML verdict
```

### Core Contracts (Schemas & Enums)

Contracts in `core/contracts.py` use typed Python dataclasses (no production code shown):

- `UrlInput`: `raw_url: str`, `source: Literal["user", "sample"]`.
- `RiskIndicator`: `feature_group: str`, `direction: Literal["risk", "protective"]`, `contribution_log_odds: float`, `label_th: str`, `label_en: str`, `detail_th: str`, `detail_en: str`.
- `UrlDetectionResult`: `verdict: Literal["benign", "phishing"]`, `risk_tier: Literal["low", "medium", "high"]`, `probability: float`, `raw_margin: float`, `defanged_url: str`, `normalized_host: str`, `indicators: list[RiskIndicator]`, `inference_ms: float`, `model_version: str`, `error_code: str | None`, `error_message_th: str | None`, `error_message_en: str | None`.
- `EnrichmentStatus` (canonical enum mapped 1-to-1 to UI display buckets):

| `EnrichmentStatus` | UI Display Bucket | Trigger Condition |
| :--- | :--- | :--- |
| `disabled` | `disabled` | Master switch off or toggle unchecked |
| `ok` | `succeeded` | DNS and/or RDAP returned valid records |
| `nxdomain` | `not_found` | DNS `NXDOMAIN` or RDAP `404` |
| `unsupported_tld` | `not_found` | No allowlisted RDAP endpoint (e.g., `.th`, `.co.th`) |
| `ssrf_blocked` | `unavailable` | IP literal submitted or resolved IP failed `is_global` |
| `invalid_input` | `unavailable` | Malformed host or failed validation before lookup |
| `timeout` | `unavailable` | Combined `2.5s` budget or DNS lifetime exceeded |
| `rate_limited` | `unavailable` | Upstream `429` or open circuit breaker cooldown |
| `error` | `unavailable` | TLS failure, oversize response (`>64 KB`), redirect rejected, or other upstream error |

- `EnrichmentResult`: `status: EnrichmentStatus`, `ui_state: Literal["disabled", "succeeded", "not_found", "unavailable"]`, `dns_records: dict[str, list[str]]`, `domain_created_at: str | None`, `registrar: str | None`, `cached: bool`, `elapsed_ms: float`, `note_th: str | None`, `note_en: str | None`.

### URL Normalization, Feature Families & Bias Mitigation

- **`URLNormalizer`:** Rejects inputs longer than `2,048` characters (never silently truncates) and flags/rejects embedded control or bidirectional override characters (`\u202e`, `\u200b`, CR/LF, tabs). Re-fangs curated samples (`hxxp://`, `hxxps://`, `[.]`) solely inside the input adapter. To remove scheme bias, **scheme is excluded from ML features**; missing schemes are prefixed internally with a canonical placeholder strictly for structural parsing. Per RFC 3986, **only scheme and hostname are lowercased**; path and query case are preserved to retain obfuscation and base64 entropy signals. Leading `www.` is stripped uniformly for host comparison. Raw Punycode (`xn--`) presence is captured before any IDNA decoding so homograph markers are not lost.
- **`LexicalFeatureExtractor` families (~25-35 linear-time features, no nested regexes):**
  1. *Host & Domain Structure:* hostname length, subdomain depth, label length stats, IPv4/IPv6 literal flags (including shorthand/hex/octal detection), non-standard port flag, `@` userinfo marker, Punycode (`xn--`) flag, suspicious TLD indicator.
  2. *Character & Entropy Signals:* host/token Shannon entropy, digit ratio, hyphen/dot/special-character counts, percent-encoding density, repeated-character runs.
  3. *Keyword & Brand Tokens:* presence/count of credential/urgency keywords (`login`, `verify`, `bank`, `secure`, `account`, `update`) and global/Thai banking, e-wallet, and delivery brand impersonation tokens positioned outside the registered `eTLD+1`.
  4. *Path & Query Signals (ablation-gated):* path length, query length, parameter count, file-extension/redirect keyword markers — explicitly tested via ablation against the host-only set so features acting purely as DMOZ/Alexa bare-domain proxies are capped or pruned before freezing v1.
- **Defanging rule:** All displayed URLs replace `http://` -> `hxxp://`, `https://` -> `hxxps://`, and `.` -> `[.]`, rendered strictly inside `st.text` or `st.code` (never Markdown auto-linking or `unsafe_allow_html`).

### Dataset Provenance, Split Integrity, Calibration & Artifacts

- **Dataset & conflict rule:** [`sid321axn/malicious-urls-dataset`](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) (record exact snapshot SHA-256, license, and pre-/post-filter row counts in `eval_report.json`). Filter to `type in ('phishing', 'benign')`, dropping `defacement` and `malware`. If two identical normalized URLs carry conflicting labels (`benign` vs. `phishing`), drop both and log the dropped count.
- **Domain grouping:** Use `tldextract` with an offline bundled Public Suffix List snapshot (`suffix_list_urls=()`, `include_psl_private_domains=True` so unrelated tenants on shared hosts like `vercel.app`, `pages.dev`, `github.io` are split separately rather than collapsed). Group IP-literal URLs by canonical IP string. Partition into `70%` train / `15%` validation / `15%` test stratified by class label over groups; assert zero overlapping group keys across all three pairs (train/val, train/test, val/test) and record counts in `eval_report.json`.
- **Model & calibration:** Train bounded LightGBM (`num_leaves=31`, `max_depth=6`, `n_estimators<=400`, `learning_rate=0.05`, `n_jobs=1` for single-threaded determinism and low container contention). Export via `Booster.save_model("artifacts/model.txt")` (reloadable INI text format — **not** `dump_model()` JSON). Compare against a sparse TF-IDF character n-gram + Logistic Regression baseline. On the held-out validation split, measure Brier score, ECE, and log loss for raw LightGBM probabilities vs. Platt scaling (`sigmoid(a * raw_margin + b)` with `a > 0`). Store `(a, b)` as pure JSON floats in `model_meta.json` if Platt improves ECE; otherwise set `(a=1.0, b=0.0)`.
- **Explainability alignment:** `pred_contrib=True` emits additive contributions in raw log-odds (margin) space plus a bias term. Under Platt scaling, scaling each contribution by `a` preserves exact additivity in calibrated log-odds space (`sigmoid(a * (bias + sum(c_i)) + b) == probability`). Correlated features are grouped/capped into at most top-3 risk-increasing and top-3 protective indicators, noting clearly in the UI that contributions represent relative shifts toward phishing or benign rather than direct additive probability points.
- **Risk tiers & acceptance gates:** Derive `decision_threshold` and `Low` / `Medium` / `High` cutoffs from validation Precision/FPR curves and store them in `model_meta.json`. Initial target acceptance gates (documented in `eval_report.json` alongside actual measurements): PR-AUC >= `0.90` on domain-grouped test split, Recall reported at fixed `1%` and `5%` FPR, and curated sanity benchmark (`50` modern complex benign URLs + `25` documented modern abused-host phishing patterns stored defanged in repo) reporting empirical FPR/TPR with 95% Wilson confidence intervals.
- **`model_meta.json` fields:** `model_version`, `feature_schema_version`, `feature_names` (ordered), `feature_schema_hash` (hash covering ordered feature names + normalizer/extractor/PSL versions), `calibration` (`method`, `a`, `b`), `decision_threshold`, `risk_tiers` (`low_max`, `medium_max`), `library_versions`, `trained_at`, and `eval_report_path`. Startup verifies `feature_schema_hash` and fails closed with a clear message on mismatch.

### Passive Enrichment Hardening Details

- **Configuration:** `ENABLE_PASSIVE_ENRICHMENT` read from `st.secrets` then `os.environ` (default `true` as a master switch; the UI toggle always starts unchecked per session so zero network calls occur until explicitly clicked). Setting it to `false` disables all lookups globally without code changes.
- **SSRF & callback prevention:** Query only the extracted `eTLD+1` (skip IP literals). Resolve A/AAAA/NS/MX/TXT via `dnspython` (`lifetime <= 1.5s`). Validate every returned IP with Python's `ipaddress.ip_address`: unwrap `.ipv4_mapped` for IPv6 and require `ip.is_global`.
- **RDAP allowlist & HTTP safety:** Use a static, version-controlled map of TLD -> HTTPS RDAP base URL (derived offline from IANA bootstrap; no runtime bootstrap fetch). Explicitly mark `.th` / `.co.th` and unlisted ccTLDs as `unsupported_tld`. Use `follow_redirects=False` (rejecting redirects instead of pivoting to arbitrary registrar hosts), enforce TLS certificate verification, and cap response bodies at `64 KB`.
- **Timeouts, concurrency, caching, & circuit breaker:** Enforce a `2.5s` combined wall-clock budget across DNS + RDAP via a bounded executor (`max_workers=4`) guarded by a process-level semaphore (`4` concurrent lookups). Cache results in a thread-safe LRU TTL cache (`maxsize=512`, `ttl=1800s` for `ok`/`nxdomain`/`unsupported_tld`, `ttl=120s` for `rate_limited`/`timeout`). Track consecutive failures per RDAP host inside `@st.cache_resource`; open a `120s` cooldown circuit breaker after `3` consecutive failures to fail fast (`<1 ms`).
- **UI isolation:** Render the opt-in enrichment section inside a Streamlit `@st.fragment` so network latency never blocks rendering the instant offline ML verdict.

### Thai-Font UI & Safe Rendering

- Load a bundled SIL OFL Thai `.ttf` font (`Noto Sans Thai` or `Sarabun`) locally inside `app/assets/fonts/` via `app/theme.py` (with CSS fallbacks) so Thai text renders identically even when viewer browsers block external font CDNs.
- Standardize charts on `altair` (bundled with Streamlit) with explicit chart-level Thai font configuration in the Altair theme (`app/theme.py`), avoiding Matplotlib Linux missing-glyph boxes (`□□□`).
- Render all untrusted URLs, DNS records, and RDAP strings exclusively through `st.text` or `st.code` — never Markdown auto-linking or `unsafe_allow_html=True` with dynamic data.

## Alternatives Considered

### Alternative A: Unconstrained `RandomForestClassifier` on 8 Basic Lexical Features (Random 80/20 Split, Accuracy Only)

- **Pros:** Minimal code and quick initial prototype matching common Kaggle tutorials.
- **Cons:** Training on 500k+ rows can exceed GitHub's `100 MB` file limit (estimated `100-300 MB` depending on tree depth and sample count) and strain Streamlit Community Cloud's `~1 GB` RAM cap. Random row splits place URLs from the same registrable domain in both train and test, inflating Accuracy while hiding errors on unseen domains. Accuracy alone conceals False Positive and False Negative trade-offs.
- **Reason for Rejection:** Violates deployment size limits, leaks registrable domains across evaluation splits, and omits required security metrics (PR-AUC, FPR, Confusion Matrix).

### Alternative B: Simultaneous Phishing URL Detector and Malware File Scanner in v1

- **Pros:** Demonstrates two cybersecurity detection modalities in a single initial release.
- **Cons:** Splits implementation effort across unrelated datasets (URL strings vs. PE headers/EMBER), adds public binary file-upload attack surface (size limits, streaming/chunking, temporary-file cleanup), and increases the risk that both detectors remain shallow.
- **Reason for Rejection:** Out of scope for v1; delivering one thoroughly evaluated URL detector is stronger than shipping two partially hardened prototypes.

### Alternative C: Live HTTP GET Scraping / Headless Browser Rendering of Submitted URLs

- **Pros:** Captures rendered page content, redirects, and login-form DOM signals unavailable from the URL string alone.
- **Cons:** Introduces Server-Side Request Forgery (SSRF) risk, notifies attackers when live phishing URLs are inspected, stalls on unreachable hosts, and exposes the serving container to malicious payloads.
- **Reason for Rejection:** Incompatible with safe public demo operation on shared cloud hosting.

### Alternative D: Legacy TCP Port-43 `python-whois`

- **Pros:** Widely referenced in Python tutorials for retrieving domain creation dates.
- **Cons:** Shared cloud egress IPs are often rate-limited or blocked on Port 43, country TLDs (including `.th`/`.co.th`) parse inconsistently across free-text registrar formats, and underlying blocking sockets often ignore `2-3s` timeouts.
- **Reason for Rejection:** Unreliable on Streamlit Community Cloud and prone to thread stalls compared with allowlisted HTTPS RDAP.

### Alternative E: `pickle` / `joblib` Serialization of Custom Pipelines and Calibrators

- **Pros:** Convenience of saving preprocessing transformers, models, and scikit-learn calibrators in one file.
- **Cons:** Deserializing untrusted pickle files executes arbitrary code, and serialized Python classes break across Python, `scikit-learn`, or module-path upgrades.
- **Reason for Rejection:** Fails supply-chain/security hygiene and runtime portability. Native LightGBM `save_model()` INI text plus pure-JSON `model_meta.json` avoids pickling completely.

### Alternative F: Merging `taruntiwarihp/phishing-site-urls` and `sid321axn/malicious-urls-dataset`

- **Pros:** Increases raw row count before deduplication.
- **Cons:** Both Kaggle datasets share overlapping URLs, complicating deduplication and introducing conflicting label provenance (`good`/`bad` generic binary labels in `taruntiwarihp/phishing-site-urls` vs. explicit four-class labels in `sid321axn/malicious-urls-dataset`).
- **Reason for Rejection:** Filtering `sid321axn/malicious-urls-dataset` to `type in ('phishing', 'benign')` yields explicit phishing-specific provenance without cross-source overlap conflicts.

### Alternative G: Sparse Linear Model (TF-IDF Char N-Grams + Logistic Regression) as Primary Serving Model

- **Pros:** Small artifact size, linear inference speed, and direct additive feature weights.
- **Cons:** Lower expressiveness for non-linear interactions between numeric lexical ratios, entropy, subdomain depth, and brand-outside-`eTLD+1` signals; raw n-gram weights are harder to translate into concise Thai/English security explanations.
- **Reason for Rejection:** Retained as the **offline evaluation baseline** in `pipeline/train.py`, while bounded LightGBM serves as the primary model for stronger tabular feature interactions and grouped TreeSHAP explanations.

### Alternative H: XGBoost or CatBoost Instead of LightGBM

- **Pros:** Comparable tabular accuracy and native non-pickle export formats (`save_model`).
- **Cons:** LightGBM provides built-in exact C++ TreeSHAP via `pred_contrib=True`, fast histogram training on 500k+ rows, small INI text model files, and straightforward single-threaded serving (`n_jobs=1`). CatBoost introduces heavier package/wheel footprint and slower cold installs.
- **Reason for Rejection:** LightGBM covers compactness, speed, and native `pred_contrib=True` explainability with lower dependency overhead.

### Alternative I: Isotonic Regression Instead of Platt Scaling for Calibration

- **Pros:** Fits non-monotonic or step-shaped reliability curves more flexibly than sigmoid scaling.
- **Cons:** Produces a piecewise-constant non-linear mapping that requires serializing lookup knots (often via pickle) and breaks the exact linear correspondence with LightGBM's log-odds `pred_contrib=True` contributions.
- **Reason for Rejection:** Parametric Platt scaling (`sigmoid(a * raw_margin + b)`) stores two pure JSON floats in `model_meta.json` and preserves exact additivity in calibrated log-odds space.

### Alternative J: Live External Threat Feeds (Tranco + OpenPhish/URLhaus) Instead of Curated Sanity Set

- **Pros:** Larger, continuously refreshed sample of contemporary benign and phishing domains.
- **Cons:** Adds external feed-fetch instability, licensing/retention concerns for committing active phishing URLs to a public GitHub repo, and churn that breaks reproducible CI/evaluation runs.
- **Reason for Rejection:** A pinned, defanged sanity benchmark (`50` modern complex benign URLs + `25` documented abused-host phishing patterns) guarantees reproducibility and avoids committing live clickable phishing links; 95% Wilson CIs explicitly communicate sample-size uncertainty.

### Alternative K: Generic `BaseDetector[TInput]` Protocol + `DetectorRegistry` in v1

- **Pros:** Exposes a multi-detector plugin structure from day one to illustrate future malware-scanner integration.
- **Cons:** Adds speculative schema and registry maintenance before a second detector exists; binary file scanners (streaming/chunking, temp-file cleanup, multi-second execution) have incompatible lifecycles compared with synchronous `<50 ms` URL scoring and would likely force interface changes later.
- **Reason for Rejection:** Rejected by author: keeping `core/`, `pipeline/`, and `app/` separated behind a concrete typed `UrlDetector` (`UrlInput` -> `UrlDetectionResult`) avoids premature abstraction and keeps v1 simpler until a second detector is built.

### Alternative L: Offline-Only v1 or DNS-Only Enrichment (Deferring HTTPS RDAP)

- **Pros:** Eliminates HTTPS redirect handling, response byte caps, circuit-breaker state, and `.th` RDAP coverage gaps, reducing v1 code size and egress failure modes.
- **Cons:** Provides zero domain-registration-age signal for newly registered phishing domains on TLDs that do support RDAP (such as `.com` and `.org`).
- **Reason for Rejection:** Rejected by author: the portfolio includes an opt-in DNS + allowlisted HTTPS RDAP panel (strictly off by default behind `ENABLE_PASSIVE_ENRICHMENT` and isolated inside `@st.fragment`) to demonstrate SSRF-safe network enrichment controls while keeping offline ML as the instant primary verdict.

## Non-Functional Requirements

- **Security & Privacy:** No `pickle`/`joblib` loading; no HTTP requests to target URLs; strict `2,048`-char input rejection; stdlib `logging` strips URL userinfo, path, query, and fragment (logging only `normalized_host`, latency, status enum, and model version); exception handlers return structured Thai/English messages without leaking raw URLs or stack traces.
- **Performance & Memory Budget:** Warm single-URL offline inference `<50 ms` (p95); model artifact `<25 MB` (stretch goal `<10 MB`). Skipping `pandas` on the single-URL inference path lowers per-request latency and allocation overhead; note that `streamlit` still imports `pandas`, `pyarrow`, and `numpy` at process startup, so an explicit RSS smoke test targets `<400 MB` peak RSS (well below Streamlit Community Cloud's `~1 GB` limit).
- **Rollout & Rollback:** Deploy directly from Git on Streamlit Community Cloud with `artifacts/` holding the single active model bundle. Rollback uses Git revert; `ENABLE_PASSIVE_ENRICHMENT=false` provides an immediate kill switch for outbound lookups without redeploying code.

### Risks & Mitigations

| Risk / Failure Mode | Category | Mitigation | Residual Limit |
| :--- | :--- | :--- | :--- |
| Dataset path/query asymmetry & 2015-2019 era bias | ML Quality | Feature-group ablation, RFC 3986 host-only lowercasing, curated 50-benign + 25-phishing sanity check with 95% Wilson CIs | Compromised legitimate domains & abused SaaS pages (e.g., Google Forms) remain hard for URL-only models |
| Kaggle base rate differs from real-world phishing prevalence | ML Quality | Hold-out Platt calibration, Brier/ECE reporting, documented base-rate caveat in Evaluation tab | Calibrated probabilities reflect dataset prevalence, not live enterprise mail/web traffic |
| `urllib.parse` vs. browser (WHATWG) parser differentials | Security | Reject `>2,048` chars, control/bidi handling, shorthand IPv4 checks, linear-time scanning | Full WHATWG parser equivalence is out of scope because no HTTP fetch occurs |
| RDAP SSRF, redirect pivots, or unkillable socket threads | Security / Reliability | Static allowlist, `follow_redirects=False`, `is_global` + `ipv4_mapped`, `64 KB` cap, semaphore, LRU cache, circuit breaker | Blocked OS sockets inside Python worker threads cannot be force-killed until OS timeout expires |
| `.th` / `.co.th` lack standard IANA RDAP coverage | UX / Coverage | Explicit `unsupported_tld` status mapped to `not_found` UI state and documented limitation | Domain age unavailable for Thai ccTLDs |
| Shared Streamlit Cloud IP rate limits & cold starts | Availability | Opt-in toggle (off by default), negative TTL cache, circuit breaker, `ENABLE_PASSIVE_ENRICHMENT` kill switch | Cold starts after cloud hibernation incur a one-time wake-up and model load delay |
| External DNS/RDAP lookups disclose queried domain | Privacy | Opt-in only, `eTLD+1`-only DNS (no user-specific subdomain beacons), clear UI notice before clicking | Resolvers and RDAP registries still observe the queried `eTLD+1` |
| LightGBM OpenMP runtime dependency on Linux | Deployment | Declare `libgomp1` in `packages.txt` and run container smoke check | Deployment fails if `packages.txt` is removed |

## Detailed Implementation Plan

### Target Files to Create

#### 1. `packages.txt` (Create)
- **Type / Scope:** Streamlit Community Cloud Linux system dependencies
- **Proposed Changes:** Declare `libgomp1` so LightGBM's OpenMP runtime loads cleanly on Linux cloud containers.

#### 2. `requirements.txt` (Create)
- **Type / Scope:** Runtime serving dependencies (Streamlit Cloud)
- **Proposed Changes:** Pin runtime dependencies only: `streamlit>=1.37,<2.0` (required for `@st.fragment`), `lightgbm`, `numpy`, `tldextract`, `dnspython`, `httpx`, and `altair` (explicitly matching the installed Streamlit compatibility band). Exclude `pandas`, `scikit-learn`, `pytest`, and `shap`. Note that Streamlit itself installs `pandas`, `pyarrow`, and `numpy` as transitive dependencies.

#### 3. `requirements-dev.txt` (Create)
- **Type / Scope:** Offline training, evaluation, and testing dependencies
- **Proposed Changes:** Reference `-r requirements.txt` and add `pandas`, `scikit-learn`, `pytest`, `pytest-cov`, `ruff`, and `mypy`.

#### 4. `.streamlit/config.toml` (Create)
- **Type / Scope:** Streamlit app configuration and base theme
- **Proposed Changes:** Set theme palette colors, font base fallback, and `gatherUsageStats = false`. Do not place secrets here; document `ENABLE_PASSIVE_ENRICHMENT` default behavior in `README.md`.

#### 5. `core/__init__.py` (Create)
- **Type / Scope:** Package marker
- **Proposed Changes:** Export public symbols (`UrlInput`, `UrlDetectionResult`, `RiskIndicator`, `EnrichmentResult`, `EnrichmentStatus`, `UrlDetector`, `PassiveEnricher`). Keep zero `streamlit` and zero `pandas` imports.

#### 6. `core/contracts.py` (Create)
- **Type / Scope:** Typed domain contracts and canonical status mapping
- **Proposed Changes:** Define frozen dataclasses and enums matching the Technical Plan: `UrlInput`, `RiskIndicator`, `UrlDetectionResult`, `EnrichmentStatus` (9 values), `EnrichmentResult`, and pure helper `map_status_to_ui_state(status: EnrichmentStatus) -> Literal["disabled", "succeeded", "not_found", "unavailable"]`.

#### 7. `core/normalizer.py` (Create)
- **Type / Scope:** Shared URL validation, canonicalization, defang/re-fang, and `eTLD+1` extraction
- **Proposed Changes:** Implement `URLNormalizer` (linear-time parsing using `urllib.parse`, no nested regexes) with methods:
  - `validate_and_normalize(raw_url: str, source: Literal["user", "sample"]) -> NormalizedUrl | ValidationError` — reject empty strings or inputs `>2,048` characters (never truncate); re-fang `hxxp://`, `hxxps://`, and `[.]` only when `source == "sample"`; reject disallowed control/bidirectional characters (`\u202e`, `\u200b`, CR/LF, tabs); strip scheme from ML features while prefixing a placeholder internally for `urllib.parse`; lowercase scheme and host only (RFC 3986, preserving path/query case); strip leading `www.` uniformly; capture raw Punycode (`xn--`) flag prior to IDNA decoding; detect shorthand/hex/octal IPv4 and IPv6 literals.
  - `extract_etld_plus_one(host: str) -> str` — use offline bundled `tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)`; return canonical IP string when host is an IP literal.
  - `defang_url(url: str) -> str` — replace `http://` -> `hxxp://`, `https://` -> `hxxps://`, and `.` -> `[.]`.
  - Expose `NORMALIZER_VERSION` and `PSL_SNAPSHOT_VERSION` constants for `model_meta.json`'s `feature_schema_hash`.

#### 8. `core/features.py` (Create)
- **Type / Scope:** Shared linear-time lexical/structural feature extractor
- **Proposed Changes:** Implement `LexicalFeatureExtractor` returning an ordered `np.ndarray` (`dtype=np.float32`) plus `FEATURE_NAMES`, `FEATURE_GROUPS` (`host_domain`, `char_entropy`, `keyword_brand`, `path_query`), `EXTRACTOR_VERSION`, and `compute_feature_schema_hash(feature_names, normalizer_version, extractor_version, psl_version) -> str`. Include ~25-35 features covering host structure, entropy/character ratios, credential keywords (`login`, `verify`, `bank`, `secure`, `account`, `update`), global/Thai banking/e-wallet/delivery brand tokens outside `eTLD+1`, and ablation-gated path/query features. Support an optional `enabled_groups` argument so `pipeline/train.py` can ablate path/query features without duplicating extraction code.

#### 9. `core/explain.py` (Create)
- **Type / Scope:** Model-aligned TreeSHAP grouping and Thai/English localization
- **Proposed Changes:** Implement `build_risk_indicators(feature_values, contrib_log_odds, feature_names, top_k=3) -> list[RiskIndicator]`. Scale contributions by Platt slope `a` (from `model_meta.json`) so contributions sit in calibrated log-odds space. Aggregate correlated features inside logical groups (e.g., length features, entropy features, keyword flags), separate risk-increasing (`> 0`) from protective (`< 0`) drivers, cap at top-3 risk and top-3 protective indicators, and map each group to plain Thai and English labels/details.

#### 10. `core/detector.py` (Create)
- **Type / Scope:** Offline ML inference engine
- **Proposed Changes:** Implement `UrlDetector`:
  - `load(model_path: Path, meta_path: Path) -> UrlDetector` — read `model_meta.json`, validate `feature_schema_hash` against `core/features.py` (fail closed raising a typed `ModelCompatibilityError` on mismatch), and load native LightGBM Booster from `artifacts/model.txt` using `Booster(model_file=...)` with `num_threads=1`.
  - `analyze(url_input: UrlInput) -> UrlDetectionResult` — validate/normalize via `URLNormalizer`, build single-row `numpy` array, run `predict(raw_score=True)` and `predict(pred_contrib=True)`, compute `probability = sigmoid(a * raw_margin + b)`, assign `risk_tier` (`low`/`medium`/`high`) from `model_meta.json` cutoffs, attach `RiskIndicator` items via `core/explain.py`, log redacted host/latency/status via `core/logging_utils.py`, and catch unexpected exceptions to return structured Thai/English error fields instead of raw tracebacks.

#### 11. `core/enrichment.py` (Create)
- **Type / Scope:** Hardened opt-in passive DNS + allowlisted HTTPS RDAP enricher
- **Proposed Changes:** Implement:
  - `RDAP_ALLOWLIST: dict[str, str]` — static offline-derived mapping of supported TLDs (e.g., `com`, `net`, `org`, `info`, `io`, `app`, `dev`, `xyz`, etc.) to HTTPS RDAP base URLs; unlisted ccTLDs including `.th`/`.co.th` return `EnrichmentStatus.UNSUPPORTED_TLD`.
  - `is_public_global_ip(raw_ip: str) -> bool` — parse via `ipaddress.ip_address`, unwrap `.ipv4_mapped` for IPv6, return `ip.is_global`.
  - `LRUTTLCache` — thread-safe `OrderedDict` + `threading.Lock` with `maxsize=512`, `positive_ttl_s=1800`, `negative_ttl_s=120`.
  - `HostCircuitBreaker` — thread-safe per-RDAP-host failure counter (`failure_threshold=3`, `cooldown_s=120`).
  - `PassiveEnricher` — check `is_enabled()` (passed from config/env); enforce process-level `threading.BoundedSemaphore(4)` and `ThreadPoolExecutor(max_workers=4)` with combined `2.5s` wall-clock budget; extract `eTLD+1` and skip IP literals (`ssrf_blocked`); resolve A/AAAA/NS/MX/TXT via `dnspython` (`lifetime <= 1.5s`) validating every returned IP via `is_public_global_ip`; query RDAP via `httpx.Client(follow_redirects=False, verify=True, timeout=remaining_budget)` streaming up to `64 KB` max bytes; map every outcome cleanly into `EnrichmentResult` using `map_status_to_ui_state`.

#### 12. `core/logging_utils.py` (Create)
- **Type / Scope:** Privacy-safe stdlib logging helper
- **Proposed Changes:** Configure Python stdlib `logging` (stdout) and provide `log_scan_event(normalized_host, latency_ms, status, model_version, error_code=None)` that never accepts or logs raw URLs, userinfo, path, query, or fragment strings.

#### 13. `data/sanity_urls.json` (Create)
- **Type / Scope:** Curated reproducible sanity benchmark (defanged storage)
- **Proposed Changes:** Store `50` modern complex benign URLs (`.ac.th`, `.go.th`, Thai banking portals, Google Docs, OAuth redirects, SaaS docs with query strings) and `25` documented modern abused-host phishing patterns in **defanged** form (`hxxp://`, `hxxps://`, `[.]`) with `label`, `category`, and `note`. Never commit live clickable phishing URLs.

#### 14. `pipeline/__init__.py` (Create)
- **Type / Scope:** Offline pipeline package marker
- **Proposed Changes:** Empty marker documenting offline-only scope (`requirements-dev.txt`).

#### 15. `pipeline/prepare_data.py` (Create)
- **Type / Scope:** Reproducible dataset ingestion and domain-grouped splitting
- **Proposed Changes:** CLI script accepting `--input-csv` (downloaded `sid321axn/malicious-urls-dataset`) and `--output-dir`: compute input CSV SHA-256; filter strictly to `type in ('phishing', 'benign')` (record dropped `defacement` and `malware` counts); run `core.normalizer.URLNormalizer`; deduplicate exact normalized URLs and drop pairs with conflicting labels (record counts); group by `eTLD+1` (or canonical IP for IP literals); perform deterministic stratified `70/15/15` group split (`train`/`val`/`test`); assert zero overlapping group keys across all three pairs; also write a random `70/15/15` split manifest for leakage-comparison benchmarking; emit `prep_summary.json`.

#### 16. `pipeline/train.py` (Create)
- **Type / Scope:** Model training, feature ablation, calibration, and artifact export
- **Proposed Changes:**
  - Train offline baseline: `TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=20000)` + `LogisticRegression` on `train`, evaluate on `val`/`test`.
  - Run feature-group ablation comparing full feature set vs. host/domain-focused (or path/query-capped) sets on `val` and the curated sanity benign set to pick the v1 `enabled_groups` configuration that minimizes bare-domain proxy bias.
  - Train bounded LightGBM (`num_leaves=31`, `max_depth=6`, `n_estimators<=400`, `learning_rate=0.05`, `n_jobs=1`, early stopping on `val` PR-AUC/log loss).
  - Evaluate raw LightGBM log-loss probabilities vs. Platt scaling (`a > 0, b`) fit on `val`; accept Platt parameters only if validation ECE improves (otherwise `(a=1.0, b=0.0)`).
  - Select `decision_threshold` and `low_max` / `medium_max` cutoffs from validation Precision/FPR curves.
  - Export `artifacts/model.txt` via `Booster.save_model()` and write `artifacts/model_meta.json` (with `feature_schema_hash`, calibration params, cutoffs, library versions, timestamp, and `eval_report_path`).

#### 17. `pipeline/evaluate.py` (Create)
- **Type / Scope:** Comprehensive security and calibration evaluation report generator
- **Proposed Changes:** Compute PR-AUC, F1, Precision, Recall (including Recall at fixed `1%` and `5%` FPR), FPR, Confusion Matrix, Brier score, Expected Calibration Error (ECE), and log loss on both `eTLD+1` grouped test split and random split; evaluate `data/sanity_urls.json` (re-fanged via `URLNormalizer`) reporting empirical FPR/TPR with 95% Wilson confidence intervals; write `artifacts/eval_report.json` with dataset SHA-256, split overlap assertions (`0` across all 3 pairs), ablation results, baseline vs. LightGBM metrics, and random vs. grouped comparison.

#### 18. `app/assets/fonts/` (Create)
- **Type / Scope:** Local Thai typography assets
- **Proposed Changes:** Bundle SIL Open Font License `.ttf` font files (e.g., `NotoSansThai-Regular.ttf` and `NotoSansThai-Bold.ttf`, plus `OFL.txt` license file) for local CSS `@font-face` serving without external CDN dependence.

#### 19. `app/theme.py` (Create)
- **Type / Scope:** Centralized UI styling and Altair Thai font theme
- **Proposed Changes:** Inject `@font-face` CSS referencing bundled `app/assets/fonts/` (with safe fallback stack) for all Streamlit UI text, register and enable an `altair` theme configuring the Thai font family across titles/axes/labels/legends, and keep all custom styling isolated here (`unsafe_allow_html=True` used exclusively for static font/CSS rules — never dynamic user input).

#### 20. `app/samples.py` (Create)
- **Type / Scope:** One-click curated demo samples
- **Proposed Changes:** Load a small display subset of Thai/global benign and phishing samples from `data/sanity_urls.json` (stored defanged, passed with `source="sample"` so `URLNormalizer` re-fangs internally).

#### 21. `app/enrichment_ui.py` (Create)
- **Type / Scope:** Isolated opt-in passive enrichment UI component
- **Proposed Changes:** Render inside `@st.fragment`: read `ENABLE_PASSIVE_ENRICHMENT` from `st.secrets` then `os.environ` (default `true`); show a privacy notice explaining that enabling queries sends the `eTLD+1` domain to external DNS/RDAP servers; keep the toggle unchecked by default per session; display the 4 explicit UI states (`disabled`, `succeeded`, `not_found`, `unavailable`) with `.th`/`.co.th` RDAP note when `status == unsupported_tld`; render all DNS/RDAP text strictly through `st.text`/`st.code`.

#### 22. `app/main.py` (Create)
- **Type / Scope:** Thin Streamlit entry point
- **Proposed Changes:** Load `app/theme.py`; initialize `UrlDetector` and `PassiveEnricher` singletons via `@st.cache_resource` (catching `ModelCompatibilityError` cleanly); render two tabs:
  - **Analyzer Tab (วิเคราะห์ URL):** URL input form, curated sample buttons, instant offline verdict card (calibrated probability, `Low`/`Medium`/`High` risk tier, defanged URL in `st.code`, Thai+English risk-increasing and protective `RiskIndicator` items, log-odds disclaimer note), and the isolated `app/enrichment_ui.py` fragment below the verdict.
  - **Evaluation & Threat Model Tab (ผลประเมินและข้อจำกัด):** Load `artifacts/eval_report.json` and render Altair Thai-font charts (random vs. `eTLD+1` grouped PR-AUC/F1/FPR comparison, confusion matrix, PR curve, calibration/sanity CI summary), ablation table, dataset base-rate caveat, and documented URL-only / WHATWG parser / `.th` RDAP limitations.

#### 23. `artifacts/model.txt`, `artifacts/model_meta.json`, `artifacts/eval_report.json` (Create via `pipeline/`)
- **Type / Scope:** Committed single active model bundle
- **Proposed Changes:** Generated deterministically by running `pipeline/prepare_data.py`, `pipeline/train.py`, and `pipeline/evaluate.py`; committed to Git for Streamlit Community Cloud deployment (rollback via Git revert).

#### 24. `tests/` Suite (Create)
- `tests/test_normalizer.py`: bare domains, missing schemes, RFC 3986 host-only lowercasing (path/query case preserved), `>2,048` rejection (no truncation), control/bidi rejection, raw Punycode (`xn--`) preservation, `@` userinfo, IPv4/IPv6/shorthand IP detection, defang/re-fang adapter, `include_psl_private_domains=True` grouping for `vercel.app`/`github.io`/IP literals.
- `tests/test_features.py`: deterministic vector ordering, linear-time execution on `2,048`-char hostile inputs (no ReDoS stall), `enabled_groups` ablation toggle, `feature_schema_hash` changes when normalizer/extractor/PSL version changes, brand-outside-`eTLD+1` logic.
- `tests/test_detector_and_explain.py`: schema-hash mismatch fail-closed test, Platt calibration + `pred_contrib` additivity check (`sigmoid(a * (bias + sum(c_i)) + b) == probability`), grouped top-3 risk/protective indicators, structured error return without raw URL leakage, import-boundary assertion (`core/` imports neither `streamlit` nor `pandas`).
- `tests/test_enrichment.py`: mocked DNS/RDAP tests for all 9 `EnrichmentStatus` values, `ipaddress` `is_global` + `::ffff:127.0.0.1` rejection, redirect rejection (`follow_redirects=False`), `>64 KB` response cap, `.th`/`.co.th` -> `unsupported_tld`, LRU TTL eviction/expiry, semaphore concurrency limit, and circuit breaker open/cooldown/recovery.
- `tests/test_artifacts_smoke.py`: artifact size check (`<25 MB`, report whether `<10 MB` stretch goal is met), warm single-URL p95 inference latency (`<50 ms` over 200 calls), `eval_report.json` zero-overlap assertions across all 3 split pairs, and peak RSS smoke check (`<400 MB` via `psutil` or `resource`).

#### 25. `README.md` (Create)
- **Type / Scope:** Portfolio documentation and reproduction guide
- **Proposed Changes:** Document problem framing, architecture diagram, reproduction steps (Kaggle dataset download, `pipeline/` commands, `pytest`), Streamlit Community Cloud deployment (`packages.txt`, `ENABLE_PASSIVE_ENRICHMENT` env/secret), honest limitations (URL-only blind spots, base-rate shift, `.th` RDAP), and license notes (including SIL OFL font attribution).

### Verification Plan

- **Static Analysis & Linting:** `ruff check core pipeline app tests` and `mypy core pipeline` (must pass with zero errors).
- **Unit & Mocked Integration Tests:** `pytest -q --cov=core --cov-report=term-missing` (target `>=85%` line coverage on `core/`, verifying all 9 `EnrichmentStatus` paths, import boundaries, fail-closed manifest check, and `2,048`-char input rejection).
- **Evaluation & Bias Verification:** Re-run `pipeline/prepare_data.py`, `pipeline/train.py`, and `pipeline/evaluate.py`; verify `artifacts/eval_report.json` reports `0` overlapping `eTLD+1`/IP groups across train/val/test, baseline vs. LightGBM metrics, ablation table, calibration Brier/ECE/log loss, and `data/sanity_urls.json` Wilson CIs.
- **Artifact & Performance Smoke Check:** `pytest tests/test_artifacts_smoke.py` verifies `artifacts/model.txt` `<25 MB` (stretch goal `<10 MB`), warm single-URL inference `<50 ms` (p95), and process RSS `<400 MB`.
- **Manual UI & Deployment Check:** Run `streamlit run app/main.py` locally and after deploying to Streamlit Community Cloud; confirm crisp Thai font rendering in UI text and Altair charts, non-clickable defanged URL display, instant verdict render independent of the opt-in enrichment fragment, and clean `unsupported_tld` display for a `.th` sample domain.

---

*Drafted with EGM*
