# TruthGuard — AI News Verification

A Flask web app that estimates whether a news article, URL, or social post
resembles reliable or unreliable reporting, using a TF-IDF + Logistic
Regression classifier trained on a labeled news dataset.

> **This is a decision-support demo, not a fact-checking authority.**
> See [Limitations & disclaimer](#limitations--disclaimer).

---

## Features

- **Paste text or a URL.** Analyze pasted article text, a tweet/WhatsApp
  forward/social caption, or a live article URL (the app fetches and
  extracts the readable text automatically).
- **Verdict + confidence score.** Every result is a clear "Real News" /
  "Fake News" label with a 0–100% confidence score.
- **Confidence transparency.** The API reports whether a confidence value
  is the model's raw probability or a rule-adjusted heuristic score (see
  [Confidence score](#confidence-score)), and the UI labels it accordingly.
- **Session history.** Your last 6 checks are kept for your browser
  session, with a one-click clear.
- **Clean error handling.** Invalid URLs, blocked/slow sites, unreadable
  pages, and short input all return a specific, user-facing message
  instead of a stack trace.

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Flask, Flask-Session (filesystem-backed sessions) |
| ML | scikit-learn (TF-IDF + Logistic Regression), pandas |
| URL scraping | requests, BeautifulSoup4 |
| Frontend | Static HTML/CSS/JS (no framework/build step) |
| Deployment | Gunicorn on Render |

## Machine learning approach

**Model:** TF-IDF vectorizer + Logistic Regression, trained on the
[Fake and Real News Dataset](dataset/) (`Fake.csv` / `True.csv`), a
common benchmark dataset of ~45,000 labeled news articles.

**Labels:** `0 = Fake`, `1 = Real`. This convention is defined once in
`train_model.py` and consumed consistently by both API endpoints in
`app.py` via a single `label_to_result()` helper, so the two endpoints
can never disagree about what a raw prediction of `0` or `1` means.

**Preprocessing:** Training and inference both call the *same*
`clean_text()` function from `text_utils.py` (lowercase, strip URLs,
strip @mentions/#hashtags, keep letters only). Keeping this identical
between training and inference matters: if the model is trained on text
cleaned one way and then queried with text cleaned a different way at
prediction time, accuracy silently degrades.

**Training pipeline** (`train_model.py`):

```
dataset (Fake.csv, True.csv)
  → balance classes (downsample the larger class)
  → clean_text() on the combined title + body
  → train/test split (80/20, stratified)
  → fit TF-IDF on the TRAINING split only
  → transform both splits with that fitted vectorizer
  → train Logistic Regression on the training split
  → evaluate on the held-out test split
  → save (vectorizer, model) to model.pkl
```

Fitting TF-IDF only on the training split (not the full dataset) avoids
data leakage — the vectorizer's vocabulary and IDF weights are never
influenced by text the model is later evaluated on.

**Reported metrics** (printed by `train_model.py`, from the held-out
test split, not the training data): accuracy, precision, recall,
F1-score, and a confusion matrix. On this dataset the model scores
around **98–99%** on all four — the two source datasets in this
benchmark are known to be strongly separable, so this figure reflects
genuine dataset separability rather than an inflated or cherry-picked
number, but see [Limitations](#limitations--disclaimer) for why that
doesn't mean 98–99% real-world accuracy.

### Confidence score

`/detect` layers a few transparent, explainable **rule checks** on top
of the model (obvious spam words, excessive capitalization/`!!!`,
a "garlic/turmeric cures cancer"-style health-hoax pattern). If a rule
fires, the response is `confidence_type: "heuristic"` and the score is
boosted to at least 93% — this is a rule-adjusted score, not the raw
model probability, and both the API and the UI say so explicitly.
Otherwise the response is `confidence_type: "model"` and the score is
the classifier's own `predict_proba` output. `/detect_url` always
reports `confidence_type: "model"`, since it has no rule layer.

## API endpoints

| Method | Endpoint | Body / params | Returns |
|---|---|---|---|
| GET | `/` | — | Renders the TruthGuard UI |
| POST | `/detect` | form: `newsText` | `{prediction, confidence, confidence_type}` or `{error}` |
| POST | `/detect_url` | form: `news_url` | `{prediction, confidence, confidence_type, source, url}` or `{error}` |
| GET | `/history` | — | Array of the last 6 checks in this session |
| POST | `/clear_history` | — | `{status: "cleared"}` |

## How to run locally

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Recommended) set a secret key for session signing
export SECRET_KEY="replace-with-a-long-random-string"     # macOS/Linux
set SECRET_KEY=replace-with-a-long-random-string           # Windows cmd

# 4. Run the app
python app.py
```

Open **http://127.0.0.1:5000**. If `SECRET_KEY` isn't set, the app still
runs using a random key generated at startup (fine for local testing —
it just means sessions/history reset on every restart).

## How to train the model

The trained model is already committed as `model.pkl`, so this step is
optional unless you want to retrain it (e.g. after changing
`text_utils.py` or the dataset).

```bash
python train_model.py
```

This reads `dataset/Fake.csv` and `dataset/True.csv`, retrains the
TF-IDF + Logistic Regression pipeline, prints accuracy/precision/recall/
F1/confusion-matrix on a held-out test split, and overwrites `model.pkl`.

## Deployment (Render)

`render.yaml` is already configured:

```yaml
services:
  - type: web
    name: fake-news-detection-system
    env: python
    buildCommand: "pip install -r requirements.txt"
    startCommand: "gunicorn app:app"
    envVars:
      - key: SECRET_KEY
        generateValue: true
```

`generateValue: true` tells Render to generate a random `SECRET_KEY` and
inject it as an environment variable automatically, so a real secret
never has to live in source control.

To deploy: push this repo to GitHub/GitLab, create a new **Blueprint**
(or **Web Service**) on Render pointing at the repo — Render will read
`render.yaml`, run `pip install -r requirements.txt`, and start the app
with `gunicorn app:app`.

## Limitations & disclaimer

- **Not a fact-checker.** The model recognizes *writing-style patterns*
  correlated with unreliable reporting in its training data — it does
  not verify facts, check sources, or understand current events. Always
  cross-check important claims against trusted primary sources.
- **Dataset-specific accuracy.** The ~98–99% test accuracy reflects
  performance on the same dataset/domain/time-period the model was
  trained on. Real-world articles — especially ones covering topics or
  publications outside that training data — will likely see lower
  accuracy. Treat every result as one signal, not a verdict.
- **URL scraping is best-effort.** JavaScript-rendered sites, paywalled
  articles, and sites that block automated requests may fail to extract
  readable text; pasting the article text directly is the reliable
  fallback for those cases.
- **SSRF guard is basic.** `/detect_url` rejects requests to localhost,
  private, loopback, link-local, and other non-public IP ranges before
  fetching. It does **not** re-validate the destination of HTTP
  redirects, so a malicious server could in principle redirect the
  fetch to an internal address after the initial check passes. That's
  an acceptable, simple mitigation for a demo project — a production
  deployment would want a hardened egress proxy or an allowlist.
- **Session storage.** Prediction history is stored server-side via
  Flask-Session's filesystem backend, scoped to the browser session
  (nothing sensitive — just recent verdicts + a text preview). This is
  fine for a single-instance demo deployment; a multi-instance
  production deployment would want a shared store (e.g. Redis) instead
  of local disk.

