import ipaddress
import logging
import os
import pickle
import socket
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from flask import Flask, jsonify, render_template, request, session
from flask_session import Session

from text_utils import clean_text

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Label convention used by model.pkl (must match train_model.py):
#   0 = Fake news
#   1 = Real news
# Both /detect and /detect_url map the raw prediction through this one
# helper, so the two endpoints can never disagree on what 0/1 mean.
# ----------------------------------------------------------------------
LABEL_REAL = 1


def label_to_result(raw_prediction: int) -> str:
    return "Real News" if int(raw_prediction) == LABEL_REAL else "Fake News"


HISTORY_LIMIT = 6
MAX_URL_TEXT_CHARS = 4000
MIN_TEXT_CHARS = 20

app = Flask(__name__)

# SECRET_KEY: read from the environment in production. A random fallback
# is generated for local development so the app still runs out of the
# box, but it changes on every restart (invalidating old sessions) -
# that's expected for a dev-only fallback, never rely on it in production.
app.secret_key = os.environ.get("SECRET_KEY") or os.urandom(32)
if not os.environ.get("SECRET_KEY"):
    logger.warning(
        "SECRET_KEY is not set in the environment - using a random "
        "development key. Set SECRET_KEY before deploying to production."
    )

app.config['SESSION_TYPE'] = 'filesystem'
app.config['SESSION_FILE_DIR'] = os.path.join(os.getcwd(), 'flask_session')
app.config['SESSION_PERMANENT'] = False
app.config['SESSION_USE_SIGNER'] = True

# Created at import time (not inside `if __name__ == "__main__"`) so this
# also runs under gunicorn/Render, which imports app.py as a module and
# never executes that block.
os.makedirs(app.config['SESSION_FILE_DIR'], exist_ok=True)
Session(app)

# ----------------------------------------------------------------------
# Load the trained model + vectorizer once at startup.
# ----------------------------------------------------------------------
vectorizer = None
model = None
try:
    with open('model.pkl', 'rb') as f:
        vectorizer, model = pickle.load(f)
    logger.info("Model loaded successfully")
except FileNotFoundError:
    logger.error("model.pkl not found - predictions will fail until it exists.")
except Exception:
    logger.exception("Failed to load model.pkl")


def model_ready() -> bool:
    return vectorizer is not None and model is not None


# ----------------------------------------------------------------------
# SSRF guard for /detect_url: block requests aimed at localhost, private
# networks, link-local and other non-public addresses. This is a
# reasonable, simple check for a demo project - not a substitute for a
# hardened outbound proxy in a real production deployment (in
# particular, a redirect from an allowed URL to an internal address
# after this check runs is not covered).
# ----------------------------------------------------------------------
def is_safe_public_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    hostname = parsed.hostname
    if not hostname:
        return False
    if hostname.lower() in ("localhost",):
        return False
    try:
        resolved_ips = {info[4][0] for info in socket.getaddrinfo(hostname, None)}
    except socket.gaierror:
        return False

    for ip_str in resolved_ips:
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return False
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            return False
    return True


def add_to_history(text_preview: str, prediction: str, confidence: float) -> None:
    history = session.get('history', [])
    history.insert(0, {
        'text': text_preview,
        'prediction': prediction,
        'confidence': confidence,
        'timestamp': pd.Timestamp.now().strftime('%H:%M:%S'),
    })
    session['history'] = history[:HISTORY_LIMIT]
    session.modified = True


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/detect_url", methods=["POST"])
def detect_url():
    url = request.form.get("news_url", "").strip()

    if not url.startswith(("http://", "https://")):
        return jsonify({"error": "Please enter a valid URL starting with http:// or https://"}), 400

    if not is_safe_public_url(url):
        return jsonify({"error": "That URL can't be analyzed. Please use a public news article link."}), 400

    if not model_ready():
        return jsonify({"error": "The detection model is unavailable right now. Please try again shortly."}), 503

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                      '(KHTML, like Gecko) Chrome/124.0 Safari/537.36',
        'Accept-Language': 'en-US,en;q=0.9',
    }

    # --- Fetch the page, and surface the REAL reason if it fails ---
    try:
        response = requests.get(url, headers=headers, timeout=10, allow_redirects=True)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        return jsonify({"error": "The site took too long to respond. Try pasting the article text instead."}), 400
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response is not None else "?"
        if status == 403:
            return jsonify({"error": "This site blocked the request (HTTP 403 - bot protection). "
                                      "Please copy-paste the article text instead."}), 400
        return jsonify({"error": f"The site returned an error (HTTP {status}). "
                                  f"Please copy-paste the article text instead."}), 400
    except requests.exceptions.ConnectionError:
        return jsonify({"error": "Couldn't connect to that site. Check the URL, or paste the text instead."}), 400
    except requests.exceptions.RequestException:
        logger.warning("URL fetch failed for %s", url, exc_info=True)
        return jsonify({"error": "Couldn't fetch that URL. Please paste the article text instead."}), 400

    # --- Extract article text ---
    try:
        soup = BeautifulSoup(response.content, 'html.parser')

        text = ' '.join(p.get_text() for p in soup.find_all('p') if len(p.get_text()) > 20)
        if len(text) < 100:
            article = soup.find('article') or soup.find('div', class_='article-body') or soup.find('main')
            if article:
                text = ' '.join(p.get_text() for p in article.find_all('p') if len(p.get_text()) > 20)
        if len(text) < 100:
            text = soup.get_text()

        text = ' '.join(text.split())[:MAX_URL_TEXT_CHARS]
    except Exception:
        logger.exception("Failed to parse HTML for %s", url)
        return jsonify({"error": "Couldn't read that page's content. Please paste the article text instead."}), 400

    if len(text) < 100:
        # Most likely cause: JS-rendered page (React/Vue site) where the raw
        # HTML has no real text - this scraper can't execute JavaScript.
        return jsonify({"error": "Couldn't find readable article text on that page "
                                  "(the site may load content via JavaScript). "
                                  "Please paste the article text instead."}), 400

    # --- Model prediction (same preprocessing as /detect) ---
    try:
        text_clean = clean_text(text)
        news_vector = vectorizer.transform([text_clean])
        raw_prediction = model.predict(news_vector)[0]
        model_confidence = round(float(model.predict_proba(news_vector)[0].max()) * 100, 1)
    except Exception:
        logger.exception("Model prediction failed for URL %s", url)
        return jsonify({"error": "Something went wrong while analyzing this article. Please try again."}), 500

    result = label_to_result(raw_prediction)

    add_to_history(f"Source: {urlparse(url).netloc}", result, model_confidence)

    return jsonify({
        "prediction": result,
        "confidence": model_confidence,
        "confidence_type": "model",
        "source": "URL Analysis",
        "url": url,
    })


@app.route("/detect", methods=["POST"])
def detect():
    news_text = request.form.get("newsText", "")

    if not news_text or len(news_text.strip()) < MIN_TEXT_CHARS:
        return jsonify({"error": f"Please enter at least {MIN_TEXT_CHARS} characters"}), 400

    if not model_ready():
        return jsonify({"error": "The detection model is unavailable right now. Please try again shortly."}), 503

    text_clean = clean_text(news_text)
    text_lower = text_clean.lower()

    # ---- Lightweight, transparent rule checks -----------------------
    # These exist to catch obvious spam/clickbait patterns the model
    # alone may under-weight. They are explainability heuristics on top
    # of the model, not a replacement for it - the API always reports
    # which one produced the final confidence value via
    # "confidence_type".
    fake_patterns = [
        'free', 'win', 'giveaway', 'dm', 'claim', 'urgent', 'cure',
        'shocked', 'secret', 'miracle', 'guaranteed', 'shocking',
    ]
    fake_score = sum(1 for word in fake_patterns if word in text_lower)

    letters_only = news_text.replace(' ', '')
    caps_ratio = sum(1 for c in letters_only if c.isupper()) / max(1, len(letters_only))
    is_clickbait = caps_ratio > 0.35 or '!!!' in news_text or '100%' in news_text

    health_hoax = (
        any(word in text_lower for word in ['garlic', 'turmeric'])
        and any(word in text_lower for word in ['cancer', 'cure', 'kill'])
    )
    rule_triggered = health_hoax or fake_score >= 1 or is_clickbait

    # ---- Model prediction (always runs) ------------------------------
    try:
        news_vector = vectorizer.transform([text_clean])
        raw_prediction = model.predict(news_vector)[0]
        model_confidence = round(float(model.predict_proba(news_vector)[0].max()) * 100, 1)
    except Exception:
        logger.exception("Model prediction failed for pasted text")
        return jsonify({"error": "Something went wrong while analyzing this text. Please try again."}), 500

    model_result = label_to_result(raw_prediction)

    if rule_triggered:
        # A heuristic override fired. Be explicit that this confidence
        # value is rule-adjusted, not the raw model probability.
        result = "Fake News"
        confidence = max(model_confidence, 93.0)
        confidence_type = "heuristic"
    else:
        result = model_result
        confidence = model_confidence
        confidence_type = "model"

    confidence = round(confidence, 1)
    preview = news_text[:100] + "..." if len(news_text) > 100 else news_text
    add_to_history(preview, result, confidence)

    return jsonify({
        "prediction": result,
        "confidence": confidence,
        "confidence_type": confidence_type,
    })


@app.route("/history")
def get_history():
    return jsonify(session.get('history', []))


@app.route("/clear_history", methods=["POST"])
def clear_history():
    session.pop('history', None)
    return jsonify({"status": "cleared"})


@app.errorhandler(404)
def not_found(_err):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def server_error(_err):
    logger.exception("Unhandled server error")
    return jsonify({"error": "Something went wrong on our end. Please try again."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
