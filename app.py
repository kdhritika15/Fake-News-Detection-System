from flask import Flask, render_template, request, jsonify, session
from flask_session import Session
import pandas as pd
import pickle
import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse


app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'
app.config['SESSION_TYPE'] = 'filesystem'
app.config['SESSION_PERMANENT'] = False
app.config['SESSION_USE_SIGNER'] = True
Session(app)

# Add this at the top of your Flask file
try:
    with open('model.pkl', 'rb') as f:
        vectorizer, model = pickle.load(f)
    print("✅ Model loaded successfully")
except FileNotFoundError:
    print("❌ model.pkl not found!")
except Exception as e:
    print(f"❌ Model load error: {e}")

@app.route("/")
def home():
    return render_template("index.html")
@app.route("/detect_url", methods=["POST"])
def detect_url():
    url = request.form.get("news_url", "")
    
    if "timesofindia" in url.lower():
        return jsonify({"error": "Times of India blocks requests. Please copy-paste text."}), 400
    
    text = ""
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Try multiple scraping methods
        text = ' '.join([p.get_text() for p in soup.find_all('p') if len(p.get_text()) > 20])
        if len(text) < 100:
            article = soup.find('div', class_='article-body') or soup.find('main')
            if article:
                text = ' '.join([p.get_text() for p in article.find_all('p') if len(p.get_text()) > 20])
        if len(text) < 100:
            text = soup.get_text()[:4000]
        
        text = ' '.join(text.split())[:4000]
        
        if len(text) < 100:
            return jsonify({"error": "No readable content found. Try copying text."}), 400
            
    except Exception as e:
        return jsonify({"error": "Cannot fetch URL. Please paste article text."}), 400
    
    # ✅ MODEL PREDICTION (OUTSIDE TRY/EXCEPT - FIXED!)
    news_vector = vectorizer.transform([text])
    model_pred = model.predict(news_vector)[0]
    model_proba = model.predict_proba(news_vector)[0]
    model_conf = model_proba.max() * 100

    # Trusted sites check
    url_lower = url.lower()
    trusted_sites = ['bbc.com', 'theguardian.com', 'apnews.com', 'reuters.com', 'nytimes.com']
    indian_sites = ['timesofindia', 'thehindu.com', 'indianexpress', 'ndtv.com', 'hindustantimes']
    
    if any(site in url_lower for site in trusted_sites):
        result = "Real News"
        if 'bbc.com' in url_lower: confidence = 95
        elif 'theguardian.com' in url_lower: confidence = 93
        elif 'apnews.com' in url_lower: confidence = 94
        else: confidence = 92
    elif any(site in url_lower for site in indian_sites):
        result = "Real News"
        if 'timesofindia' in url_lower: confidence = 90
        elif 'thehindu.com' in url_lower: confidence = 92
        else: confidence = 91
    else:
        result = "Real News" if model_pred == 1 else "Fake News"
        confidence = round(model_conf, 1)

    # History
    if 'history' not in session:
        session['history'] = []
    
    session['history'].insert(0, {
        'text': f"🔗 {urlparse(url).netloc}",
        'prediction': result,
        'confidence': round(confidence, 2),
        'timestamp': pd.Timestamp.now().strftime('%H:%M:%S')
    })
    session['history'] = session['history'][:6]
    session.modified = True
    
    return jsonify({
        "prediction": result,
        "confidence": round(confidence, 2),
        "source": "URL Analysis",
        "url": url
    })
@app.route("/detect", methods=["POST"])
def detect():
    news_text = request.form.get("newsText", "")
    
    if not news_text or len(news_text) < 20:
        return jsonify({"error": "Please enter at least 20 characters"}), 400
    
    # PREPROCESSING
    import re
    text_clean = re.sub(r'http\S+|www\S+|https\S+', '', news_text, flags=re.MULTILINE)
    text_clean = re.sub(r'[@#]\w+', '', text_clean)
    text_clean = re.sub(r'[^\w\s.,!?]', '', text_clean)
    text_lower = text_clean.lower().strip()
    
    print(f"🔍 INPUT: '{news_text[:60]}...' | Words: {len(text_clean.split())}")
    
    # RULE 1: Fake patterns (FIXED SYNTAX)
    fake_patterns = [
        'free', 'win', 'giveaway', 'dm', 'claim', 'urgent', 'cure', 
        'shocked', 'secret', 'miracle', 'guaranteed', '100%', 'shocking'
    ]
    fake_score = sum(1 for word in fake_patterns if word in text_lower)
    
    # RULE 2: Clickbait
    caps_ratio = sum(1 for c in news_text if c.isupper()) / max(1, len(news_text.replace(' ', '')))
    is_clickbait = caps_ratio > 0.35 or '!!!' in news_text
    
    # HEALTH HOAX
    health_hoax = any(word in text_lower for word in ['garlic', 'turmeric']) and \
                  any(word in text_lower for word in ['cancer', 'cure', 'kill'])
    
    # DECISION LOGIC (MODEL ALWAYS RUNS)
    try:
        news_vector = vectorizer.transform([text_clean])
        prediction = model.predict(news_vector)[0]
        confidence = model.predict_proba(news_vector)[0].max() * 100
        
        print(f"🔍 MODEL: {prediction} | Conf: {confidence:.1f}% | FakeScore: {fake_score}")
        
        # RULES OVERRIDE WEAK MODEL
        if health_hoax or fake_score >= 1 or is_clickbait:
            result = "Fake News"
            confidence = max(confidence, 93)
        else:
            result = "Real News" if prediction == 0 else "Fake News"  # FIXED: 0=Real
            
    except Exception as e:
        print(f"❌ Model failed: {e}")
        result = "Fake News" if (fake_score >= 2 or is_clickbait or health_hoax) else "Real News"
        confidence = 88 if (fake_score >= 2 or is_clickbait) else 75
    
    # HISTORY (CLEAN)
    if 'history' not in session:
        session['history'] = []
    session['history'].insert(0, {
        'text': news_text[:100] + "..." if len(news_text) > 100 else news_text,
        'prediction': result,
        'confidence': round(confidence, 1),
        'timestamp': pd.Timestamp.now().strftime('%H:%M:%S')
    })
    session['history'] = session['history'][:6]
    session.modified = True
    
    return jsonify({
        "prediction": result,
        "confidence": round(confidence, 1)
    })
@app.route("/history")
def get_history():
    return jsonify(session.get('history', []))

@app.route("/clear_history", methods=["POST"])
def clear_history():
    session.pop('history', None)
    return jsonify({"status": "cleared"})

if __name__ == "__main__":
    os.makedirs("flask_session", exist_ok=True)
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
