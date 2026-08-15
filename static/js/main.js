/* =========================================================
   TruthGuard front-end logic
   Talks to the exact same Flask endpoints as before:
     POST /detect        (field: newsText)  -> {prediction, confidence} | {error}
     POST /detect_url     (field: news_url)  -> {prediction, confidence, source, url} | {error}
     GET  /history                          -> [{text, prediction, confidence, timestamp}, ...]
     POST /clear_history
   ========================================================= */

const RING_CIRCUMFERENCE = 2 * Math.PI * 42; // matches r=42 on the confidence ring SVG

let historyCache = [];

function $(id){ return document.getElementById(id); }

/* ---------- Mobile nav ---------- */
function initNav(){
  const toggle = $('navToggle');
  const links = $('navLinks');
  if(!toggle || !links) return;
  toggle.addEventListener('click', () => {
    const isOpen = links.classList.toggle('open');
    toggle.setAttribute('aria-expanded', String(isOpen));
  });
  links.querySelectorAll('a').forEach(a => {
    a.addEventListener('click', () => {
      links.classList.remove('open');
      toggle.setAttribute('aria-expanded', 'false');
    });
  });
}

/* ---------- History ---------- */
async function loadHistory(){
  try{
    const res = await fetch('/history');
    historyCache = await res.json();
    renderHistory();
  }catch(err){
    console.log('History not available yet');
  }
}

async function clearHistory(){
  try{
    await fetch('/clear_history', { method: 'POST' });
    historyCache = [];
    renderHistory();
  }catch(err){
    console.log('Could not clear history');
  }
}

function escapeHtml(str){
  const div = document.createElement('div');
  div.textContent = str == null ? '' : String(str);
  return div.innerHTML;
}

function renderHistory(){
  const list = $('historyList');
  if(!list) return;

  if(!historyCache || historyCache.length === 0){
    list.innerHTML = `<li class="history-empty">No checks yet — analyze a headline above and it will show up here.</li>`;
    return;
  }

  list.innerHTML = historyCache.slice(0, 6).map(item => {
    const verified = item.prediction === 'Real News';
    const stateClass = verified ? 'is-verified' : 'is-flagged';
    const icon = verified ? 'fa-check' : 'fa-xmark';
    return `
      <li class="history-item ${stateClass}">
        <div class="history-icon"><i class="fas ${icon}"></i></div>
        <div class="history-content">
          <div class="history-top-row">
            <span class="history-verdict">${escapeHtml(item.prediction)}</span>
            <span class="history-time">${escapeHtml(item.timestamp || '')}</span>
          </div>
          <div class="history-text">${escapeHtml(item.text)}</div>
        </div>
        <div class="history-confidence">${escapeHtml(item.confidence)}%</div>
      </li>
    `;
  }).join('');
}

/* ---------- Result rendering ---------- */
function showLoading(){
  const panel = $('resultPanel');
  panel.style.display = 'block';
  panel.className = 'result-panel state-loading';
  panel.innerHTML = `
    <div class="result-loading">
      <div class="spinner-ring" aria-hidden="true"></div>
      <span>Analyzing content against the verification model…</span>
    </div>
  `;
}

function showError(message){
  const panel = $('resultPanel');
  panel.style.display = 'block';
  panel.className = 'result-panel state-error';
  panel.innerHTML = `
    <div class="result-error-body">
      <i class="fas fa-triangle-exclamation"></i>
      <span>${escapeHtml(message)}</span>
    </div>
  `;
}

function showResult(data){
  const panel = $('resultPanel');
  const verified = data.prediction === 'Real News';
  const confidence = Math.max(0, Math.min(100, Number(data.confidence) || 0));
  const dashoffset = RING_CIRCUMFERENCE * (1 - confidence / 100);

  panel.style.display = 'block';
  panel.className = 'result-panel ' + (verified ? 'state-verified' : 'state-flagged');

  const sourceChip = data.source
    ? `<span class="meta-chip"><i class="fas fa-layer-group"></i> ${escapeHtml(data.source)}</span>`
    : '';
  const urlChip = data.url
    ? `<span class="meta-chip"><i class="fas fa-link"></i> <a href="${escapeHtml(data.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(data.url.length > 46 ? data.url.slice(0, 46) + '…' : data.url)}</a></span>`
    : '';

  panel.innerHTML = `
    <div class="result-body">
      <div class="verdict-badge">
        <i class="fas ${verified ? 'fa-check' : 'fa-xmark'}"></i>
      </div>
      <div class="verdict-main">
        <div class="verdict-tag">${verified ? 'Looks credible' : 'Potentially fake news'}</div>
        <div class="verdict-title">${escapeHtml(data.prediction)}</div>
        <div class="verdict-meta">
          ${sourceChip}
          ${urlChip}
        </div>
      </div>
      <div class="confidence-ring-wrap">
        <svg class="confidence-ring" viewBox="0 0 96 96">
          <circle class="track" cx="48" cy="48" r="42"></circle>
          <circle class="fill" cx="48" cy="48" r="42"
            stroke-dasharray="${RING_CIRCUMFERENCE}"
            stroke-dashoffset="${RING_CIRCUMFERENCE}"></circle>
          <text x="48" y="53" text-anchor="middle" class="confidence-value">${confidence}%</text>
        </svg>
        <div class="confidence-caption">Confidence</div>
      </div>
    </div>
  `;

  // animate the ring fill on next frame
  requestAnimationFrame(() => {
    const fillCircle = panel.querySelector('.confidence-ring .fill');
    if(fillCircle) fillCircle.style.strokeDashoffset = String(dashoffset);
  });
}

/* ---------- Analyze flow ---------- */
async function analyzeContent(content, endpoint){
  showLoading();
  try{
    const paramName = endpoint === '/detect_url' ? 'news_url' : 'newsText';
    const formData = `${paramName}=${encodeURIComponent(content)}`;

    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: formData
    });

    const data = await response.json();

    if(data.error){
      showError(data.error);
      return;
    }

    await loadHistory();
    showResult(data);

  }catch(err){
    showError('Something went wrong reaching the verification service. Please try again.');
  }
}

function updateCharCount(){
  const textarea = $('newsText');
  const counter = $('charCount');
  if(!textarea || !counter) return;
  const len = textarea.value.trim().length;
  counter.textContent = `${len} characters`;
  counter.classList.toggle('warn', len > 0 && len < 20);
}

function initForm(){
  const form = $('newsForm');
  if(!form) return;

  const textarea = $('newsText');
  if(textarea){
    textarea.addEventListener('input', updateCharCount);
    updateCharCount();
  }

  form.addEventListener('submit', function(e){
    e.preventDefault();

    const url = $('newsUrl').value.trim();
    const text = $('newsText').value.trim();
    const errorMsg = $('errorMsg');

    errorMsg.style.display = 'none';

    if(url && (url.startsWith('http://') || url.startsWith('https://'))){
      analyzeContent(url, '/detect_url');
      return;
    }

    if(text.length >= 20){
      analyzeContent(text, '/detect');
      return;
    }

    errorMsg.style.display = 'flex';
    errorMsg.innerHTML = `<i class="fas fa-triangle-exclamation"></i> Enter a link starting with http:// or https://, or paste at least 20 characters of article text.`;
  });
}

document.addEventListener('DOMContentLoaded', () => {
  initNav();
  initForm();
  $('clearHistoryBtn')?.addEventListener('click', clearHistory);
  loadHistory();
});
