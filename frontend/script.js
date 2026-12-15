const API = 'http://127.0.0.1:5000';

// ─────────────────────────────────────────
// CANVAS SETUP
// ─────────────────────────────────────────
const canvas = document.getElementById('canvas');
const ctx    = canvas.getContext('2d');
let drawing  = false;
let hasDrawn = false;
let activeTab = 'draw';
let uploadedImage = null;

// Init canvas
ctx.fillStyle = '#000';
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = '#fff';
ctx.lineWidth   = 12;
ctx.lineCap     = 'round';
ctx.lineJoin    = 'round';

// Brush size
document.getElementById('brushSize').addEventListener('input', function() {
  ctx.lineWidth = this.value;
  document.getElementById('brushVal').textContent = this.value;
});

function getPos(e) {
  const r = canvas.getBoundingClientRect();
  if (e.touches) {
    return {
      x: e.touches[0].clientX - r.left,
      y: e.touches[0].clientY - r.top
    };
  }
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}

canvas.addEventListener('mousedown',  e => { drawing = true; ctx.beginPath(); const p = getPos(e); ctx.moveTo(p.x, p.y); });
canvas.addEventListener('mousemove',  e => { if (!drawing) return; const p = getPos(e); ctx.lineTo(p.x, p.y); ctx.stroke(); hasDrawn = true; updatePredictBtn(); });
canvas.addEventListener('mouseup',    () => drawing = false);
canvas.addEventListener('mouseleave', () => drawing = false);

canvas.addEventListener('touchstart',  e => { e.preventDefault(); drawing = true; ctx.beginPath(); const p = getPos(e); ctx.moveTo(p.x, p.y); }, { passive: false });
canvas.addEventListener('touchmove',   e => { e.preventDefault(); if (!drawing) return; const p = getPos(e); ctx.lineTo(p.x, p.y); ctx.stroke(); hasDrawn = true; updatePredictBtn(); }, { passive: false });
canvas.addEventListener('touchend',    () => drawing = false);

// ─────────────────────────────────────────
// TABS
// ─────────────────────────────────────────
function switchTab(tab) {
  activeTab = tab;
  document.querySelectorAll('.tab').forEach((t, i) => {
    t.classList.toggle('active', (i === 0 && tab === 'draw') || (i === 1 && tab === 'upload'));
  });
  document.getElementById('tab-draw').classList.toggle('active', tab === 'draw');
  document.getElementById('tab-upload').classList.toggle('active', tab === 'upload');
  updatePredictBtn();
}

// ─────────────────────────────────────────
// FILE UPLOAD
// ─────────────────────────────────────────
function handleDrop(e) {
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
}

function handleFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = ev => {
    uploadedImage = ev.target.result;
    document.getElementById('previewImg').src = uploadedImage;
    document.getElementById('previewWrap').classList.remove('hidden');
    updatePredictBtn();
  };
  reader.readAsDataURL(file);
}

// ─────────────────────────────────────────
// HELPERS
// ─────────────────────────────────────────
function updatePredictBtn() {
  const btn = document.getElementById('predictBtn');
  btn.disabled = !(
    (activeTab === 'draw' && hasDrawn) ||
    (activeTab === 'upload' && uploadedImage)
  );
}

function clearAll() {
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  hasDrawn      = false;
  uploadedImage = null;
  document.getElementById('previewWrap').classList.add('hidden');
  document.getElementById('previewImg').src = '';
  document.getElementById('fileInput').value = '';
  document.getElementById('resultBox').classList.add('hidden');
  document.getElementById('placeholder').style.display = 'block';
  updatePredictBtn();
}

// Shape icons map
const shapeIcons = {
  circle: '●', square: '■', rectangle: '▬', triangle: '▲',
  star: '★', apple: '🍎', bat: '🦇', bird: '🐦', butterfly: '🦋',
  camel: '🐪', car: '🚗', cat: '🐱', chicken: '🐔', crown: '👑',
  cup: '🥤', deer: '🦌', dog: '🐕', elephant: '🐘', face: '😊',
  fish: '🐟', frog: '🐸', guitar: '🎸', hammer: '🔨', hat: '🎩',
  heart: '❤️', horse: '🐴', jar: '🫙', key: '🔑', octopus: '🐙',
  pencil: '✏️', shoe: '👟', spoon: '🥄', tree: '🌳', truck: '🚚',
  turtle: '🐢', watch: '⌚'
};

function getIcon(name) {
  const lower = name.toLowerCase();
  for (const [k, v] of Object.entries(shapeIcons)) {
    if (lower.includes(k)) return v;
  }
  return '🔷';
}

// ─────────────────────────────────────────
// SERVER STATUS CHECK
// ─────────────────────────────────────────
async function checkServer() {
  const badge = document.getElementById('statusBadge');
  try {
    const res  = await fetch(`${API}/health`);
    const data = await res.json();
    badge.textContent = `Server online — ${data.total_classes} classes loaded`;
    badge.className   = 'badge online';
  } catch {
    badge.textContent = 'Server offline — run python app.py';
    badge.className   = 'badge offline';
  }
}
checkServer();

// ─────────────────────────────────────────
// PREDICT
// ─────────────────────────────────────────
async function predict() {
  const btn = document.getElementById('predictBtn');
  btn.textContent = 'Classifying...';
  btn.disabled    = true;

  // Get image data
  let imageData;
  if (activeTab === 'draw') {
    imageData = canvas.toDataURL('image/png');
  } else {
    imageData = uploadedImage;
  }

  try {
    const res  = await fetch(`${API}/predict`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ image: imageData })
    });
    const data = await res.json();

    if (data.error) {
      alert('Error: ' + data.error);
      return;
    }

    showResult(data);

  } catch (err) {
    alert('Cannot connect to server. Make sure python app.py is running.');
  } finally {
    btn.textContent = 'Classify Shape';
    btn.disabled    = false;
  }
}

// ─────────────────────────────────────────
// SHOW RESULT
// ─────────────────────────────────────────
function showResult(data) {
  document.getElementById('placeholder').style.display = 'none';
  document.getElementById('resultBox').classList.remove('hidden');

  // Shape name and icon
  document.getElementById('shapeName').textContent = data.shape;
  document.getElementById('shapeIcon').textContent = getIcon(data.shape);
  document.getElementById('datasetTag').textContent =
    `Dataset: ${data.dataset} | Total classes: ${data.total_classes}`;

  // Confidence ring animation
  const conf   = data.confidence;
  const ring   = document.getElementById('confRing');
  const circum = 213.6;
  ring.style.strokeDashoffset = circum - (conf / 100) * circum;
  document.getElementById('confNum').textContent = conf.toFixed(1);

  // Color ring by confidence
  if (conf >= 75)      ring.style.stroke = '#28a745';
  else if (conf >= 50) ring.style.stroke = '#ffc107';
  else                 ring.style.stroke = '#dc3545';

  // HMT Patterns
  const hmtGrid = document.getElementById('hmtGrid');
  hmtGrid.innerHTML = '';
  const hmtLabels = {
    isolated:  'Isolated points',
    corner_tl: 'Top-left corners',
    corner_tr: 'Top-right corners',
    end_n:     'Line ends'
  };
  for (const [key, count] of Object.entries(data.hmt_patterns)) {
    const label    = hmtLabels[key] || key;
    const detected = count > 0;
    hmtGrid.innerHTML += `
      <div class="hmt-card ${detected ? 'detected' : ''}">
        <span class="hmt-label">${label}</span>
        <span class="hmt-count">${count}</span>
      </div>`;
  }

  // Top 10 probability bars
  const barsDiv = document.getElementById('probBars');
  barsDiv.innerHTML = '';
  const entries = Object.entries(data.top10);
  entries.forEach(([label, pct], i) => {
    barsDiv.innerHTML += `
      <div class="bar-row">
        <div class="bar-header">
          <span class="bar-label">${label}</span>
          <span class="bar-pct">${pct}%</span>
        </div>
        <div class="bar-bg">
          <div class="bar-fill ${i === 0 ? 'top' : ''}"
               style="width: ${pct}%"></div>
        </div>
      </div>`;
  });
}