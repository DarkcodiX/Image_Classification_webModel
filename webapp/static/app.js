const form = document.getElementById('upload-form');
const input = document.getElementById('image');
const dropzone = document.getElementById('dropzone');
const preview = document.getElementById('preview');
const previewImg = document.getElementById('preview-img');
const clearBtn = document.getElementById('clear-preview');
const results = document.getElementById('results');
const predictedEl = document.getElementById('predicted-class');
const probsList = document.getElementById('probs-list');
const submitBtn = document.getElementById('submit-btn');
const btnLabel = document.querySelector('#submit-btn .btn-label');
const spinner = document.querySelector('#submit-btn .spinner');
const radialFill = document.getElementById('radial-fill');
const radialText = document.getElementById('radial-text');

// Helpers
function setLoading(loading) {
  if (loading) {
    submitBtn.classList.add('loading');
    submitBtn.disabled = true;
    btnLabel.textContent = 'Predicting...';
  } else {
    submitBtn.classList.remove('loading');
    submitBtn.disabled = false;
    btnLabel.textContent = 'Predict';
  }
}

function setConfidence(percent) {
  const clamped = Math.max(0, Math.min(100, percent));
  radialFill.setAttribute('stroke-dasharray', `${clamped}, 100`);
  radialText.textContent = `${clamped.toFixed(0)}%`;
}

function animateBars() {
  const fills = document.querySelectorAll('.bar .fill');
  fills.forEach((f) => {
    const w = f.getAttribute('data-width') || '0%';
    requestAnimationFrame(() => {
      f.style.width = w;
    });
  });
}

function showPreview(file) {
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  preview.classList.remove('hidden');
}

function clearPreview() {
  input.value = '';
  previewImg.src = '';
  preview.classList.add('hidden');
}

// Drag & Drop
['dragenter','dragover'].forEach(evt => dropzone.addEventListener(evt, (e) => {
  e.preventDefault();
  e.stopPropagation();
  dropzone.classList.add('hover');
}));
['dragleave','drop'].forEach(evt => dropzone.addEventListener(evt, (e) => {
  e.preventDefault();
  e.stopPropagation();
  dropzone.classList.remove('hover');
}));
dropzone.addEventListener('drop', (e) => {
  const file = e.dataTransfer.files && e.dataTransfer.files[0];
  if (!file) return;
  input.files = e.dataTransfer.files;
  showPreview(file);
});
dropzone.addEventListener('click', () => input.click());
dropzone.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });

// Input change
input.addEventListener('change', () => {
  const file = input.files && input.files[0];
  if (!file) return;
  showPreview(file);
});

clearBtn.addEventListener('click', clearPreview);

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const file = input.files && input.files[0];
  if (!file) {
    alert('Please choose an image');
    return;
  }

  const fd = new FormData();
  fd.append('image', file);

  setLoading(true);
  results.classList.remove('hidden');
  predictedEl.textContent = '—';
  setConfidence(0);
  probsList.innerHTML = '';

  try {
    const res = await fetch('/predict', { method: 'POST', body: fd });
    const data = await res.json();

    if (!data.ok) {
      predictedEl.textContent = 'Error';
      setConfidence(0);
      alert(data.error || 'Prediction failed');
      setLoading(false);
      return;
    }

    predictedEl.textContent = data.predicted_class;
    setConfidence((data.confidence || 0) * 100);

    // Render all probabilities
    const probs = data.all_probabilities || {};
    probsList.innerHTML = '';
    Object.keys(probs).forEach((cls) => {
      const pct = Math.max(0, Math.min(100, probs[cls] * 100));
      const item = document.createElement('div');
      item.className = 'prob-item';
      item.innerHTML = `
        <div class="prob-name">${cls}</div>
        <div class="bar"><div class="fill" data-width="${pct.toFixed(2)}%"></div></div>
      `;
      probsList.appendChild(item);
    });

    // Animate bars after insertion
    animateBars();
  } catch (err) {
    console.error(err);
    predictedEl.textContent = 'Error';
    setConfidence(0);
    alert('Network or server error');
  } finally {
    setLoading(false);
  }
});