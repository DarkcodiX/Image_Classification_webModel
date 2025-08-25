const form = document.getElementById('upload-form');
const input = document.getElementById('image');
const preview = document.getElementById('preview');
const previewImg = document.getElementById('preview-img');
const results = document.getElementById('results');
const predictedEl = document.getElementById('predicted-class');
const confidenceEl = document.getElementById('confidence');
const probsList = document.getElementById('probs-list');

input.addEventListener('change', () => {
  const file = input.files && input.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  preview.classList.remove('hidden');
});

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const file = input.files && input.files[0];
  if (!file) {
    alert('Please choose an image');
    return;
  }

  const fd = new FormData();
  fd.append('image', file);

  predictedEl.textContent = 'Predicting...';
  confidenceEl.textContent = '—';
  probsList.innerHTML = '';
  results.classList.remove('hidden');

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      body: fd,
    });
    const data = await res.json();

    if (!data.ok) {
      predictedEl.textContent = 'Error';
      confidenceEl.textContent = '—';
      alert(data.error || 'Prediction failed');
      return;
    }

    predictedEl.textContent = data.predicted_class;
    confidenceEl.textContent = `${(data.confidence * 100).toFixed(2)}%`;

    // Render all probabilities
    probsList.innerHTML = '';
    const probs = data.all_probabilities || {};
    Object.keys(probs).forEach((cls) => {
      const pct = Math.max(0, Math.min(100, probs[cls] * 100));
      const item = document.createElement('div');
      item.className = 'prob-item';
      item.innerHTML = `
        <div class="prob-name">${cls}</div>
        <div class="bar"><div class="fill" style="width: ${pct.toFixed(2)}%"></div></div>
      `;
      probsList.appendChild(item);
    });
  } catch (err) {
    console.error(err);
    predictedEl.textContent = 'Error';
    confidenceEl.textContent = '—';
    alert('Network or server error');
  }
});