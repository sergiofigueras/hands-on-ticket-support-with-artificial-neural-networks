const form = document.querySelector('#ticket-form');
const status = document.querySelector('#status');
const results = document.querySelector('#results');
const agreement = document.querySelector('#agreement');
const metricsContainer = document.querySelector('#metrics');

const examples = [
  {
    id: 'dashboard-example-billing',
    title: 'The same payment appears two times',
    description: 'I can see a pair of matching debits for one subscription renewal.',
    customerTier: 'pro',
    product: 'billing',
    previousTickets: 1,
  },
  {
    id: 'dashboard-example-security',
    title: 'Someone else is using my profile',
    description: 'I found activity and settings changes that I never performed.',
    customerTier: 'business',
    product: 'security',
    previousTickets: 0,
  },
  {
    id: 'dashboard-example-technical',
    title: 'Data stopped flowing between systems',
    description: 'Recent changes never reach the connected platform.',
    customerTier: 'business',
    product: 'integrations',
    previousTickets: 2,
  },
  {
    id: 'dashboard-example-feature',
    title: 'Please consider this enhancement',
    description: 'Saving reusable filters would remove repetitive work for our team.',
    customerTier: 'pro',
    product: 'dashboard',
    previousTickets: 0,
  },
];
let exampleIndex = 0;

function percent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function formatLabel(value) {
  return String(value).replaceAll('_', ' ');
}

function currentTicket() {
  return {
    id: `dashboard-${Date.now()}`,
    title: document.querySelector('#title').value,
    description: document.querySelector('#description').value,
    customerTier: document.querySelector('#customerTier').value,
    product: document.querySelector('#product').value,
    previousTickets: Number(document.querySelector('#previousTickets').value),
  };
}

function renderExplanation(prediction) {
  if (prediction.engine === 'rules') {
    const rules = prediction.explanation.triggeredRules;
    return rules.length
      ? `<div class="term-list">${rules.map((rule) => `<span class="term">${rule.id}</span>`).join('')}</div>`
      : '<p>No exact deterministic category rule matched.</p>';
  }

  const terms = prediction.explanation.topInputTerms ?? [];
  return `<div class="term-list">${terms.map((term) => `<span class="term">${term.feature}</span>`).join('')}</div>`;
}

function resultCard(title, prediction) {
  return `
    <article class="result-card">
      <h3>${title}</h3>
      <div class="prediction">${formatLabel(prediction.category)}</div>
      <div class="priority">${prediction.priority} priority</div>
      <div class="stat-list">
        <div class="stat"><span>Confidence</span><strong>${percent(prediction.confidence)}</strong></div>
        <div class="stat"><span>Latency</span><strong>${prediction.latencyMs.toFixed(3)} ms</strong></div>
        <div class="stat"><span>Low confidence</span><strong>${prediction.lowConfidence ? 'yes' : 'no'}</strong></div>
      </div>
      <div class="explanation">
        ${prediction.explanation.method ? `<strong>${prediction.explanation.method}</strong>` : '<strong>Explicit keyword and phrase rules</strong>'}
        ${renderExplanation(prediction)}
      </div>
    </article>`;
}

async function classify(ticket) {
  const response = await fetch('/v1/tickets/classify/compare', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(ticket),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error ?? 'Classification failed.');
  return payload;
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  status.textContent = 'Running three engines...';
  try {
    const payload = await classify(currentTicket());
    results.innerHTML = [
      resultCard('Deterministic rules', payload.predictions.rules),
      resultCard('Classical Machine Learning', payload.predictions.machineLearning),
      resultCard('Neural network', payload.predictions.neuralNetwork),
    ].join('');
    agreement.textContent = payload.agreement ? 'All engines agree' : 'Engines disagree';
    agreement.className = payload.agreement ? 'badge' : 'badge disagree';
    status.textContent = `Completed in ${payload.totalLatencyMs.toFixed(3)} ms.`;
  } catch (error) {
    status.textContent = error.message;
  }
});

document.querySelector('#load-example').addEventListener('click', () => {
  exampleIndex = (exampleIndex + 1) % examples.length;
  const ticket = examples[exampleIndex];
  for (const key of ['title', 'description', 'customerTier', 'product', 'previousTickets']) {
    document.querySelector(`#${key}`).value = ticket[key];
  }
});

function metricCard(name, report) {
  return `
    <article class="metric-card">
      <h3>${name}</h3>
      <div class="metric-value">${percent(report.category.macroF1)}</div>
      <div class="metric-sub">Category macro F1</div>
      <div class="stat-list">
        <div class="stat"><span>Category accuracy</span><strong>${percent(report.category.accuracy)}</strong></div>
        <div class="stat"><span>Priority macro F1</span><strong>${percent(report.priority.macroF1)}</strong></div>
        <div class="stat"><span>Unclassified</span><strong>${percent(report.category.unclassifiedRate)}</strong></div>
        <div class="stat"><span>Average latency</span><strong>${report.latencyMs.average.toFixed(3)} ms</strong></div>
      </div>
    </article>`;
}

function drawLossChart(canvas, history) {
  const context = canvas.getContext('2d');
  const width = canvas.width;
  const height = canvas.height;
  const padding = 48;
  context.clearRect(0, 0, width, height);

  const values = history.flatMap((row) => [row.trainingLoss, row.validationLoss]);
  const maximum = Math.max(...values, 0.01);
  const x = (index) => padding + (index / Math.max(1, history.length - 1)) * (width - padding * 2);
  const y = (value) => height - padding - (value / maximum) * (height - padding * 2);

  context.strokeStyle = '#263247';
  context.lineWidth = 1;
  for (let line = 0; line <= 4; line += 1) {
    const yPosition = padding + (line / 4) * (height - padding * 2);
    context.beginPath();
    context.moveTo(padding, yPosition);
    context.lineTo(width - padding, yPosition);
    context.stroke();
  }

  const drawSeries = (key, color) => {
    context.strokeStyle = color;
    context.lineWidth = 3;
    context.beginPath();
    history.forEach((row, index) => {
      const pointX = x(index);
      const pointY = y(row[key]);
      if (index === 0) context.moveTo(pointX, pointY);
      else context.lineTo(pointX, pointY);
    });
    context.stroke();
  };

  drawSeries('trainingLoss', '#86f7c3');
  drawSeries('validationLoss', '#7bb7ff');
  context.fillStyle = '#9eaac0';
  context.font = '14px system-ui';
  context.fillText('training', padding, 24);
  context.fillStyle = '#86f7c3';
  context.fillRect(padding + 62, 14, 22, 4);
  context.fillStyle = '#9eaac0';
  context.fillText('validation', padding + 105, 24);
  context.fillStyle = '#7bb7ff';
  context.fillRect(padding + 180, 14, 22, 4);
}

async function loadReports() {
  const [metricsResponse, historyResponse] = await Promise.all([
    fetch('/v1/models/metrics'),
    fetch('/v1/models/training-history'),
  ]);
  const metrics = await metricsResponse.json();
  const history = await historyResponse.json();

  metricsContainer.innerHTML = [
    metricCard('Deterministic rules', metrics.rules),
    metricCard('Classical Machine Learning', metrics.machineLearning),
    metricCard('Neural network', metrics.neuralNetwork),
  ].join('');

  drawLossChart(document.querySelector('#ml-chart'), history.logisticCategory);
  drawLossChart(document.querySelector('#neural-chart'), history.neuralCategory);
  drawLossChart(document.querySelector('#overfit-chart'), history.overfitCategory);
}

await loadReports();
form.requestSubmit();
