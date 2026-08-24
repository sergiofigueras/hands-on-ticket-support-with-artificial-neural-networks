import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createApplication } from '../src/server.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

async function withServer(callback) {
  const application = await createApplication({ artifactsDirectory: path.join(root, 'artifacts') });
  await new Promise((resolve) => application.server.listen(0, '127.0.0.1', resolve));
  const address = application.server.address();
  const baseUrl = `http://127.0.0.1:${address.port}`;
  try {
    await callback(baseUrl);
  } finally {
    await new Promise((resolve, reject) => application.server.close((error) => error ? reject(error) : resolve()));
  }
}

test('HTTP API exposes health, model metrics, and comparison inference', async () => {
  await withServer(async (baseUrl) => {
    const health = await fetch(`${baseUrl}/health`).then((response) => response.json());
    assert.equal(health.status, 'ok');

    const metricsResponse = await fetch(`${baseUrl}/v1/models/metrics`);
    assert.equal(metricsResponse.status, 200);
    const metrics = await metricsResponse.json();
    assert(metrics.machineLearning.category.macroF1 > 0.5);

    const response = await fetch(`${baseUrl}/v1/tickets/classify/compare`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        id: 'api-test',
        title: 'The same payment appears two times',
        description: 'Matching debits appeared for one renewal.',
        customerTier: 'pro',
        product: 'billing',
        previousTickets: 1,
      }),
    });
    assert.equal(response.status, 200);
    const payload = await response.json();
    assert.equal(payload.predictions.rules.category, 'billing');
    assert.equal(payload.predictions.machineLearning.category, 'billing');
    assert.equal(payload.predictions.neuralNetwork.category, 'billing');
  });
});

test('HTTP API rejects an empty ticket', async () => {
  await withServer(async (baseUrl) => {
    const response = await fetch(`${baseUrl}/v1/tickets/classify/ml`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ title: '', description: '' }),
    });
    assert.equal(response.status, 400);
  });
});
