import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { readFile } from 'node:fs/promises';
import { loadModelBundle } from '../src/models/modelBundle.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

test('bundled trained models load and classify the billing example', async () => {
  const bundle = await loadModelBundle(path.join(root, 'artifacts'));
  const ticket = JSON.parse(await readFile(path.join(root, 'examples', 'billing.json'), 'utf8'));
  const ml = bundle.machineLearning.classify(ticket);
  const neural = bundle.neuralNetwork.classify(ticket);
  assert.equal(bundle.vectorizer.featureNames.length, bundle.metadata.featureCount);
  assert.equal(ml.category, 'billing');
  assert.equal(neural.category, 'billing');
  assert.equal(ml.modelVersion, bundle.metadata.modelVersion);
});
