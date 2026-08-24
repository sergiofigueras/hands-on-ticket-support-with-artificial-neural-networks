import test from 'node:test';
import assert from 'node:assert/strict';
import { generateDataset, validateDataset } from '../src/data/generate.js';
import { CATEGORIES } from '../src/data/templates.js';

test('synthetic dataset generation is reproducible and valid', () => {
  const first = generateDataset({ seed: 123, trainPerCategory: 4, validationPerCategory: 2, testPerCategory: 3 });
  const second = generateDataset({ seed: 123, trainPerCategory: 4, validationPerCategory: 2, testPerCategory: 3 });
  assert.deepEqual(first, second);
  assert.equal(validateDataset(first), true);
  assert.equal(first.length, CATEGORIES.length * 9);
});

test('test split uses different template titles from the training split', () => {
  const rows = generateDataset({ seed: 9, trainPerCategory: 5, validationPerCategory: 2, testPerCategory: 4 });
  const trainTitles = new Set(rows.filter((row) => row.split === 'train').map((row) => row.title));
  const exactLeaks = rows.filter((row) => row.split === 'test' && trainTitles.has(row.title));
  assert.deepEqual(exactLeaks, []);
});
