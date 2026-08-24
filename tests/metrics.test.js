import test from 'node:test';
import assert from 'node:assert/strict';
import { classificationMetrics, percentile } from '../src/evaluation/metrics.js';

test('classification metrics calculate confusion matrix and macro scores', () => {
  const report = classificationMetrics(
    ['a', 'a', 'b', 'b'],
    ['a', 'b', 'b', 'unknown'],
    ['a', 'b'],
  );
  assert.equal(report.accuracy, 0.5);
  assert.equal(report.unclassifiedRate, 0.25);
  assert.deepEqual(report.confusionMatrix, [[1, 1, 0], [0, 1, 1]]);
  assert(report.macroF1 > 0 && report.macroF1 < 1);
});

test('percentile returns the nearest-rank value', () => {
  assert.equal(percentile([1, 2, 3, 4, 5], 95), 5);
  assert.equal(percentile([1, 2, 3, 4, 5], 50), 3);
});
