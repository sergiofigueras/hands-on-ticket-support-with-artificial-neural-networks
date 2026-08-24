import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadModelBundle } from './models/modelBundle.js';
import { RulesEngine } from './models/rulesEngine.js';
import { CATEGORIES, PRIORITIES } from './data/templates.js';
import { readJsonLines } from './utils/files.js';
import { averageLatency, classificationMetrics, percentile } from './evaluation/metrics.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function evaluate(engine, rows) {
  const results = rows.map((row) => engine.classify(row));
  const latencies = results.map(({ latencyMs }) => latencyMs);
  return {
    category: classificationMetrics(rows.map((row) => row.category), results.map((result) => result.category), CATEGORIES),
    priority: classificationMetrics(rows.map((row) => row.priority), results.map((result) => result.priority), PRIORITIES),
    latencyMs: { average: averageLatency(latencies), p95: percentile(latencies, 95) },
  };
}

const bundle = await loadModelBundle(process.env.ARTIFACTS_DIR ?? path.join(root, 'artifacts'));
const dataset = await readJsonLines(path.join(root, 'data', 'support-tickets.jsonl'));
const testRows = dataset.filter((row) => row.split === 'test');
const report = {
  rules: evaluate(new RulesEngine(), testRows),
  machineLearning: evaluate(bundle.machineLearning, testRows),
  neuralNetwork: evaluate(bundle.neuralNetwork, testRows),
};

console.log(JSON.stringify(report, null, 2));
