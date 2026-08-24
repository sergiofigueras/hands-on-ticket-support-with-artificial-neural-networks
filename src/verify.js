import path from 'node:path';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { loadModelBundle } from './models/modelBundle.js';
import { RulesEngine } from './models/rulesEngine.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const bundle = await loadModelBundle(path.join(root, 'artifacts'));
const rules = new RulesEngine();

const examples = new Map([
  ['billing', 'billing'],
  ['account-access', 'account_access'],
  ['technical', 'technical_issue'],
  ['security', 'security'],
  ['feature-request', 'feature_request'],
  ['cancellation', 'cancellation'],
  ['general-question', 'general_question'],
]);

for (const [name, expectedCategory] of examples) {
  const ticket = JSON.parse(
    await readFile(path.join(root, 'examples', `${name}.json`), 'utf8'),
  );

  const predictions = {
    rules: rules.classify(ticket).category,
    ml: bundle.machineLearning.classify(ticket).category,
    neural: bundle.neuralNetwork.classify(ticket).category,
  };

  console.log(`${name}:`, predictions);

  for (const [engine, category] of Object.entries(predictions)) {
    if (category !== expectedCategory) {
      throw new Error(
        `${engine} predicted ${category} for ${name}; expected ${expectedCategory}.`,
      );
    }
  }
}

if (bundle.metadata.featureCount !== bundle.vectorizer.featureNames.length) {
  throw new Error('Feature-count mismatch between metadata and vectorizer.');
}

for (const engine of ['rules', 'machineLearning', 'neuralNetwork']) {
  const report = bundle.metrics[engine];
  if (!report) throw new Error(`Missing metrics for ${engine}.`);
  if (!Number.isFinite(report.category.macroF1)) {
    throw new Error(`Invalid category macro F1 for ${engine}.`);
  }
}

if (!Array.isArray(bundle.trainingHistory.overfitCategory)) {
  throw new Error('Missing intentional overfitting experiment history.');
}

console.log(`Verification succeeded for model ${bundle.metadata.modelVersion}.`);
