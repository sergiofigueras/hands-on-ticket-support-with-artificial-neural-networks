import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { generateDataset, validateDataset } from './data/generate.js';
import { CATEGORIES, PRIORITIES } from './data/templates.js';
import { TfidfVectorizer } from './preprocessing/tfidf.js';
import { SoftmaxRegression } from './models/softmaxRegression.js';
import { NeuralNetworkClassifier } from './models/neuralNetwork.js';
import { RulesEngine } from './models/rulesEngine.js';
import { StatisticalTicketEngine } from './models/modelBundle.js';
import { averageLatency, classificationMetrics, percentile } from './evaluation/metrics.js';
import { ensureDirectory, writeJson, writeJsonLines } from './utils/files.js';

const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function encode(values, labels) {
  const index = new Map(labels.map((label, labelIndex) => [label, labelIndex]));
  return values.map((value) => {
    const encoded = index.get(value);
    if (encoded === undefined) throw new Error(`Unknown label: ${value}`);
    return encoded;
  });
}

function byteLength(value) {
  return Buffer.byteLength(JSON.stringify(value), 'utf8');
}

function parseArguments(argv) {
  const options = {
    seed: 42,
    generateOnly: false,
    artifactsDirectory: path.join(projectRoot, 'artifacts'),
    datasetPath: path.join(projectRoot, 'data', 'support-tickets.jsonl'),
  };

  for (let index = 0; index < argv.length; index += 1) {
    const argument = argv[index];
    if (argument === '--generate-only') options.generateOnly = true;
    else if (argument === '--seed') options.seed = Number(argv[++index]);
    else if (argument === '--artifacts-dir') options.artifactsDirectory = path.resolve(argv[++index]);
    else if (argument === '--dataset') options.datasetPath = path.resolve(argv[++index]);
    else throw new Error(`Unknown argument: ${argument}`);
  }
  return options;
}

function evaluateEngine(engine, rows) {
  const results = rows.map((row) => engine.classify(row));
  const latencies = results.map(({ latencyMs }) => latencyMs);
  return {
    category: classificationMetrics(
      rows.map(({ category }) => category),
      results.map(({ category }) => category),
      CATEGORIES,
    ),
    priority: classificationMetrics(
      rows.map(({ priority }) => priority),
      results.map(({ priority }) => priority),
      PRIORITIES,
    ),
    latencyMs: {
      average: averageLatency(latencies),
      p95: percentile(latencies, 95),
      maximum: Math.max(...latencies),
    },
  };
}

async function main() {
  const options = parseArguments(process.argv.slice(2));
  const dataset = generateDataset({ seed: options.seed });
  validateDataset(dataset);
  await writeJsonLines(options.datasetPath, dataset);

  const splitCounts = Object.fromEntries(
    ['train', 'validation', 'test'].map((split) => [split, dataset.filter((row) => row.split === split).length]),
  );
  console.log(`Generated ${dataset.length} synthetic tickets:`, splitCounts);

  if (options.generateOnly) return;

  const trainRows = dataset.filter((row) => row.split === 'train');
  const validationRows = dataset.filter((row) => row.split === 'validation');
  const testRows = dataset.filter((row) => row.split === 'test');

  const vectorizer = new TfidfVectorizer({ maxFeatures: 1800, minDocumentFrequency: 2 });
  vectorizer.fit(trainRows);
  const trainX = vectorizer.transform(trainRows);
  const validationX = vectorizer.transform(validationRows);

  const trainCategoryY = encode(trainRows.map(({ category }) => category), CATEGORIES);
  const validationCategoryY = encode(validationRows.map(({ category }) => category), CATEGORIES);
  const trainPriorityY = encode(trainRows.map(({ priority }) => priority), PRIORITIES);
  const validationPriorityY = encode(validationRows.map(({ priority }) => priority), PRIORITIES);

  const modelVersion = `support-triage-${new Date().toISOString().replace(/[-:.]/g, '').replace('Z', 'Z')}`;
  const trainingStarted = performance.now();

  console.log('Training classical ML category classifier...');
  const logisticCategory = new SoftmaxRegression({
    inputSize: vectorizer.featureNames.length,
    labels: CATEGORIES,
    learningRate: 0.42,
    epochs: 65,
    batchSize: 28,
    l2: 0.0004,
    patience: 10,
    seed: options.seed + 1,
  });
  logisticCategory.fit(trainX, trainCategoryY, { validationX, validationY: validationCategoryY });

  console.log('Training classical ML priority classifier...');
  const logisticPriority = new SoftmaxRegression({
    inputSize: vectorizer.featureNames.length,
    labels: PRIORITIES,
    learningRate: 0.32,
    epochs: 60,
    batchSize: 28,
    l2: 0.0006,
    patience: 10,
    seed: options.seed + 2,
  });
  logisticPriority.fit(trainX, trainPriorityY, { validationX, validationY: validationPriorityY });

  console.log('Training neural category classifier...');
  const neuralCategory = new NeuralNetworkClassifier({
    inputSize: vectorizer.featureNames.length,
    labels: CATEGORIES,
    hiddenSize: 22,
    learningRate: 0.09,
    epochs: 75,
    batchSize: 24,
    l2: 0.0006,
    dropoutRate: 0.12,
    patience: 11,
    seed: options.seed + 3,
  });
  neuralCategory.fit(trainX, trainCategoryY, { validationX, validationY: validationCategoryY });

  console.log('Training neural priority classifier...');
  const neuralPriority = new NeuralNetworkClassifier({
    inputSize: vectorizer.featureNames.length,
    labels: PRIORITIES,
    hiddenSize: 16,
    learningRate: 0.08,
    epochs: 70,
    batchSize: 24,
    l2: 0.0008,
    dropoutRate: 0.1,
    patience: 10,
    seed: options.seed + 4,
  });
  neuralPriority.fit(trainX, trainPriorityY, { validationX, validationY: validationPriorityY });

  console.log('Running the intentional overfitting experiment...');
  const examplesPerClass = 8;
  const seenPerClass = new Map();
  const overfitIndices = [];
  for (let index = 0; index < trainRows.length; index += 1) {
    const label = trainRows[index].category;
    const seen = seenPerClass.get(label) ?? 0;
    if (seen < examplesPerClass) {
      overfitIndices.push(index);
      seenPerClass.set(label, seen + 1);
    }
  }
  const overfitX = overfitIndices.map((index) => trainX[index]);
  const overfitY = overfitIndices.map((index, position) => {
    const original = trainCategoryY[index];
    // Corrupt a controlled fraction of labels so the oversized network can
    // eventually memorize noise while validation performance deteriorates.
    return position % 5 === 0
      ? (original + 1) % CATEGORIES.length
      : original;
  });
  const overfitCategory = new NeuralNetworkClassifier({
    inputSize: vectorizer.featureNames.length,
    labels: CATEGORIES,
    hiddenSize: 96,
    learningRate: 0.16,
    epochs: 220,
    batchSize: 8,
    l2: 0,
    dropoutRate: 0,
    patience: 200,
    seed: options.seed + 13,
  });
  overfitCategory.fit(overfitX, overfitY, {
    validationX,
    validationY: validationCategoryY,
  });

  const trainingMs = performance.now() - trainingStarted;
  const metadata = {
    schemaVersion: 1,
    modelVersion,
    trainedAt: new Date().toISOString(),
    seed: options.seed,
    featureCount: vectorizer.featureNames.length,
    splitCounts,
    labels: { categories: CATEGORIES, priorities: PRIORITIES },
    trainingMs,
    overfitExperimentRows: overfitX.length,
    datasetNotice: 'Synthetic educational data only. Do not use these models for real customer-impacting decisions.',
  };

  const machineLearning = new StatisticalTicketEngine({
    engineName: 'machine_learning',
    vectorizer,
    categoryModel: logisticCategory,
    priorityModel: logisticPriority,
    metadata,
  });
  const neuralNetwork = new StatisticalTicketEngine({
    engineName: 'neural_network',
    vectorizer,
    categoryModel: neuralCategory,
    priorityModel: neuralPriority,
    metadata,
  });
  const rules = new RulesEngine();

  console.log('Evaluating all three engines on unseen test phrasing...');
  const payloads = {
    vectorizer: vectorizer.toJSON(),
    logisticCategory: logisticCategory.toJSON(),
    logisticPriority: logisticPriority.toJSON(),
    neuralCategory: neuralCategory.toJSON(),
    neuralPriority: neuralPriority.toJSON(),
  };

  const metrics = {
    schemaVersion: 1,
    evaluatedAt: new Date().toISOString(),
    testSetDescription: 'Every test category uses phrasings not used by the training templates.',
    rules: {
      ...evaluateEngine(rules, testRows),
      artifactBytes: 0,
      trainingMs: 0,
    },
    machineLearning: {
      ...evaluateEngine(machineLearning, testRows),
      artifactBytes: byteLength(payloads.vectorizer) + byteLength(payloads.logisticCategory) + byteLength(payloads.logisticPriority),
      trainingMs,
    },
    neuralNetwork: {
      ...evaluateEngine(neuralNetwork, testRows),
      artifactBytes: byteLength(payloads.vectorizer) + byteLength(payloads.neuralCategory) + byteLength(payloads.neuralPriority),
      trainingMs,
    },
  };

  const trainingHistory = {
    logisticCategory: logisticCategory.history,
    logisticPriority: logisticPriority.history,
    neuralCategory: neuralCategory.history,
    neuralPriority: neuralPriority.history,
    overfitCategory: overfitCategory.history,
  };

  await ensureDirectory(options.artifactsDirectory);
  await Promise.all([
    writeJson(path.join(options.artifactsDirectory, 'vectorizer.json'), payloads.vectorizer),
    writeJson(path.join(options.artifactsDirectory, 'logistic-category.json'), payloads.logisticCategory),
    writeJson(path.join(options.artifactsDirectory, 'logistic-priority.json'), payloads.logisticPriority),
    writeJson(path.join(options.artifactsDirectory, 'neural-category.json'), payloads.neuralCategory),
    writeJson(path.join(options.artifactsDirectory, 'neural-priority.json'), payloads.neuralPriority),
    writeJson(path.join(options.artifactsDirectory, 'metadata.json'), metadata),
    writeJson(path.join(options.artifactsDirectory, 'metrics.json'), metrics),
    writeJson(path.join(options.artifactsDirectory, 'training-history.json'), trainingHistory),
  ]);

  console.log(`Training completed in ${(trainingMs / 1000).toFixed(2)} seconds.`);
  console.table({
    rules: {
      categoryMacroF1: metrics.rules.category.macroF1.toFixed(3),
      priorityMacroF1: metrics.rules.priority.macroF1.toFixed(3),
    },
    machineLearning: {
      categoryMacroF1: metrics.machineLearning.category.macroF1.toFixed(3),
      priorityMacroF1: metrics.machineLearning.priority.macroF1.toFixed(3),
    },
    neuralNetwork: {
      categoryMacroF1: metrics.neuralNetwork.category.macroF1.toFixed(3),
      priorityMacroF1: metrics.neuralNetwork.priority.macroF1.toFixed(3),
    },
  });
}

await main();
