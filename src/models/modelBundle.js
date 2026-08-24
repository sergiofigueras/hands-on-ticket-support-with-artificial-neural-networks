import path from 'node:path';
import { readJson } from '../utils/files.js';
import { validateTicketInput } from '../preprocessing/text.js';
import { TfidfVectorizer } from '../preprocessing/tfidf.js';
import { SoftmaxRegression } from './softmaxRegression.js';
import { NeuralNetworkClassifier } from './neuralNetwork.js';

export class StatisticalTicketEngine {
  constructor({ engineName, vectorizer, categoryModel, priorityModel, metadata }) {
    this.engineName = engineName;
    this.vectorizer = vectorizer;
    this.categoryModel = categoryModel;
    this.priorityModel = priorityModel;
    this.metadata = metadata;
  }

  classify(rawTicket) {
    const start = process.hrtime.bigint();
    const ticket = validateTicketInput(rawTicket);
    const vector = this.vectorizer.transformOne(ticket);
    const category = this.categoryModel.predict(vector);
    const priority = this.priorityModel.predict(vector);
    const elapsed = Number(process.hrtime.bigint() - start) / 1e6;

    const explanation = this.engineName === 'machine_learning'
      ? {
          deterministic: false,
          method: 'TF-IDF + multiclass softmax regression',
          topCategoryContributions: this.categoryModel.explain(
            vector,
            category.label,
            this.vectorizer.featureNames,
            10,
          ),
          topInputTerms: this.vectorizer.topTerms(vector, 10),
        }
      : {
          deterministic: false,
          method: 'TF-IDF + one-hidden-layer neural network',
          topHiddenActivations: category.hiddenActivations,
          topInputTerms: this.vectorizer.topTerms(vector, 10),
          note: 'Hidden-unit activations describe internal response strength; they are not causal explanations.',
        };

    return {
      engine: this.engineName,
      category: category.label,
      priority: priority.label,
      confidence: category.confidence,
      categoryProbabilities: category.probabilities,
      priorityProbabilities: priority.probabilities,
      latencyMs: elapsed,
      lowConfidence: category.confidence < 0.4,
      explanation,
      modelVersion: this.metadata.modelVersion,
    };
  }
}

export async function loadModelBundle(artifactsDirectory) {
  const [
    vectorizerPayload,
    logisticCategoryPayload,
    logisticPriorityPayload,
    neuralCategoryPayload,
    neuralPriorityPayload,
    metadata,
    metrics,
    trainingHistory,
  ] = await Promise.all([
    readJson(path.join(artifactsDirectory, 'vectorizer.json')),
    readJson(path.join(artifactsDirectory, 'logistic-category.json')),
    readJson(path.join(artifactsDirectory, 'logistic-priority.json')),
    readJson(path.join(artifactsDirectory, 'neural-category.json')),
    readJson(path.join(artifactsDirectory, 'neural-priority.json')),
    readJson(path.join(artifactsDirectory, 'metadata.json')),
    readJson(path.join(artifactsDirectory, 'metrics.json')),
    readJson(path.join(artifactsDirectory, 'training-history.json')),
  ]);

  const vectorizer = TfidfVectorizer.fromJSON(vectorizerPayload);
  return {
    metadata,
    metrics,
    trainingHistory,
    vectorizer,
    machineLearning: new StatisticalTicketEngine({
      engineName: 'machine_learning',
      vectorizer,
      categoryModel: SoftmaxRegression.fromJSON(logisticCategoryPayload),
      priorityModel: SoftmaxRegression.fromJSON(logisticPriorityPayload),
      metadata,
    }),
    neuralNetwork: new StatisticalTicketEngine({
      engineName: 'neural_network',
      vectorizer,
      categoryModel: NeuralNetworkClassifier.fromJSON(neuralCategoryPayload),
      priorityModel: NeuralNetworkClassifier.fromJSON(neuralPriorityPayload),
      metadata,
    }),
  };
}
