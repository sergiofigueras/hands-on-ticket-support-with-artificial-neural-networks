import { argmax, crossEntropy, softmax } from '../utils/math.js';
import { createRandom } from '../utils/random.js';

function cloneTyped(values) {
  return new Float64Array(values);
}

function classWeights(labels, classCount) {
  const counts = new Array(classCount).fill(0);
  for (const label of labels) counts[label] += 1;
  return counts.map((count) => (count > 0 ? labels.length / (classCount * count) : 1));
}

export class SoftmaxRegression {
  constructor({
    inputSize,
    labels,
    learningRate = 0.35,
    epochs = 55,
    batchSize = 32,
    l2 = 0.0005,
    patience = 8,
    seed = 42,
  }) {
    if (!Number.isInteger(inputSize) || inputSize <= 0) throw new TypeError('inputSize must be positive.');
    if (!Array.isArray(labels) || labels.length < 2) throw new TypeError('labels must contain at least two classes.');

    this.inputSize = inputSize;
    this.labels = [...labels];
    this.classCount = labels.length;
    this.learningRate = learningRate;
    this.epochs = epochs;
    this.batchSize = batchSize;
    this.l2 = l2;
    this.patience = patience;
    this.seed = seed;

    const random = createRandom(seed);
    const scale = Math.sqrt(2 / inputSize);
    this.weights = new Float64Array(this.classCount * inputSize);
    for (let index = 0; index < this.weights.length; index += 1) {
      this.weights[index] = random.normal(0, scale * 0.08);
    }
    this.biases = new Float64Array(this.classCount);
    this.fitted = false;
    this.history = [];
  }

  logits(vector) {
    const output = new Array(this.classCount).fill(0);
    for (let classIndex = 0; classIndex < this.classCount; classIndex += 1) {
      let value = this.biases[classIndex];
      const offset = classIndex * this.inputSize;
      for (let featureIndex = 0; featureIndex < this.inputSize; featureIndex += 1) {
        value += this.weights[offset + featureIndex] * vector[featureIndex];
      }
      output[classIndex] = value;
    }
    return output;
  }

  predictProba(vector) {
    return softmax(this.logits(vector));
  }

  predictIndex(vector) {
    return argmax(this.predictProba(vector));
  }

  predict(vector) {
    const probabilities = this.predictProba(vector);
    const index = argmax(probabilities);
    return {
      label: this.labels[index],
      confidence: probabilities[index],
      probabilities: Object.fromEntries(this.labels.map((label, labelIndex) => [label, probabilities[labelIndex]])),
    };
  }

  evaluate(X, y) {
    let loss = 0;
    let correct = 0;
    for (let index = 0; index < X.length; index += 1) {
      const probabilities = this.predictProba(X[index]);
      loss += crossEntropy(probabilities, y[index]);
      if (argmax(probabilities) === y[index]) correct += 1;
    }
    return {
      loss: loss / Math.max(1, X.length),
      accuracy: correct / Math.max(1, X.length),
    };
  }

  fit(X, y, { validationX = [], validationY = [] } = {}) {
    if (!Array.isArray(X) || X.length === 0 || X.length !== y.length) {
      throw new TypeError('Training arrays must be non-empty and have equal lengths.');
    }

    const random = createRandom(this.seed + 11);
    const indices = Array.from({ length: X.length }, (_, index) => index);
    const weightsByClass = classWeights(y, this.classCount);
    let bestValidationLoss = Number.POSITIVE_INFINITY;
    let bestWeights = cloneTyped(this.weights);
    let bestBiases = cloneTyped(this.biases);
    let staleEpochs = 0;
    this.history = [];

    for (let epoch = 0; epoch < this.epochs; epoch += 1) {
      const shuffled = random.shuffle(indices);
      const epochLearningRate = this.learningRate / (1 + epoch * 0.025);

      for (let start = 0; start < shuffled.length; start += this.batchSize) {
        const batch = shuffled.slice(start, start + this.batchSize);
        const gradWeights = new Float64Array(this.weights.length);
        const gradBiases = new Float64Array(this.biases.length);

        for (const sampleIndex of batch) {
          const vector = X[sampleIndex];
          const target = y[sampleIndex];
          const probabilities = this.predictProba(vector);
          const sampleWeight = weightsByClass[target];

          for (let classIndex = 0; classIndex < this.classCount; classIndex += 1) {
            const error = (probabilities[classIndex] - (classIndex === target ? 1 : 0)) * sampleWeight;
            gradBiases[classIndex] += error;
            const offset = classIndex * this.inputSize;
            for (let featureIndex = 0; featureIndex < this.inputSize; featureIndex += 1) {
              const value = vector[featureIndex];
              if (value !== 0) gradWeights[offset + featureIndex] += error * value;
            }
          }
        }

        const inverseBatch = 1 / batch.length;
        for (let index = 0; index < this.weights.length; index += 1) {
          const gradient = gradWeights[index] * inverseBatch + this.l2 * this.weights[index];
          this.weights[index] -= epochLearningRate * gradient;
        }
        for (let index = 0; index < this.biases.length; index += 1) {
          this.biases[index] -= epochLearningRate * gradBiases[index] * inverseBatch;
        }
      }

      const training = this.evaluate(X, y);
      const validation = validationX.length > 0
        ? this.evaluate(validationX, validationY)
        : training;

      this.history.push({
        epoch: epoch + 1,
        trainingLoss: training.loss,
        trainingAccuracy: training.accuracy,
        validationLoss: validation.loss,
        validationAccuracy: validation.accuracy,
      });

      if (validation.loss < bestValidationLoss - 1e-5) {
        bestValidationLoss = validation.loss;
        bestWeights = cloneTyped(this.weights);
        bestBiases = cloneTyped(this.biases);
        staleEpochs = 0;
      } else {
        staleEpochs += 1;
        if (staleEpochs >= this.patience) break;
      }
    }

    this.weights = bestWeights;
    this.biases = bestBiases;
    this.fitted = true;
    return this.history;
  }

  explain(vector, predictedLabel, featureNames, topN = 8) {
    const classIndex = this.labels.indexOf(predictedLabel);
    if (classIndex < 0) return [];
    const offset = classIndex * this.inputSize;
    return [...vector]
      .map((value, featureIndex) => ({
        feature: featureNames[featureIndex],
        value,
        weight: this.weights[offset + featureIndex],
        contribution: value * this.weights[offset + featureIndex],
      }))
      .filter(({ value }) => value !== 0)
      .sort((left, right) => Math.abs(right.contribution) - Math.abs(left.contribution))
      .slice(0, topN);
  }

  toJSON() {
    return {
      schemaVersion: 1,
      type: 'softmax-regression',
      inputSize: this.inputSize,
      labels: this.labels,
      learningRate: this.learningRate,
      epochs: this.epochs,
      batchSize: this.batchSize,
      l2: this.l2,
      patience: this.patience,
      seed: this.seed,
      weights: [...this.weights],
      biases: [...this.biases],
      history: this.history,
    };
  }

  static fromJSON(payload) {
    if (!payload || payload.schemaVersion !== 1 || payload.type !== 'softmax-regression') {
      throw new Error('Unsupported softmax-regression artifact.');
    }
    const model = new SoftmaxRegression(payload);
    model.weights = new Float64Array(payload.weights);
    model.biases = new Float64Array(payload.biases);
    model.history = payload.history ?? [];
    model.fitted = true;
    return model;
  }
}
