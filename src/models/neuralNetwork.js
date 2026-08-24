import { argmax, clamp, crossEntropy, softmax } from '../utils/math.js';
import { createRandom } from '../utils/random.js';

function cloneTyped(values) {
  return new Float64Array(values);
}

function balancedClassWeights(labels, classCount) {
  const counts = new Array(classCount).fill(0);
  for (const label of labels) counts[label] += 1;
  return counts.map((count) => (count > 0 ? labels.length / (classCount * count) : 1));
}

export class NeuralNetworkClassifier {
  constructor({
    inputSize,
    labels,
    hiddenSize = 20,
    learningRate = 0.08,
    epochs = 65,
    batchSize = 24,
    l2 = 0.0007,
    dropoutRate = 0.12,
    patience = 9,
    seed = 73,
  }) {
    if (!Number.isInteger(inputSize) || inputSize <= 0) throw new TypeError('inputSize must be positive.');
    if (!Array.isArray(labels) || labels.length < 2) throw new TypeError('labels must contain at least two classes.');

    this.inputSize = inputSize;
    this.labels = [...labels];
    this.classCount = labels.length;
    this.hiddenSize = hiddenSize;
    this.learningRate = learningRate;
    this.epochs = epochs;
    this.batchSize = batchSize;
    this.l2 = l2;
    this.dropoutRate = dropoutRate;
    this.patience = patience;
    this.seed = seed;

    const random = createRandom(seed);
    const scale1 = Math.sqrt(2 / inputSize);
    const scale2 = Math.sqrt(2 / hiddenSize);

    this.inputWeights = new Float64Array(hiddenSize * inputSize);
    this.hiddenBiases = new Float64Array(hiddenSize);
    this.outputWeights = new Float64Array(this.classCount * hiddenSize);
    this.outputBiases = new Float64Array(this.classCount);

    for (let index = 0; index < this.inputWeights.length; index += 1) {
      this.inputWeights[index] = random.normal(0, scale1);
    }
    for (let index = 0; index < this.outputWeights.length; index += 1) {
      this.outputWeights[index] = random.normal(0, scale2);
    }

    this.history = [];
    this.fitted = false;
  }

  forward(vector, { training = false, random = null } = {}) {
    const hiddenPre = new Float64Array(this.hiddenSize);
    const hidden = new Float64Array(this.hiddenSize);
    const dropoutMask = new Float64Array(this.hiddenSize);
    const keepProbability = 1 - this.dropoutRate;

    for (let hiddenIndex = 0; hiddenIndex < this.hiddenSize; hiddenIndex += 1) {
      let value = this.hiddenBiases[hiddenIndex];
      const offset = hiddenIndex * this.inputSize;
      for (let featureIndex = 0; featureIndex < this.inputSize; featureIndex += 1) {
        const input = vector[featureIndex];
        if (input !== 0) value += this.inputWeights[offset + featureIndex] * input;
      }
      hiddenPre[hiddenIndex] = value;
      let activation = value > 0 ? value : 0;

      if (training && this.dropoutRate > 0) {
        const keep = random() >= this.dropoutRate;
        dropoutMask[hiddenIndex] = keep ? 1 / keepProbability : 0;
        activation *= dropoutMask[hiddenIndex];
      } else {
        dropoutMask[hiddenIndex] = 1;
      }
      hidden[hiddenIndex] = activation;
    }

    const logits = new Array(this.classCount).fill(0);
    for (let classIndex = 0; classIndex < this.classCount; classIndex += 1) {
      let value = this.outputBiases[classIndex];
      const offset = classIndex * this.hiddenSize;
      for (let hiddenIndex = 0; hiddenIndex < this.hiddenSize; hiddenIndex += 1) {
        value += this.outputWeights[offset + hiddenIndex] * hidden[hiddenIndex];
      }
      logits[classIndex] = value;
    }

    return {
      hiddenPre,
      hidden,
      dropoutMask,
      probabilities: softmax(logits),
    };
  }

  predictProba(vector) {
    return this.forward(vector).probabilities;
  }

  predict(vector) {
    const { hidden, probabilities } = this.forward(vector);
    const index = argmax(probabilities);
    const hiddenActivations = [...hidden]
      .map((value, hiddenIndex) => ({ hiddenUnit: hiddenIndex, activation: value }))
      .sort((left, right) => right.activation - left.activation)
      .slice(0, 5);

    return {
      label: this.labels[index],
      confidence: probabilities[index],
      probabilities: Object.fromEntries(this.labels.map((label, labelIndex) => [label, probabilities[labelIndex]])),
      hiddenActivations,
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

    const random = createRandom(this.seed + 19);
    const indices = Array.from({ length: X.length }, (_, index) => index);
    const classWeights = balancedClassWeights(y, this.classCount);
    let bestLoss = Number.POSITIVE_INFINITY;
    let staleEpochs = 0;
    let best = this.snapshot();
    this.history = [];

    for (let epoch = 0; epoch < this.epochs; epoch += 1) {
      const shuffled = random.shuffle(indices);
      const epochLearningRate = this.learningRate / (1 + epoch * 0.03);

      for (let start = 0; start < shuffled.length; start += this.batchSize) {
        const batch = shuffled.slice(start, start + this.batchSize);
        const gradInputWeights = new Float64Array(this.inputWeights.length);
        const gradHiddenBiases = new Float64Array(this.hiddenBiases.length);
        const gradOutputWeights = new Float64Array(this.outputWeights.length);
        const gradOutputBiases = new Float64Array(this.outputBiases.length);

        for (const sampleIndex of batch) {
          const vector = X[sampleIndex];
          const target = y[sampleIndex];
          const sampleWeight = classWeights[target];
          const state = this.forward(vector, { training: true, random });
          const outputDelta = new Float64Array(this.classCount);

          for (let classIndex = 0; classIndex < this.classCount; classIndex += 1) {
            const delta = (state.probabilities[classIndex] - (classIndex === target ? 1 : 0)) * sampleWeight;
            outputDelta[classIndex] = delta;
            gradOutputBiases[classIndex] += delta;
            const offset = classIndex * this.hiddenSize;
            for (let hiddenIndex = 0; hiddenIndex < this.hiddenSize; hiddenIndex += 1) {
              gradOutputWeights[offset + hiddenIndex] += delta * state.hidden[hiddenIndex];
            }
          }

          for (let hiddenIndex = 0; hiddenIndex < this.hiddenSize; hiddenIndex += 1) {
            let delta = 0;
            for (let classIndex = 0; classIndex < this.classCount; classIndex += 1) {
              delta += this.outputWeights[classIndex * this.hiddenSize + hiddenIndex] * outputDelta[classIndex];
            }
            if (state.hiddenPre[hiddenIndex] <= 0) delta = 0;
            delta *= state.dropoutMask[hiddenIndex];
            gradHiddenBiases[hiddenIndex] += delta;
            const offset = hiddenIndex * this.inputSize;
            for (let featureIndex = 0; featureIndex < this.inputSize; featureIndex += 1) {
              const input = vector[featureIndex];
              if (input !== 0) gradInputWeights[offset + featureIndex] += delta * input;
            }
          }
        }

        const inverseBatch = 1 / batch.length;
        for (let index = 0; index < this.inputWeights.length; index += 1) {
          const gradient = clamp(gradInputWeights[index] * inverseBatch + this.l2 * this.inputWeights[index], -5, 5);
          this.inputWeights[index] -= epochLearningRate * gradient;
        }
        for (let index = 0; index < this.outputWeights.length; index += 1) {
          const gradient = clamp(gradOutputWeights[index] * inverseBatch + this.l2 * this.outputWeights[index], -5, 5);
          this.outputWeights[index] -= epochLearningRate * gradient;
        }
        for (let index = 0; index < this.hiddenBiases.length; index += 1) {
          this.hiddenBiases[index] -= epochLearningRate * clamp(gradHiddenBiases[index] * inverseBatch, -5, 5);
        }
        for (let index = 0; index < this.outputBiases.length; index += 1) {
          this.outputBiases[index] -= epochLearningRate * clamp(gradOutputBiases[index] * inverseBatch, -5, 5);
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

      if (validation.loss < bestLoss - 1e-5) {
        bestLoss = validation.loss;
        best = this.snapshot();
        staleEpochs = 0;
      } else {
        staleEpochs += 1;
        if (staleEpochs >= this.patience) break;
      }
    }

    this.restore(best);
    this.fitted = true;
    return this.history;
  }

  snapshot() {
    return {
      inputWeights: cloneTyped(this.inputWeights),
      hiddenBiases: cloneTyped(this.hiddenBiases),
      outputWeights: cloneTyped(this.outputWeights),
      outputBiases: cloneTyped(this.outputBiases),
    };
  }

  restore(snapshot) {
    this.inputWeights = cloneTyped(snapshot.inputWeights);
    this.hiddenBiases = cloneTyped(snapshot.hiddenBiases);
    this.outputWeights = cloneTyped(snapshot.outputWeights);
    this.outputBiases = cloneTyped(snapshot.outputBiases);
  }

  toJSON() {
    return {
      schemaVersion: 1,
      type: 'dense-neural-network',
      inputSize: this.inputSize,
      labels: this.labels,
      hiddenSize: this.hiddenSize,
      learningRate: this.learningRate,
      epochs: this.epochs,
      batchSize: this.batchSize,
      l2: this.l2,
      dropoutRate: this.dropoutRate,
      patience: this.patience,
      seed: this.seed,
      inputWeights: [...this.inputWeights],
      hiddenBiases: [...this.hiddenBiases],
      outputWeights: [...this.outputWeights],
      outputBiases: [...this.outputBiases],
      history: this.history,
    };
  }

  static fromJSON(payload) {
    if (!payload || payload.schemaVersion !== 1 || payload.type !== 'dense-neural-network') {
      throw new Error('Unsupported neural-network artifact.');
    }
    const model = new NeuralNetworkClassifier(payload);
    model.inputWeights = new Float64Array(payload.inputWeights);
    model.hiddenBiases = new Float64Array(payload.hiddenBiases);
    model.outputWeights = new Float64Array(payload.outputWeights);
    model.outputBiases = new Float64Array(payload.outputBiases);
    model.history = payload.history ?? [];
    model.fitted = true;
    return model;
  }
}
