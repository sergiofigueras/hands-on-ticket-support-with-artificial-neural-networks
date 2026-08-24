import test from 'node:test';
import assert from 'node:assert/strict';
import { SoftmaxRegression } from '../src/models/softmaxRegression.js';
import { NeuralNetworkClassifier } from '../src/models/neuralNetwork.js';

const X = [
  Float64Array.from([1, 0, 0]),
  Float64Array.from([0.9, 0.1, 0]),
  Float64Array.from([0, 1, 0]),
  Float64Array.from([0.1, 0.9, 0]),
  Float64Array.from([0, 0, 1]),
  Float64Array.from([0, 0.1, 0.9]),
];
const y = [0, 0, 1, 1, 2, 2];
const labels = ['a', 'b', 'c'];

test('softmax regression learns a separable dataset and serializes', () => {
  const model = new SoftmaxRegression({ inputSize: 3, labels, learningRate: 0.5, epochs: 100, batchSize: 3, patience: 20, seed: 4 });
  model.fit(X, y, { validationX: X, validationY: y });
  assert(model.evaluate(X, y).accuracy >= 0.99);
  const restored = SoftmaxRegression.fromJSON(model.toJSON());
  assert.equal(restored.predict(X[0]).label, 'a');
});

test('neural network learns a separable dataset and serializes', () => {
  const model = new NeuralNetworkClassifier({
    inputSize: 3,
    labels,
    hiddenSize: 8,
    learningRate: 0.15,
    epochs: 160,
    batchSize: 3,
    l2: 0,
    dropoutRate: 0,
    patience: 30,
    seed: 8,
  });
  model.fit(X, y, { validationX: X, validationY: y });
  assert(model.evaluate(X, y).accuracy >= 0.99);
  const restored = NeuralNetworkClassifier.fromJSON(model.toJSON());
  assert.equal(restored.predict(X[4]).label, 'c');
});
