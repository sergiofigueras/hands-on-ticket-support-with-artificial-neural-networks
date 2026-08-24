export function softmax(logits) {
  const maxValue = Math.max(...logits);
  const exponents = logits.map((value) => Math.exp(value - maxValue));
  const denominator = exponents.reduce((sum, value) => sum + value, 0) || 1;
  return exponents.map((value) => value / denominator);
}

export function argmax(values) {
  if (!Array.isArray(values) && !ArrayBuffer.isView(values)) {
    throw new TypeError('argmax expects an array-like value.');
  }
  if (values.length === 0) return -1;

  let bestIndex = 0;
  let bestValue = values[0];
  for (let index = 1; index < values.length; index += 1) {
    if (values[index] > bestValue) {
      bestValue = values[index];
      bestIndex = index;
    }
  }
  return bestIndex;
}

export function crossEntropy(probabilities, targetIndex) {
  const probability = Math.max(probabilities[targetIndex] ?? 0, 1e-12);
  return -Math.log(probability);
}

export function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

export function mean(values) {
  if (values.length === 0) return 0;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

export function standardDeviation(values) {
  if (values.length === 0) return 0;
  const average = mean(values);
  return Math.sqrt(mean(values.map((value) => (value - average) ** 2)));
}
