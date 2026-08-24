export function classificationMetrics(actual, predicted, labels) {
  if (actual.length !== predicted.length) throw new TypeError('actual and predicted lengths differ.');
  const predictionLabels = [...labels];
  for (const value of predicted) {
    if (!predictionLabels.includes(value)) predictionLabels.push(value);
  }

  const rowIndex = new Map(labels.map((label, index) => [label, index]));
  const columnIndex = new Map(predictionLabels.map((label, index) => [label, index]));
  const confusionMatrix = Array.from({ length: labels.length }, () => new Array(predictionLabels.length).fill(0));

  let correct = 0;
  for (let index = 0; index < actual.length; index += 1) {
    const truth = actual[index];
    const guess = predicted[index];
    const row = rowIndex.get(truth);
    const column = columnIndex.get(guess);
    if (row !== undefined && column !== undefined) confusionMatrix[row][column] += 1;
    if (truth === guess) correct += 1;
  }

  const perClass = {};
  let precisionSum = 0;
  let recallSum = 0;
  let f1Sum = 0;

  for (const label of labels) {
    const row = rowIndex.get(label);
    const column = columnIndex.get(label);
    const truePositive = column === undefined ? 0 : confusionMatrix[row][column];
    const falseNegative = confusionMatrix[row].reduce((sum, value) => sum + value, 0) - truePositive;
    let falsePositive = 0;
    if (column !== undefined) {
      for (let otherRow = 0; otherRow < confusionMatrix.length; otherRow += 1) {
        if (otherRow !== row) falsePositive += confusionMatrix[otherRow][column];
      }
    }

    const precision = truePositive + falsePositive === 0 ? 0 : truePositive / (truePositive + falsePositive);
    const recall = truePositive + falseNegative === 0 ? 0 : truePositive / (truePositive + falseNegative);
    const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);

    perClass[label] = {
      support: confusionMatrix[row].reduce((sum, value) => sum + value, 0),
      truePositive,
      falsePositive,
      falseNegative,
      precision,
      recall,
      f1,
    };

    precisionSum += precision;
    recallSum += recall;
    f1Sum += f1;
  }

  return {
    sampleCount: actual.length,
    labels,
    predictionLabels,
    accuracy: actual.length === 0 ? 0 : correct / actual.length,
    macroPrecision: precisionSum / labels.length,
    macroRecall: recallSum / labels.length,
    macroF1: f1Sum / labels.length,
    unclassifiedRate: actual.length === 0 ? 0 : predicted.filter((value) => value === 'unknown').length / actual.length,
    perClass,
    confusionMatrix,
  };
}

export function averageLatency(values) {
  if (values.length === 0) return 0;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

export function percentile(values, percentileValue) {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((left, right) => left - right);
  const index = Math.min(sorted.length - 1, Math.max(0, Math.ceil((percentileValue / 100) * sorted.length) - 1));
  return sorted[index];
}
