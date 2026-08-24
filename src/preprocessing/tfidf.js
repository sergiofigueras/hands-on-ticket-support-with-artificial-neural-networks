import { ticketTokens } from './text.js';

export class TfidfVectorizer {
  constructor({ maxFeatures = 220, minDocumentFrequency = 2, maxDocumentRatio = 0.92 } = {}) {
    this.maxFeatures = maxFeatures;
    this.minDocumentFrequency = minDocumentFrequency;
    this.maxDocumentRatio = maxDocumentRatio;
    this.featureNames = [];
    this.indexByFeature = new Map();
    this.idf = [];
    this.fitted = false;
  }

  fit(tickets) {
    if (!Array.isArray(tickets) || tickets.length === 0) {
      throw new TypeError('TfidfVectorizer.fit requires a non-empty ticket array.');
    }

    const documentFrequency = new Map();
    for (const ticket of tickets) {
      const unique = new Set(ticketTokens(ticket));
      for (const token of unique) {
        documentFrequency.set(token, (documentFrequency.get(token) ?? 0) + 1);
      }
    }

    const documentCount = tickets.length;
    const candidates = [...documentFrequency.entries()]
      .filter(([, frequency]) => (
        frequency >= this.minDocumentFrequency
        && frequency / documentCount <= this.maxDocumentRatio
      ))
      .map(([feature, frequency]) => ({
        feature,
        frequency,
        score: Math.log1p(frequency) * Math.log((1 + documentCount) / (1 + frequency)),
      }))
      .sort((left, right) => right.score - left.score || left.feature.localeCompare(right.feature))
      .slice(0, this.maxFeatures);

    this.featureNames = candidates.map(({ feature }) => feature);
    this.indexByFeature = new Map(this.featureNames.map((feature, index) => [feature, index]));
    this.idf = candidates.map(({ frequency }) => Math.log((1 + documentCount) / (1 + frequency)) + 1);
    this.fitted = true;
    return this;
  }

  transformOne(ticket) {
    if (!this.fitted) throw new Error('TfidfVectorizer must be fitted before transform.');

    const counts = new Map();
    const tokens = ticketTokens(ticket);
    for (const token of tokens) {
      const index = this.indexByFeature.get(token);
      if (index !== undefined) counts.set(index, (counts.get(index) ?? 0) + 1);
    }

    const vector = new Float64Array(this.featureNames.length);
    const denominator = tokens.length || 1;
    for (const [index, count] of counts.entries()) {
      vector[index] = (count / denominator) * this.idf[index];
    }

    let norm = 0;
    for (const value of vector) norm += value * value;
    norm = Math.sqrt(norm) || 1;
    for (let index = 0; index < vector.length; index += 1) {
      vector[index] /= norm;
    }

    return vector;
  }

  transform(tickets) {
    return tickets.map((ticket) => this.transformOne(ticket));
  }

  topTerms(vector, count = 8) {
    return [...vector]
      .map((value, index) => ({ feature: this.featureNames[index], value }))
      .filter(({ value }) => value > 0)
      .sort((left, right) => right.value - left.value)
      .slice(0, count);
  }

  toJSON() {
    if (!this.fitted) throw new Error('Cannot serialize an unfitted vectorizer.');
    return {
      schemaVersion: 1,
      maxFeatures: this.maxFeatures,
      minDocumentFrequency: this.minDocumentFrequency,
      maxDocumentRatio: this.maxDocumentRatio,
      featureNames: this.featureNames,
      idf: this.idf,
    };
  }

  static fromJSON(payload) {
    if (!payload || payload.schemaVersion !== 1) {
      throw new Error('Unsupported TF-IDF artifact schema.');
    }
    const instance = new TfidfVectorizer({
      maxFeatures: payload.maxFeatures,
      minDocumentFrequency: payload.minDocumentFrequency,
      maxDocumentRatio: payload.maxDocumentRatio,
    });
    instance.featureNames = [...payload.featureNames];
    instance.indexByFeature = new Map(instance.featureNames.map((feature, index) => [feature, index]));
    instance.idf = [...payload.idf];
    instance.fitted = true;
    return instance;
  }
}
