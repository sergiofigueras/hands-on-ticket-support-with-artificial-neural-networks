import test from 'node:test';
import assert from 'node:assert/strict';
import { TfidfVectorizer } from '../src/preprocessing/tfidf.js';

const tickets = [
  { title: 'Duplicate payment', description: 'Charged twice', customerTier: 'pro', product: 'billing', previousTickets: 1 },
  { title: 'Account hacked', description: 'Unknown login', customerTier: 'business', product: 'security', previousTickets: 0 },
  { title: 'Need dark mode', description: 'Feature request', customerTier: 'free', product: 'dashboard', previousTickets: 0 },
];

test('TF-IDF vectorizer fits, normalizes, and round-trips through JSON', () => {
  const vectorizer = new TfidfVectorizer({ maxFeatures: 100, minDocumentFrequency: 1 });
  vectorizer.fit(tickets);
  const vector = vectorizer.transformOne(tickets[0]);
  assert.equal(vector.length, vectorizer.featureNames.length);
  const norm = Math.sqrt([...vector].reduce((sum, value) => sum + value * value, 0));
  assert(Math.abs(norm - 1) < 1e-9);

  const restored = TfidfVectorizer.fromJSON(vectorizer.toJSON());
  assert.deepEqual([...restored.transformOne(tickets[0])], [...vector]);
});
