import test from 'node:test';
import assert from 'node:assert/strict';
import { RulesEngine } from '../src/models/rulesEngine.js';

const engine = new RulesEngine();

test('rules engine classifies an explicit duplicate-payment phrase', () => {
  const result = engine.classify({
    title: 'The same payment appears two times',
    description: 'I see a pair of matching debits.',
    customerTier: 'pro',
    product: 'billing',
    previousTickets: 1,
  });
  assert.equal(result.category, 'billing');
  assert(result.explanation.triggeredRules.some((rule) => rule.id === 'BILLING_DUPLICATE_CHARGE'));
});

test('security rule and business tier produce high-impact routing', () => {
  const result = engine.classify({
    title: 'Someone else is using my profile',
    description: 'My account settings changed without me.',
    customerTier: 'business',
    product: 'security',
    previousTickets: 0,
  });
  assert.equal(result.category, 'security');
  assert.equal(result.priority, 'high');
});

test('rules engine can abstain when no explicit rule matches', () => {
  const result = engine.classify({
    title: 'A curious observation',
    description: 'Something unusual happened but there are no domain clues.',
    customerTier: 'free',
    product: 'dashboard',
    previousTickets: 0,
  });
  assert.equal(result.category, 'unknown');
  assert.equal(result.confidence, 0);
});
