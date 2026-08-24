import test from 'node:test';
import assert from 'node:assert/strict';
import { normalizeText, ticketTokens, validateTicketInput } from '../src/preprocessing/text.js';

test('normalizeText removes accents, punctuation, and normalizes case', () => {
  assert.equal(normalizeText('  PÁYMENT—Failed!!!  '), 'payment failed');
});

test('ticketTokens includes word, bigram, character, and metadata features', () => {
  const tokens = ticketTokens({
    title: 'Payment failed',
    description: 'Duplicate charge',
    customerTier: 'business',
    product: 'billing',
    previousTickets: 3,
  });
  assert(tokens.includes('payment'));
  assert(tokens.includes('bigram:payment_failed'));
  assert(tokens.some((token) => token.startsWith('char:')));
  assert(tokens.includes('meta:tier=business'));
  assert(tokens.includes('meta:previous=2to4'));
});

test('validateTicketInput applies defaults and rejects invalid input', () => {
  const validated = validateTicketInput({ title: 'Question', description: '' });
  assert.equal(validated.customerTier, 'free');
  assert.equal(validated.previousTickets, 0);
  assert.throws(() => validateTicketInput({ title: '', description: '' }), /At least one/);
  assert.throws(() => validateTicketInput({ title: 'x', description: '', customerTier: 'vip' }), /customerTier/);
});
