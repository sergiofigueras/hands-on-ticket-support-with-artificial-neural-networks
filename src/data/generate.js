import {
  CATEGORIES,
  CUSTOMER_TIERS,
  DEVICES,
  ERRORS,
  FEATURES,
  PRIORITIES,
  PRODUCTS,
  TEMPLATE_LIBRARY,
  TIMES,
} from './templates.js';
import { createRandom } from '../utils/random.js';

const GREETINGS = ['Hello', 'Hi support', 'Good morning', 'Hello team', ''];
const CLOSINGS = ['Thanks.', 'Please help.', 'Thank you.', 'This is urgent.', ''];
const FILLER = [
  'I already restarted the application.',
  'This started recently.',
  'I can provide screenshots if needed.',
  'Another colleague sees the same behavior.',
  'The browser is fully updated.',
  '',
];

function replacePlaceholders(text, random) {
  const amount = random.choice(['$19', '$49', '$120', '$650', '$2,400', '€89']);
  const replacements = {
    '{amount}': amount,
    '{product}': random.choice(PRODUCTS),
    '{feature}': random.choice(FEATURES),
    '{device}': random.choice(DEVICES),
    '{error}': random.choice(ERRORS),
    '{time}': random.choice(TIMES),
  };

  let result = text;
  for (const [placeholder, value] of Object.entries(replacements)) {
    result = result.replaceAll(placeholder, value);
  }
  return result;
}

function introduceTypo(text, random) {
  if (text.length < 8 || random() > 0.18) return text;
  const characters = [...text];
  const candidates = characters
    .map((character, index) => ({ character, index }))
    .filter(({ character, index }) => /[a-z]/i.test(character) && index > 2 && index < characters.length - 2);
  if (candidates.length === 0) return text;

  const { index } = random.choice(candidates);
  if (random() < 0.5 && index + 1 < characters.length) {
    [characters[index], characters[index + 1]] = [characters[index + 1], characters[index]];
  } else {
    characters.splice(index, 1);
  }
  return characters.join('');
}

function inferPriority({ category, title, description, customerTier, previousTickets }) {
  const text = `${title} ${description}`.toLowerCase();

  if (category === 'security') {
    if (/unauthorized|hacked|stolen|publicly visible|exposed|money moved|takeover/.test(text)) return 'critical';
    return 'high';
  }

  if (category === 'technical_issue') {
    if (/production|all users|service is down|outage|cannot use the service/.test(text)) return 'critical';
    if (customerTier === 'business' || /timeout|failing|blocked|stopped/.test(text)) return 'high';
    return 'medium';
  }

  if (category === 'account_access') {
    if (/locked|no longer have|rejecting|cannot access/.test(text) || customerTier === 'business') return 'high';
    return 'medium';
  }

  if (category === 'billing') {
    if (/twice|duplicate|two times|unauthorized|2,400|650/.test(text) || previousTickets >= 3) return 'high';
    return 'medium';
  }

  if (category === 'cancellation') {
    return customerTier === 'business' || /immediately|erase|delete/.test(text) ? 'high' : 'medium';
  }

  if (category === 'feature_request') {
    return customerTier === 'business' && previousTickets >= 4 ? 'medium' : 'low';
  }

  if (category === 'general_question') {
    return previousTickets >= 5 ? 'medium' : 'low';
  }

  return 'medium';
}

function createTicket({ category, split, index, random }) {
  const pool = TEMPLATE_LIBRARY[category][split];
  const [rawTitle, rawDescription] = random.choice(pool);
  const customerTier = random.choice(CUSTOMER_TIERS);
  const product = random.choice(PRODUCTS);
  const previousTickets = random.int(0, 7);

  let title = replacePlaceholders(rawTitle, random);
  let description = replacePlaceholders(rawDescription, random);

  const greeting = random.choice(GREETINGS);
  const closing = random.choice(CLOSINGS);
  const filler = random() < 0.45 ? random.choice(FILLER) : '';

  description = [greeting, description, filler, closing].filter(Boolean).join(' ');

  if (split === 'test' || random() < 0.12) {
    title = introduceTypo(title, random);
    description = introduceTypo(description, random);
  }

  const priority = inferPriority({ category, title, description, customerTier, previousTickets });

  return {
    id: `${split}-${category}-${String(index + 1).padStart(4, '0')}`,
    split,
    title,
    description,
    customerTier,
    product,
    previousTickets,
    category,
    priority,
  };
}

/**
 * Generates an intentionally synthetic and reproducible course dataset.
 * Test templates use unseen phrasings to make generalization measurable.
 */
export function generateDataset({
  seed = 42,
  trainPerCategory = 90,
  validationPerCategory = 24,
  testPerCategory = 36,
} = {}) {
  const random = createRandom(seed);
  const configuration = {
    train: trainPerCategory,
    validation: validationPerCategory,
    test: testPerCategory,
  };

  const rows = [];
  for (const split of Object.keys(configuration)) {
    for (const category of CATEGORIES) {
      for (let index = 0; index < configuration[split]; index += 1) {
        rows.push(createTicket({ category, split, index, random }));
      }
    }
  }

  return random.shuffle(rows);
}

export function validateDataset(rows) {
  const ids = new Set();
  for (const row of rows) {
    if (ids.has(row.id)) throw new Error(`Duplicate ticket ID: ${row.id}`);
    ids.add(row.id);
    if (!CATEGORIES.includes(row.category)) throw new Error(`Unknown category: ${row.category}`);
    if (!PRIORITIES.includes(row.priority)) throw new Error(`Unknown priority: ${row.priority}`);
    if (!['train', 'validation', 'test'].includes(row.split)) throw new Error(`Unknown split: ${row.split}`);
    if (!row.title || !row.description) throw new Error(`Ticket ${row.id} has empty text.`);
  }
  return true;
}
