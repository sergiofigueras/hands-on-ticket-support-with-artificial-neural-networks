const STOP_WORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'but', 'by', 'can', 'could',
  'did', 'do', 'does', 'for', 'from', 'had', 'has', 'have', 'hello', 'help', 'hi',
  'how', 'i', 'if', 'in', 'into', 'is', 'it', 'its', 'me', 'my', 'no', 'not',
  'of', 'on', 'or', 'our', 'please', 'so', 'support', 'team', 'than', 'that',
  'the', 'their', 'this', 'to', 'us', 'was', 'we', 'were', 'what', 'when',
  'where', 'which', 'with', 'would', 'you', 'your', 'thanks', 'thank',
]);

export function normalizeText(value) {
  return String(value ?? '')
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9$€]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function wordTokens(text) {
  return normalizeText(text)
    .split(' ')
    .filter((token) => token.length >= 2 && !STOP_WORDS.has(token));
}

function characterNgrams(token, minN = 3, maxN = 4) {
  const normalized = `^${token}$`;
  const ngrams = [];
  for (let size = minN; size <= maxN; size += 1) {
    if (normalized.length < size) continue;
    for (let index = 0; index <= normalized.length - size; index += 1) {
      ngrams.push(`char:${normalized.slice(index, index + size)}`);
    }
  }
  return ngrams;
}

export function ticketTokens(ticket) {
  const titleTokens = wordTokens(ticket.title);
  const descriptionTokens = wordTokens(ticket.description);
  const words = [...titleTokens, ...descriptionTokens];

  const bigrams = [];
  for (let index = 0; index < words.length - 1; index += 1) {
    bigrams.push(`bigram:${words[index]}_${words[index + 1]}`);
  }

  const charNgrams = words
    .filter((token) => token.length >= 4 && token.length <= 14)
    .flatMap((token) => characterNgrams(token));

  const previousBucket = ticket.previousTickets >= 5
    ? '5plus'
    : ticket.previousTickets >= 2
      ? '2to4'
      : '0to1';

  const metadata = [
    `meta:tier=${ticket.customerTier}`,
    `meta:product=${ticket.product}`,
    `meta:previous=${previousBucket}`,
  ];

  return [...words, ...bigrams, ...charNgrams, ...metadata];
}

export function validateTicketInput(ticket) {
  if (!ticket || typeof ticket !== 'object' || Array.isArray(ticket)) {
    throw new TypeError('Ticket must be a JSON object.');
  }

  const title = String(ticket.title ?? '').trim();
  const description = String(ticket.description ?? '').trim();
  if (!title && !description) {
    throw new TypeError('At least one of title or description must contain text.');
  }

  const customerTier = String(ticket.customerTier ?? 'free');
  const product = String(ticket.product ?? 'dashboard');
  const previousTickets = Number(ticket.previousTickets ?? 0);

  if (!['free', 'pro', 'business'].includes(customerTier)) {
    throw new TypeError('customerTier must be free, pro, or business.');
  }
  if (!Number.isInteger(previousTickets) || previousTickets < 0 || previousTickets > 10_000) {
    throw new TypeError('previousTickets must be a non-negative integer.');
  }

  return {
    id: ticket.id ? String(ticket.id) : undefined,
    title,
    description,
    customerTier,
    product,
    previousTickets,
  };
}
