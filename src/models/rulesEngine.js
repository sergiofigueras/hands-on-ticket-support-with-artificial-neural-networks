import { normalizeText, validateTicketInput } from '../preprocessing/text.js';

const CATEGORY_RULES = [
  {
    id: 'SECURITY_ACCOUNT_TAKEOVER',
    category: 'security',
    weight: 1.0,
    patterns: [
      /account hacked/, /unknown login/, /unauthorized transaction/, /stolen device/, /api key exposed/, /password changed without/,
      /someone else.*(?:profile|account)/, /secret.*(?:public|visible|published)/,
    ],
  },
  {
    id: 'BILLING_DUPLICATE_CHARGE',
    category: 'billing',
    weight: 0.95,
    patterns: [
      /charged twice/, /duplicate payment/, /invoice amount/, /refund has not arrived/, /unexpected subscription renewal/,
      /payment.*two times/, /pair of matching debits/, /statement.*(?:plan|price)/,
    ],
  },
  {
    id: 'ACCESS_LOGIN_FAILURE',
    category: 'account_access',
    weight: 0.9,
    patterns: [
      /cannot log in/, /account locked/, /password reset/, /two factor code/, /lost access to old email/, /invitation expired/,
      /portal.*rejecting/, /credentials.*authentication screen/, /recovery message.*(?:missing|never)/,
    ],
  },
  {
    id: 'TECHNICAL_RUNTIME_FAILURE',
    category: 'technical_issue',
    weight: 0.9,
    patterns: [
      /api returns/, /dashboard will not load/, /app crashes/, /stopped syncing/, /service is down/, /export is stuck/,
      /endpoint.*(?:slow|expire)/, /white page/, /data stopped flowing/, /blocked by an outage/,
    ],
  },
  {
    id: 'CANCELLATION_INTENT',
    category: 'cancellation',
    weight: 0.9,
    patterns: [
      /cancel my subscription/, /close our account/, /downgrade to free/, /end trial/, /remove the extra seat/, /delete account/,
      /do not bill.*again/, /discontinuing the service/, /account closed/, /last paid period/,
    ],
  },
  {
    id: 'FEATURE_REQUEST_INTENT',
    category: 'feature_request',
    weight: 0.82,
    patterns: [
      /please add/, /dark mode request/, /need bulk editing/, /add another export/, /support custom webhooks/, /add role templates/,
      /useful to have.*capability/, /mass changes/, /consider this enhancement/, /reusable filters/,
    ],
  },
  {
    id: 'GENERAL_INFORMATION_REQUEST',
    category: 'general_question',
    weight: 0.7,
    patterns: [
      /how does/, /where can i find/, /what plans are available/, /service status page/, /support my region/, /how do i invite/,
      /need clarification/, /setup instructions/, /which subscription/, /practical differences.*plan/,
    ],
  },
];

const PRIORITY_PATTERNS = [
  {
    priority: 'critical',
    patterns: [/unauthorized/, /hacked/, /stolen/, /public repository/, /production service is down/, /all users receive errors/],
  },
  {
    priority: 'high',
    patterns: [/account locked/, /charged twice/, /duplicate/, /failing/, /cannot access/, /stopped syncing/, /this is urgent/],
  },
  {
    priority: 'medium',
    patterns: [/refund/, /cancel/, /downgrade/, /invoice/, /timeout/, /reset link/],
  },
];

const PRIORITY_RANK = new Map([
  ['low', 0],
  ['medium', 1],
  ['high', 2],
  ['critical', 3],
]);

function selectPriority(text, ticket, category) {
  let selected = category === 'feature_request' || category === 'general_question' ? 'low' : 'medium';
  const reasons = [];

  for (const rule of PRIORITY_PATTERNS) {
    const matches = rule.patterns.filter((pattern) => pattern.test(text));
    if (matches.length > 0 && PRIORITY_RANK.get(rule.priority) > PRIORITY_RANK.get(selected)) {
      selected = rule.priority;
      reasons.push(`priority:${rule.priority} matched ${matches[0]}`);
    }
  }

  if (ticket.customerTier === 'business' && PRIORITY_RANK.get(selected) < PRIORITY_RANK.get('high')) {
    selected = 'high';
    reasons.push('priority:business-tier escalation');
  }

  if (ticket.previousTickets >= 5 && PRIORITY_RANK.get(selected) < PRIORITY_RANK.get('medium')) {
    selected = 'medium';
    reasons.push('priority:repeat-contact escalation');
  }

  return { priority: selected, reasons };
}

export class RulesEngine {
  classify(rawTicket) {
    const start = process.hrtime.bigint();
    const ticket = validateTicketInput(rawTicket);
    const text = normalizeText(`${ticket.title} ${ticket.description}`);

    const matches = CATEGORY_RULES
      .map((rule) => {
        const matchedPatterns = rule.patterns.filter((pattern) => pattern.test(text));
        return {
          ...rule,
          matchedPatterns,
          score: matchedPatterns.length * rule.weight,
        };
      })
      .filter(({ score }) => score > 0)
      .sort((left, right) => right.score - left.score || right.weight - left.weight);

    const winner = matches[0];
    const category = winner?.category ?? 'unknown';
    const confidence = winner ? Math.min(0.99, 0.55 + winner.score * 0.18) : 0;
    const { priority, reasons: priorityReasons } = selectPriority(text, ticket, category);
    const elapsed = Number(process.hrtime.bigint() - start) / 1e6;

    return {
      engine: 'rules',
      category,
      priority: category === 'unknown' ? 'medium' : priority,
      confidence,
      latencyMs: elapsed,
      explanation: {
        deterministic: true,
        triggeredRules: matches.slice(0, 5).map((match) => ({
          id: match.id,
          category: match.category,
          score: match.score,
          matchedPatterns: match.matchedPatterns.map((pattern) => pattern.source),
        })),
        reasons: [
          ...(winner ? [`Selected ${winner.category} through ${winner.id}.`] : ['No deterministic category rule matched.']),
          ...priorityReasons,
        ],
      },
    };
  }
}

export { CATEGORY_RULES, PRIORITY_PATTERNS };
