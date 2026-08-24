# AI Crash Course — Hands-on Lab 2: From Rules to Neural Networks — Building a Support Ticket Triage Engine Three Ways

In **Part 1**, we explored where the idea of an intelligent machine came from.

In **Part 2**, we followed the historical transition from mechanical automata to symbolic AI, Machine Learning, Deep Learning, Large Language Models, and agentic systems.

In **Part 3**, we reviewed the technical foundations behind those transitions: features, labels, parameters, training, validation, inference, loss functions, gradient descent, overfitting, and generalization.

Now we are going to implement that history.

Instead of solving three different toy problems, this hands-on chapter solves **one practical problem using three intelligence paradigms**:

```text
1. Deterministic symbolic rules
2. Classical Machine Learning
3. A neural network trained with backpropagation
```

The application receives a support ticket and predicts:

```text
category
+
priority
```

Every engine receives the same input contract. Every engine is tested against the same held-out examples. Every result is measured using the same evaluation harness.

This gives us something far more valuable than a generic statement such as “Deep Learning is more advanced than rules.”

It gives us evidence.

By the end of this lab, you will be able to:

- implement a deterministic rule engine;
- generate a reproducible synthetic dataset;
- create train, validation, and test splits;
- convert text into TF-IDF feature vectors;
- implement multiclass softmax regression;
- calculate categorical cross-entropy;
- train a model with mini-batch gradient descent;
- build a neural network without a high-level ML framework;
- implement forward propagation and backpropagation;
- use dropout, L2 regularization, and early stopping;
- measure accuracy, precision, recall, macro F1, abstention, and latency;
- expose all three engines through a REST API;
- visualize predictions and learning curves in a browser;
- package the project with Docker and GitHub Actions;
- explain when rules, Classical ML, or neural networks are the better engineering choice.

---

# 1. The Question Behind the Lab

Imagine that a support platform receives tickets such as:

```json
{
  "title": "The same payment appears two times",
  "description": "I can see a pair of matching debits for one subscription renewal.",
  "customerTier": "pro",
  "product": "billing",
  "previousTickets": 1
}
```

The desired output is:

```json
{
  "category": "billing",
  "priority": "high"
}
```

Possible categories are:

```text
billing
account_access
technical_issue
security
feature_request
cancellation
general_question
```

Possible priorities are:

```text
low
medium
high
critical
```

At first glance, this appears to be one classification problem.

It is actually several engineering problems:

- How should text be represented?
- Where does the decision logic come from?
- What happens when the wording changes?
- How do we know whether a result is correct?
- What does model confidence mean?
- What happens when no deterministic rule matches?
- How much data is required?
- How expensive is training?
- How expensive is inference?
- Can the decision be explained?
- Can the system be reproduced after cloning the repository?

Our three engines answer those questions differently.

---

# 2. The Three Paradigms

## 2.1 Deterministic symbolic rules

The rule engine represents knowledge explicitly:

```text
IF the text contains "charged twice"
THEN category = billing
```

Its behavior is created by a developer.

```text
human-written rules + ticket
                ↓
             decision
```

The engine does not learn parameters.

It executes policy.

## 2.2 Classical Machine Learning

The classical model receives labeled examples:

```text
ticket text + correct category
```

It learns weights that connect text features to categories.

```text
labeled examples
      ↓
optimization
      ↓
learned parameters
      ↓
prediction function
```

The implementation in this project is:

```text
TF-IDF
+
multiclass softmax regression
```

## 2.3 Neural network

The neural network receives the same feature vector, but it adds a hidden nonlinear representation:

```text
TF-IDF input
      ↓
weighted hidden layer
      ↓
ReLU activation
      ↓
softmax output
```

Its behavior is distributed across many learned weights.

It is more flexible, but also more difficult to inspect.

---

# 3. System Architecture

```text
                         ┌──────────────────────────┐
                         │ Incoming support ticket  │
                         └─────────────┬────────────┘
                                       │
                                       ▼
                         ┌──────────────────────────┐
                         │ Validation and text      │
                         │ normalization            │
                         └─────────────┬────────────┘
                                       │
                ┌──────────────────────┼──────────────────────┐
                │                      │                      │
                ▼                      ▼                      ▼
     ┌────────────────────┐ ┌────────────────────┐ ┌────────────────────┐
     │ Deterministic      │ │ Classical ML       │ │ Neural network     │
     │ rules              │ │                    │ │                    │
     │ regex + metadata   │ │ TF-IDF             │ │ TF-IDF             │
     │ explicit priority  │ │ softmax regression │ │ hidden layer       │
     └─────────┬──────────┘ └─────────┬──────────┘ └─────────┬──────────┘
               │                      │                      │
               └──────────────────────┼──────────────────────┘
                                      │
                                      ▼
                         ┌──────────────────────────┐
                         │ Shared evaluation        │
                         │                          │
                         │ accuracy                 │
                         │ precision                │
                         │ recall                   │
                         │ macro F1                 │
                         │ latency                  │
                         │ abstention               │
                         │ confusion matrix         │
                         └─────────────┬────────────┘
                                       │
                          ┌────────────┴────────────┐
                          │                         │
                          ▼                         ▼
               ┌────────────────────┐   ┌────────────────────┐
               │ REST API           │   │ Browser dashboard  │
               └────────────────────┘   └────────────────────┘
```

The repository is intentionally dependency-free at runtime.

We use modern Node.js and implement the learning algorithms directly in JavaScript. This makes the complete path visible:

```text
input
→ features
→ parameters
→ logits
→ probabilities
→ loss
→ gradients
→ parameter updates
```

There is no external model API and no hidden training service.

---

# 4. Clone and Run the Project

```bash
git clone https://github.com/sergiofigueras/support-ticket-ai-benchmark.git
cd support-ticket-ai-benchmark
npm install
npm test
npm start
```

Open:

```text
http://127.0.0.1:3000
```

The repository already includes trained artifacts, so the API and dashboard can start without retraining.

To rebuild everything:

```bash
npm run train
```

To run the complete verification sequence:

```bash
npm run check
npm test
npm run verify
npm run benchmark
```

---

# 5. Designing the Input Contract

The first responsibility of the system is not prediction.

It is validation.

A malformed input should not travel silently through three engines.

The project accepts:

```json
{
  "id": "optional-id",
  "title": "Ticket title",
  "description": "Ticket description",
  "customerTier": "free",
  "product": "dashboard",
  "previousTickets": 0
}
```

Validation rules include:

- the payload must be an object;
- at least one of title or description must contain text;
- customer tier must be `free`, `pro`, or `business`;
- previous-ticket count must be a non-negative integer;
- absent optional metadata receives a documented default.

The implementation is:

```javascript
export function validateTicketInput(ticket) {
  if (!ticket || typeof ticket !== 'object' || Array.isArray(ticket)) {
    throw new TypeError('Ticket must be a JSON object.');
  }

  const title = String(ticket.title ?? '').trim();
  const description = String(ticket.description ?? '').trim();

  if (!title && !description) {
    throw new TypeError(
      'At least one of title or description must contain text.'
    );
  }

  const customerTier = String(ticket.customerTier ?? 'free');
  const product = String(ticket.product ?? 'dashboard');
  const previousTickets = Number(ticket.previousTickets ?? 0);

  if (!['free', 'pro', 'business'].includes(customerTier)) {
    throw new TypeError(
      'customerTier must be free, pro, or business.'
    );
  }

  if (
    !Number.isInteger(previousTickets)
    || previousTickets < 0
    || previousTickets > 10_000
  ) {
    throw new TypeError(
      'previousTickets must be a non-negative integer.'
    );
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
```

This creates one stable contract for all engines.

---

# 6. Generating a Reproducible Dataset

A Machine Learning model requires examples.

Because this is a public educational project, we do not use real customer messages. Instead, the repository creates synthetic tickets from a controlled template library.

Each category contains separate pools for:

```text
training
validation
test
```

Example training templates for billing:

```javascript
[
  'I was charged twice',
  'Two identical {amount} charges appeared for my {product} subscription.'
]
```

A held-out billing template uses a different sentence:

```javascript
[
  'The payment appears two times',
  'I can see a pair of matching debits for one subscription renewal.'
]
```

The exact training title is absent from the test set.

This is important.

If we evaluate using the same sentences that created the training data, we measure memorization rather than generalization.

## 6.1 Controlled variation

The generator varies:

- amounts;
- products;
- devices;
- error codes;
- time expressions;
- greetings;
- closing phrases;
- customer tiers;
- previous-ticket counts;
- occasional spelling mistakes.

```javascript
const replacements = {
  '{amount}': random.choice(['$19', '$49', '$120', '$650', '$2,400', '€89']),
  '{product}': random.choice(PRODUCTS),
  '{feature}': random.choice(FEATURES),
  '{device}': random.choice(DEVICES),
  '{error}': random.choice(ERRORS),
  '{time}': random.choice(TIMES),
};
```

## 6.2 Fixed random seed

Reproducibility matters.

The generator uses a seeded pseudo-random number generator:

```javascript
const random = createRandom(42);
```

The same seed creates the same dataset, split assignments, training initialization, and shuffle order.

That lets another engineer clone the project and reproduce the experiment.

## 6.3 Current split

The committed dataset contains:

```text
630 training tickets
168 validation tickets
252 test tickets
```

The responsibilities are different:

```text
Training set:
learn parameters

Validation set:
select the best epoch and detect a generalization gap

Test set:
measure final behavior after model development
```

The TF-IDF vocabulary is fitted only on training rows.

Validation and test rows must not influence feature selection or inverse-document-frequency statistics.

---

# 7. Engine One: Deterministic Symbolic Rules

The rule engine represents knowledge in a form a human can inspect directly.

```javascript
const CATEGORY_RULES = [
  {
    id: 'BILLING_DUPLICATE_CHARGE',
    category: 'billing',
    weight: 0.95,
    patterns: [
      /charged twice/,
      /duplicate payment/,
      /payment.*two times/,
      /pair of matching debits/,
    ],
  },
];
```

For each rule, the engine calculates:

```text
number of matching patterns
×
rule weight
```

```javascript
const matches = CATEGORY_RULES
  .map((rule) => {
    const matchedPatterns = rule.patterns.filter(
      (pattern) => pattern.test(text)
    );

    return {
      ...rule,
      matchedPatterns,
      score: matchedPatterns.length * rule.weight,
    };
  })
  .filter(({ score }) => score > 0)
  .sort((left, right) => right.score - left.score);
```

The highest-scoring matching rule selects the category.

When no rule matches, the engine returns:

```json
{
  "category": "unknown",
  "confidence": 0
}
```

That abstention is intentional.

A deterministic engine should not hide a coverage gap by inventing a category.

## 7.1 Priority policy

Priority is also explicit.

Examples:

```text
unauthorized access
→ critical

locked business account
→ high

feature request
→ low
```

Business tier and repeated contact can escalate the result.

## 7.2 Strengths

The rule engine is:

- deterministic;
- auditable;
- fast;
- easy to unit test;
- effective for known phrases;
- independent of labeled training data.

## 7.3 Limitations

The rule engine is also:

- dependent on explicit wording;
- incomplete by default;
- expensive to maintain as language varies;
- vulnerable to interactions among overlapping rules;
- unable to discover patterns that were never encoded.

The held-out benchmark makes this visible.

The current rule engine has high precision when it matches, but it abstains on a substantial portion of test tickets.

This is not necessarily a failure.

In some systems, a safe abstention is preferable to an incorrect automated decision.

---

# 8. Representing Text Numerically

Classical models and neural networks do not receive English sentences directly.

They receive numbers.

We need a feature transformation:

```text
text
↓
tokens
↓
feature vocabulary
↓
numerical vector
```

## 8.1 Normalization

```javascript
export function normalizeText(value) {
  return String(value ?? '')
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9$€]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}
```

For example:

```text
"PÁYMENT—Failed!!!"
```

becomes:

```text
"payment failed"
```

## 8.2 Word tokens

```text
payment
failed
duplicate
charge
```

## 8.3 Word bigrams

```text
bigram:duplicate_charge
bigram:password_reset
```

Bigrams preserve a small amount of local order.

The words `password` and `reset` individually have many possible contexts. Together they form a stronger signal.

## 8.4 Character n-grams

```text
char:^pay
char:paym
char:ayme
```

Character fragments help with:

- spelling variation;
- related word forms;
- partial lexical overlap;
- synthetic typos.

## 8.5 Metadata features

```text
meta:tier=business
meta:product=billing
meta:previous=2to4
```

This lets the model use structured inputs without creating a second feature pipeline.

---

# 9. TF-IDF

A raw word count gives common terms too much influence.

TF-IDF balances two ideas:

```text
Term frequency:
How important is the feature inside this ticket?

Inverse document frequency:
How unusual is the feature across all training tickets?
```

For feature `t` and document `d`:

```text
TF-IDF(t, d) = TF(t, d) × IDF(t)
```

The project uses a smoothed IDF:

```text
IDF(t) = log((1 + N) / (1 + DF(t))) + 1
```

Where:

```text
N     = number of training documents
DF(t) = number of training documents containing feature t
```

The vectorizer then applies L2 normalization:

```text
vector = vector / ||vector||₂
```

Implementation:

```javascript
for (const [index, count] of counts.entries()) {
  vector[index] = (
    count / denominator
  ) * this.idf[index];
}

let norm = 0;
for (const value of vector) {
  norm += value * value;
}

norm = Math.sqrt(norm) || 1;

for (let index = 0; index < vector.length; index += 1) {
  vector[index] /= norm;
}
```

The vocabulary contains up to 1,800 selected features in the committed model.

A ticket becomes something like:

```text
[0, 0.19, 0, 0.47, 0, 0, 0.12, ...]
```

Most entries are zero.

---

# 10. Engine Two: Multiclass Softmax Regression

Softmax regression is the multiclass extension of logistic regression.

For each category, the model calculates a logit:

```text
zₖ = bₖ + Σ(wₖᵢ × xᵢ)
```

Where:

```text
xᵢ   = input feature
wₖᵢ = learned weight connecting feature i to class k
bₖ   = learned bias for class k
```

The model then converts all logits into a probability distribution:

```text
P(class k) = exp(zₖ) / Σ exp(zⱼ)
```

Example:

```json
{
  "billing": 0.72,
  "account_access": 0.04,
  "technical_issue": 0.07,
  "security": 0.05,
  "feature_request": 0.03,
  "cancellation": 0.04,
  "general_question": 0.05
}
```

The category with the greatest value is selected.

## 10.1 Softmax implementation

```javascript
export function softmax(logits) {
  const maxValue = Math.max(...logits);

  const exponents = logits.map(
    (value) => Math.exp(value - maxValue)
  );

  const denominator = exponents.reduce(
    (sum, value) => sum + value,
    0
  ) || 1;

  return exponents.map(
    (value) => value / denominator
  );
}
```

Subtracting the greatest logit improves numerical stability.

---

# 11. Categorical Cross-Entropy

The model needs a numerical measure of error.

For the correct class `y`:

```text
loss = -log(P(y))
```

If the correct category is `billing`:

```text
Model A:
P(billing) = 0.90
loss ≈ 0.105

Model B:
P(billing) = 0.10
loss ≈ 2.303
```

Confident incorrect predictions receive a larger penalty.

Implementation:

```javascript
export function crossEntropy(probabilities, targetIndex) {
  const probability = Math.max(
    probabilities[targetIndex] ?? 0,
    1e-12
  );

  return -Math.log(probability);
}
```

The small lower bound prevents `log(0)`.

---

# 12. Gradient Descent for Softmax Regression

Training repeats this loop:

```text
1. Select a mini-batch.
2. Calculate logits.
3. Apply softmax.
4. Calculate prediction error.
5. Calculate gradients.
6. Update weights and biases.
7. Measure validation loss.
8. Repeat.
```

For class `k`, the output error is:

```text
errorₖ = predictedₖ - targetₖ
```

The gradient for one weight is:

```text
∂L / ∂wₖᵢ = errorₖ × xᵢ
```

The update is:

```text
new weight = old weight - learning rate × gradient
```

Implementation excerpt:

```javascript
for (let classIndex = 0; classIndex < this.classCount; classIndex += 1) {
  const error = (
    probabilities[classIndex]
    - (classIndex === target ? 1 : 0)
  ) * sampleWeight;

  gradBiases[classIndex] += error;

  const offset = classIndex * this.inputSize;

  for (let featureIndex = 0; featureIndex < this.inputSize; featureIndex += 1) {
    const value = vector[featureIndex];

    if (value !== 0) {
      gradWeights[offset + featureIndex] += error * value;
    }
  }
}
```

L2 regularization adds a penalty proportional to the current weight:

```javascript
const gradient = (
  gradWeights[index] * inverseBatch
  + this.l2 * this.weights[index]
);
```

This discourages unnecessarily large weights.

---

# 13. Validation and Early Stopping

At the end of each epoch, the model records:

```text
training loss
training accuracy
validation loss
validation accuracy
```

The best parameters are the parameters that achieved the lowest validation loss—not necessarily the parameters from the final epoch.

```javascript
if (validation.loss < bestValidationLoss - 1e-5) {
  bestValidationLoss = validation.loss;
  bestWeights = cloneTyped(this.weights);
  bestBiases = cloneTyped(this.biases);
  staleEpochs = 0;
} else {
  staleEpochs += 1;

  if (staleEpochs >= this.patience) {
    break;
  }
}
```

This is early stopping.

It treats validation performance as a signal that the model may no longer be improving its ability to generalize.

---

# 14. Explaining the Linear Model

Softmax regression is relatively interpretable.

For the predicted category, the contribution of feature `i` is:

```text
feature value × class weight
```

```javascript
contribution = value * weight;
```

The API returns the largest absolute contributions:

```json
{
  "feature": "bigram:duplicate_charge",
  "value": 0.31,
  "weight": 1.82,
  "contribution": 0.56
}
```

This explanation means:

> This feature changed the predicted class logit by this amount for this input.

It does not mean:

- the feature caused the customer’s problem;
- the feature is independently sufficient;
- the model is unbiased;
- the predicted confidence is calibrated;
- the decision should be automated without policy controls.

---

# 15. Engine Three: A Neural Network

The neural network uses the same TF-IDF vector.

That is a deliberate experimental control.

If both models used different text representations, we could not tell whether an improvement came from the classifier or the features.

The architecture is:

```text
Input vector: 1,800 features
             │
             ▼
Dense hidden layer
             │
             ▼
ReLU activation
             │
             ▼
Dropout during training
             │
             ▼
Dense output layer
             │
             ▼
Softmax probabilities
```

For hidden unit `h`:

```text
hidden_preₕ = biasₕ + Σ(input_weightₕᵢ × xᵢ)
```

ReLU is:

```text
ReLU(z) = max(0, z)
```

The output layer calculates logits from hidden activations.

---

# 16. Forward Propagation

```javascript
for (let hiddenIndex = 0; hiddenIndex < this.hiddenSize; hiddenIndex += 1) {
  let value = this.hiddenBiases[hiddenIndex];
  const offset = hiddenIndex * this.inputSize;

  for (let featureIndex = 0; featureIndex < this.inputSize; featureIndex += 1) {
    const input = vector[featureIndex];

    if (input !== 0) {
      value += this.inputWeights[offset + featureIndex] * input;
    }
  }

  hiddenPre[hiddenIndex] = value;
  let activation = value > 0 ? value : 0;
  hidden[hiddenIndex] = activation;
}
```

Then the output logits:

```javascript
for (let classIndex = 0; classIndex < this.classCount; classIndex += 1) {
  let value = this.outputBiases[classIndex];
  const offset = classIndex * this.hiddenSize;

  for (let hiddenIndex = 0; hiddenIndex < this.hiddenSize; hiddenIndex += 1) {
    value += (
      this.outputWeights[offset + hiddenIndex]
      * hidden[hiddenIndex]
    );
  }

  logits[classIndex] = value;
}
```

Finally:

```javascript
probabilities = softmax(logits);
```

---

# 17. Backpropagation

Backpropagation applies the chain rule from the output loss back through the network.

The output error is the same softmax-cross-entropy error:

```text
output delta = predicted probability - target
```

That error produces gradients for:

```text
output weights
output biases
```

Then each hidden unit receives a weighted sum of output errors:

```text
hidden deltaₕ =
Σ(output weightₖₕ × output deltaₖ)
```

The ReLU derivative is:

```text
1 when hidden_pre > 0
0 otherwise
```

The hidden delta creates gradients for:

```text
input weights
hidden biases
```

Implementation excerpt:

```javascript
for (let hiddenIndex = 0; hiddenIndex < this.hiddenSize; hiddenIndex += 1) {
  let delta = 0;

  for (let classIndex = 0; classIndex < this.classCount; classIndex += 1) {
    delta += (
      this.outputWeights[
        classIndex * this.hiddenSize + hiddenIndex
      ]
      * outputDelta[classIndex]
    );
  }

  if (state.hiddenPre[hiddenIndex] <= 0) {
    delta = 0;
  }

  delta *= state.dropoutMask[hiddenIndex];
  gradHiddenBiases[hiddenIndex] += delta;
}
```

This is the core learning mechanism introduced conceptually in Part 3.

Here, it is visible in executable code.

---

# 18. Dropout

During training, dropout temporarily disables randomly selected hidden activations.

```javascript
const keep = random() >= this.dropoutRate;

dropoutMask[hiddenIndex] = keep
  ? 1 / keepProbability
  : 0;

activation *= dropoutMask[hiddenIndex];
```

The scaling is **inverted dropout**.

Kept activations are divided by the keep probability during training, so inference does not need a separate rescaling step.

Conceptually, dropout discourages the network from depending entirely on one fragile internal pathway.

---

# 19. The Intentional Overfitting-Pressure Experiment

The repository trains an additional neural network that is not used for inference.

Its purpose is educational.

It uses:

```text
very small training subset
oversized hidden layer
no dropout
no L2 regularization
controlled label corruption
many epochs
```

The network can increasingly fit the tiny, noisy training sample.

The dashboard compares:

```text
training loss
versus
validation loss
```

In the committed run, training loss becomes much smaller than validation loss, creating a large generalization gap.

This is the central lesson:

> A model can become better at fitting the data it has seen without becoming equally better on the data it has not seen.

Overfitting should be diagnosed through validation behavior, not through training loss alone.

---

# 20. Shared Evaluation Harness

Every engine receives the same held-out rows.

```javascript
function evaluateEngine(engine, rows) {
  const results = rows.map((row) => engine.classify(row));

  return {
    category: classificationMetrics(
      rows.map(({ category }) => category),
      results.map(({ category }) => category),
      CATEGORIES,
    ),
    priority: classificationMetrics(
      rows.map(({ priority }) => priority),
      results.map(({ priority }) => priority),
      PRIORITIES,
    ),
  };
}
```

We measure:

- accuracy;
- macro precision;
- macro recall;
- macro F1;
- per-class metrics;
- confusion matrix;
- unclassified rate;
- average and percentile latency;
- serialized artifact size;
- training time.

---

# 21. Why Macro F1 Matters

Accuracy is:

```text
correct predictions / total predictions
```

It is useful, but it can hide class-specific failure.

Precision for class `c` is:

```text
true positives for c
/
all predictions of c
```

Recall is:

```text
true positives for c
/
all actual examples of c
```

F1 combines them:

```text
F1 = 2 × precision × recall / (precision + recall)
```

Macro F1 calculates F1 separately for every category and then averages them.

Every category receives equal importance, even when one category contains fewer examples.

This is useful for support routing because an excellent result on general questions should not hide a severe failure on security tickets.

---

# 22. Abstention Changes Metric Interpretation

The deterministic engine can return:

```text
unknown
```

In the committed benchmark, it is very precise when it matches, but it leaves part of the test set unclassified.

That produces an interesting result:

```text
high per-class precision
+
limited coverage
```

Its macro F1 can appear competitive while its overall accuracy is lower and its unclassified rate is much higher.

This demonstrates why one metric is not enough.

A deployment decision should consider:

```text
quality
coverage
latency
cost
explainability
risk of an incorrect action
availability of human fallback
```

---

# 23. Current Synthetic Results

The committed artifacts produced approximately:

| Engine | Category accuracy | Category macro F1 | Priority macro F1 | Unclassified rate | Average latency |
|---|---:|---:|---:|---:|---:|
| Deterministic rules | 58.7% | 72.6% | 29.5% | 41.3% | 0.032 ms |
| Classical ML | 72.2% | 72.3% | 40.7% | 0% | 0.077 ms |
| Neural network | 75.4% | 75.2% | 42.9% | 0% | 0.124 ms |

These numbers are not claims about real support systems.

They describe one synthetic generator, one seed, one feature pipeline, and one model configuration.

The useful conclusions are comparative:

1. Rules are extremely fast and precise for encoded cases.
2. Rules have explicit coverage gaps.
3. Learned models classify every example.
4. The neural network provides a modest gain over the linear baseline in this experiment.
5. Priority prediction is harder than category prediction.
6. Greater model complexity increases artifact size and inference cost.
7. A benchmark should report trade-offs, not only the highest score.

---

# 24. REST API

The project exposes:

```text
POST /v1/tickets/classify/rules
POST /v1/tickets/classify/ml
POST /v1/tickets/classify/neural
POST /v1/tickets/classify/compare
```

Additional endpoints:

```text
GET /health
GET /v1/models/metrics
GET /v1/models/metadata
GET /v1/models/training-history
```

The comparison endpoint runs all three engines:

```javascript
const predictions = {
  rules: rules.classify(ticket),
  machineLearning: bundle.machineLearning.classify(ticket),
  neuralNetwork: bundle.neuralNetwork.classify(ticket),
};
```

It also reports whether all predicted categories agree.

---

# 25. Browser Dashboard

The dashboard is not a separate fake demonstration.

It consumes the same public API.

The user can:

- enter a ticket;
- load held-out examples;
- compare three categories and priorities;
- inspect confidence values;
- inspect triggered rules;
- inspect top linear-model contributions;
- inspect top neural hidden activations;
- compare latency;
- view held-out benchmark cards;
- view training and validation loss curves;
- observe the overfitting-pressure experiment.

This is important for a portfolio project.

A reviewer can clone the repository, start one process, and inspect the complete system through the browser.

---

# 26. Serialization and Inference

Training changes parameters.

Inference uses fixed parameters.

The project serializes:

```text
TF-IDF vocabulary
IDF values
linear weights and biases
neural-network weights and biases
training histories
metadata
benchmark metrics
```

Example:

```javascript
await writeJson(
  path.join(artifactsDirectory, 'neural-category.json'),
  neuralCategory.toJSON()
);
```

At startup:

```javascript
const model = NeuralNetworkClassifier.fromJSON(payload);
```

This demonstrates the complete lifecycle:

```text
data
→ training
→ validation
→ artifact
→ deployment
→ inference
```

A model that only exists inside a training process is not a deployable software component.

---

# 27. Automated Tests

The repository uses Node’s built-in test runner.

```bash
npm test
```

The tests cover:

- deterministic dataset generation;
- valid split construction;
- text normalization;
- token features;
- input validation;
- TF-IDF normalization;
- TF-IDF serialization;
- rule matches;
- rule abstention;
- softmax training;
- softmax serialization;
- neural-network training;
- neural-network serialization;
- metrics and confusion matrices;
- committed artifact loading;
- API health;
- API inference;
- invalid-request rejection.

Example:

```javascript
test('rules engine can abstain when no rule matches', () => {
  const result = engine.classify({
    title: 'A curious observation',
    description: 'Something unusual happened without domain clues.',
    customerTier: 'free',
    product: 'dashboard',
    previousTickets: 0,
  });

  assert.equal(result.category, 'unknown');
  assert.equal(result.confidence, 0);
});
```

Another test reconstructs models from serialized JSON and verifies their predictions.

This catches a common project failure:

```text
training works
but deployment loading does not
```

---

# 28. Docker

```bash
docker compose up --build
```

The container:

- uses Node.js 22 Alpine;
- installs from the lockfile;
- runs as the non-root `node` user;
- exposes port 3000;
- includes an HTTP health check;
- loads committed model artifacts.

The Docker configuration is deliberately small because the project has no external runtime dependencies.

---

# 29. GitHub Actions

The CI workflow verifies the repository after every push and pull request.

It runs:

```text
syntax check
automated tests
artifact verification
held-out benchmark
```

A separate job retrains the project from source.

That distinction matters.

The first job asks:

> Do the committed artifacts and application work?

The second asks:

> Can the artifacts be reproduced from the source pipeline?

A repository that only works because of an unexplained binary or stale artifact is not fully reproducible.

---

# 30. Choosing the Right Paradigm

## Use deterministic rules when:

- conditions are authoritative;
- behavior must be exact;
- input variation is limited;
- errors are expensive;
- explanation must be direct;
- labeled data is unavailable;
- safe abstention is acceptable.

Examples:

```text
account is contractually suspended
mandatory compliance routing
exact product entitlement
explicit security keyword requiring escalation
```

## Use Classical Machine Learning when:

- representative labeled data exists;
- inputs are structured or moderately sized text vectors;
- latency and artifact size matter;
- a linear baseline performs well;
- local feature contributions are valuable;
- neural complexity is not yet justified.

## Use a neural network when:

- nonlinear relationships improve measured quality;
- enough data or transfer learning is available;
- additional complexity is justified;
- the team can monitor generalization;
- inference cost remains acceptable;
- a strong baseline has already been established.

## Use a hybrid architecture when:

- some decisions are authoritative;
- other patterns are learned;
- the model needs guardrails;
- low confidence should trigger human review;
- rules should override or constrain probabilistic behavior.

The correct progression is not:

```text
rules are old
therefore replace them with neural networks
```

It is:

```text
start with the problem
define measurable behavior
build a baseline
compare alternatives
choose the simplest system that satisfies the requirement
```

---

# 31. Common Misconceptions

## “The neural network understands the ticket.”

The model transforms a TF-IDF vector through learned mathematical functions.

Its performance may be useful, but the experiment does not establish human-like understanding.

## “The highest confidence is always the most trustworthy result.”

The output is not probability-calibrated in this lab.

Confidence is the greatest softmax value, not a guarantee of correctness.

## “The rule engine is worse because it abstains.”

Abstention may be a safety feature.

The correct evaluation depends on the downstream fallback.

## “A lower training loss proves a better model.”

Training loss measures fit to seen examples.

Validation and test behavior measure generalization.

## “The neural network is automatically better because it is Deep Learning.”

In this experiment, its gain is modest and its artifact is larger.

Engineering decisions should be based on measured trade-offs.

## “Synthetic data proves production readiness.”

It does not.

Synthetic data proves that the code path and educational concepts work under controlled assumptions.

---

# 32. Production Evolution Path

A real support-triage platform would add:

```text
representative historical tickets
privacy-safe data preparation
multilingual support
pretrained text embeddings
probability calibration
confidence thresholds
human review queues
customer-impact analysis
segment metrics
concept-drift monitoring
feedback and label correction
model registry
controlled rollout
rollback
observability
```

A mature hybrid policy might be:

```text
known critical security rule
→ immediate security escalation

high-confidence learned category
→ automatic routing

low-confidence result
→ general triage queue

rule/model disagreement
→ human review
```

The model should be one component of an operational decision system.

---

# 33. Hands-on Exercises

## Exercise 1 — Add a new deterministic rule

Create a rule for:

```text
DATA_EXPORT_REQUEST
```

Classify it as either a general question or feature request according to an explicit policy.

Add tests for:

- one matching phrase;
- one paraphrase that should not match;
- one conflicting phrase.

## Exercise 2 — Add a new category

Add:

```text
privacy_request
```

Update:

- category labels;
- training templates;
- validation templates;
- test templates;
- deterministic rules;
- examples;
- tests.

Retrain and inspect the confusion matrix.

## Exercise 3 — Remove character n-grams

Train a model using only:

```text
word unigrams
word bigrams
metadata
```

Compare performance on misspelled test tickets.

## Exercise 4 — Change vocabulary size

Compare:

```text
300 features
900 features
1,800 features
3,000 features
```

Measure:

- category macro F1;
- artifact size;
- training time;
- inference time.

## Exercise 5 — Tune the learning rate

Train softmax regression with:

```text
0.01
0.05
0.2
0.5
1.0
```

Plot the training and validation loss.

Explain slow convergence and unstable updates.

## Exercise 6 — Remove early stopping

Train for a fixed number of epochs.

Compare the final parameters with the best-validation parameters.

## Exercise 7 — Change neural-network width

Compare hidden sizes:

```text
4
16
32
64
128
```

Measure the performance and artifact-size trade-off.

## Exercise 8 — Create a low-confidence policy

When the greatest learned probability is below a threshold:

```text
category = needs_human_review
```

Measure:

- coverage;
- accuracy among accepted predictions;
- review rate.

## Exercise 9 — Add probability calibration

Use a separate calibration set and compare:

```text
raw softmax confidence
versus
calibrated probability
```

Do not fit the calibrator on training examples.

## Exercise 10 — Add a pretrained embedding challenger

Keep the rules and TF-IDF baselines.

Add one pretrained text-embedding model and train a lightweight classifier on top.

Compare quality, size, latency, licensing, and offline requirements.

## Exercise 11 — Add model disagreement routing

When the linear and neural models disagree:

```text
send to human review
```

Measure how often they disagree and how accurate each model is within the disagreement subset.

## Exercise 12 — Add an experiment report

Generate one Markdown report containing:

- configuration;
- seed;
- data counts;
- metrics;
- confusion matrices;
- best epoch;
- artifact checksums.

---

# 34. Review Questions

1. What is the principal difference between a deterministic rule engine and a learned classifier?

2. Why is this project more informative than solving three unrelated problems?

3. What are the seven support-ticket categories?

4. Why does the project use separate template pools for training, validation, and test?

5. What does a fixed random seed provide?

6. Which parts of the system learn parameters?

7. Does the deterministic rules engine require training labels?

8. Why can rule abstention be desirable?

9. What is the difference between coverage and accuracy?

10. Why can a rule engine have high precision and low coverage?

11. What happens during text normalization?

12. Why are stop words removed?

13. What information do word bigrams preserve?

14. Why can character n-grams help with misspellings?

15. How are customer tier and product represented in the feature vector?

16. What is term frequency?

17. What is inverse document frequency?

18. Why must the TF-IDF vocabulary be fitted on training data only?

19. What would leak if validation and test rows influenced IDF values?

20. What does each softmax-regression weight represent?

21. What is a logit?

22. Why is the maximum logit subtracted before exponentiation?

23. Why do softmax outputs sum to one?

24. What does categorical cross-entropy measure?

25. Why does a confident incorrect prediction receive a large loss?

26. What is the difference between a batch and an epoch?

27. How is the softmax output error calculated?

28. How does a feature value affect a weight gradient?

29. What role does the learning rate play?

30. What can happen when the learning rate is too high?

31. What can happen when it is too low?

32. What does L2 regularization discourage?

33. What is early stopping?

34. Why are the final-epoch parameters not necessarily the best parameters?

35. How is a local linear-model contribution calculated?

36. Why is that contribution not a causal explanation?

37. What additional transformation does the neural network learn?

38. What is ReLU?

39. What happens to the gradient of a ReLU unit when its pre-activation is negative?

40. What is dropout?

41. Why does the implementation scale kept activations during training?

42. What does backpropagation calculate?

43. What does gradient descent do with those gradients?

44. What is the purpose of the intentional overfitting-pressure experiment?

45. What pattern indicates a generalization gap?

46. Why is training loss alone insufficient?

47. Define precision for one support category.

48. Define recall for one support category.

49. What does macro F1 prevent a dominant category from hiding?

50. What information appears in a confusion matrix?

51. Why should unclassified rate be reported for the rule engine?

52. Why are latency results hardware-dependent?

53. Why is artifact size an engineering metric?

54. Which engine is easiest to explain directly?

55. Which engine is the smallest and fastest in this experiment?

56. Which learned engine achieved the strongest category result in the committed run?

57. Why is that result not proof that neural networks always win?

58. What is the difference between training and inference?

59. Why are model artifacts committed to the repository?

60. Why must serialization and reloading be tested?

61. How does the browser dashboard communicate with the engines?

62. What should happen when a real production model has low confidence?

63. Why is softmax confidence not automatically a calibrated probability?

64. What additional controls are needed before real customer-impacting deployment?

65. When should deterministic rules be preferred?

66. When is Classical Machine Learning a strong baseline?

67. When might a neural network justify its additional complexity?

68. Why do production systems often combine rules and learned models?

69. Explain the complete flow:

```text
raw ticket
→ validation
→ normalization
→ tokens
→ TF-IDF
→ logits
→ softmax
→ loss
→ gradients
→ parameter update
→ validation
→ serialized artifact
→ inference
```

70. Design a production policy for rule/model disagreement without allowing an uncertain prediction to silently route a critical security ticket.

---

# 35. Mastery Criterion

Consider this hands-on lab mastered when you can:

- explain the difference between symbolic rules, Classical ML, and neural networks;
- generate the synthetic dataset with a fixed seed;
- explain why train, validation, and test have different responsibilities;
- implement text normalization and tokenization;
- calculate TF-IDF conceptually;
- describe every term in the softmax equation;
- explain categorical cross-entropy;
- derive the softmax output error at a conceptual level;
- explain a mini-batch gradient-descent update;
- implement a one-hidden-layer forward pass;
- explain backpropagation through the output and hidden layers;
- explain ReLU, dropout, L2 regularization, and early stopping;
- distinguish training fit from generalization;
- interpret accuracy, precision, recall, F1, confusion matrix, and abstention;
- explain a local linear-model contribution without claiming causality;
- run the API, dashboard, CLI, tests, Docker image, and training pipeline;
- rebuild and reload the committed artifacts;
- justify which engine should be selected under different product constraints;
- correctly answer at least 58 of the 70 review questions.

---

# Instruction for the Next Block

> **Create “AI Crash Course - Part 4: Transformers — The Architecture Behind Modern Large Language Models” as a detailed LinkedIn course article in English. Connect it to Parts 1, 2, 3 and Hands-on Labs 1 and 2. Explain why recurrent sequence processing became a limitation; introduce tokenization, input embeddings, positional information, self-attention, query/key/value projections, scaled dot-product attention, multi-head attention, feed-forward networks, residual connections, layer normalization, encoder-only, decoder-only, and encoder-decoder architectures; explain causal masking, transformer training, autoregressive generation, context windows, and the difference between training and inference; include detailed ASCII architecture diagrams, implementation-oriented pseudocode, practical software examples, common misconceptions, engineering trade-offs, review questions, a mastery criterion, and the instruction for the following block on embeddings.**

---

# Final Takeaway

The history of AI is not a sequence in which every new paradigm makes the previous one useless.

It is a growing engineering toolbox.

```text
Rules provide control.
Classical ML provides efficient learning.
Neural networks provide flexible representation capacity.
```

The job of an AI engineer is not to select the most fashionable method.

It is to define the problem, create a measurable baseline, compare alternatives, understand failure modes, and choose the simplest system that satisfies the real requirement.
