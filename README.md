# Support Ticket AI Benchmark

> **AI Crash Course — Hands-on Lab 2: From Rules to Neural Networks**

#### To my dearest punk friend Washington Wanderley

A complete, dependency-free Node.js project that solves the same support-ticket triage problem in three different ways:

1. **Deterministic symbolic rules**
2. **TF-IDF + multiclass softmax regression**
3. **A one-hidden-layer neural network trained with backpropagation**

The repository is designed as a clone-and-run course project. It includes a reproducible synthetic dataset, trained model artifacts, a REST API, a browser comparison dashboard, training and validation charts, an intentional overfitting experiment, Docker, GitHub Actions, and automated tests.

![Project status](https://img.shields.io/badge/status-course%20project-86f7c3)
![Node](https://img.shields.io/badge/node-%3E%3D20-7bb7ff)
![License](https://img.shields.io/badge/license-MIT-f5f7fb)

## Why this project exists

The first parts of the AI Crash Course explain the historical and conceptual transition:

```text
mechanical automation
→ symbolic rules
→ Machine Learning
→ Deep Learning
```

This lab turns that transition into one controlled experiment. Every engine receives the same input contract and is evaluated against the same held-out test set.

```text
Support ticket
      │
      ├── Deterministic rules
      ├── Classical Machine Learning
      └── Neural network
             │
             ▼
Shared benchmark:
accuracy · macro precision · macro recall · macro F1
latency · artifact size · unclassified rate · confusion matrix
```

## Quick start

No external API, database, native package, or paid service is required.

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

The project has no runtime dependencies. `npm install` validates the lockfile and prepares the usual Node workflow, while all model and API code uses Node.js built-ins.

## Run without retraining

Pretrained educational artifacts are committed under `artifacts/`, so the application can start immediately:

```bash
npm start
```

Evaluate an example from the command line:

```bash
node src/cli.js examples/billing.json --engine compare
```

Available engines:

```text
rules
ml
neural
compare
```

## Rebuild the dataset and models

```bash
npm run train
```

This command:

1. creates a deterministic synthetic dataset;
2. writes `data/support-tickets.jsonl`;
3. fits one shared TF-IDF vectorizer;
4. trains category and priority softmax-regression models;
5. trains category and priority neural networks;
6. runs an intentional memorization/overfitting-pressure experiment;
7. evaluates all engines on held-out templates;
8. writes model artifacts, metrics, and loss histories.

Expected local training time is usually tens of seconds, depending on hardware.

## Verify the complete repository

```bash
npm run verify
```

Run all checks:

```bash
npm run check
npm test
npm run verify
npm run benchmark
```

## Docker

```bash
docker compose up --build
```

Open:

```text
http://127.0.0.1:3000
```

Stop the service:

```bash
docker compose down
```

## API endpoints

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/health` | Readiness and loaded-model information |
| `GET` | `/v1/models/metrics` | Held-out benchmark report |
| `GET` | `/v1/models/metadata` | Training and artifact metadata |
| `GET` | `/v1/models/training-history` | Loss and accuracy per epoch |
| `POST` | `/v1/tickets/classify/rules` | Deterministic rules only |
| `POST` | `/v1/tickets/classify/ml` | TF-IDF + softmax regression |
| `POST` | `/v1/tickets/classify/neural` | TF-IDF + neural network |
| `POST` | `/v1/tickets/classify/compare` | Run all three engines |

Example request:

```bash
curl -X POST http://127.0.0.1:3000/v1/tickets/classify/compare \
  -H 'Content-Type: application/json' \
  -d '{
    "id": "ticket-1001",
    "title": "The same payment appears two times",
    "description": "I can see a pair of matching debits for one subscription renewal.",
    "customerTier": "pro",
    "product": "billing",
    "previousTickets": 1
  }'
```

## Input contract

```json
{
  "id": "optional-ticket-id",
  "title": "Ticket title",
  "description": "Longer ticket description",
  "customerTier": "free | pro | business",
  "product": "free-form product name",
  "previousTickets": 0
}
```

At least one of `title` or `description` must contain text.

## Output comparison

```json
{
  "ticketId": "ticket-1001",
  "predictions": {
    "rules": {
      "engine": "rules",
      "category": "billing",
      "priority": "medium",
      "confidence": 0.89,
      "explanation": {
        "deterministic": true,
        "triggeredRules": []
      }
    },
    "machineLearning": {
      "engine": "machine_learning",
      "category": "billing",
      "priority": "high",
      "confidence": 0.73,
      "explanation": {
        "method": "TF-IDF + multiclass softmax regression",
        "topCategoryContributions": []
      }
    },
    "neuralNetwork": {
      "engine": "neural_network",
      "category": "billing",
      "priority": "high",
      "confidence": 0.82,
      "explanation": {
        "method": "TF-IDF + one-hidden-layer neural network",
        "topHiddenActivations": []
      }
    }
  },
  "agreement": true,
  "totalLatencyMs": 1.2
}
```

Exact probabilities and timings vary by model artifact and machine.

## Current synthetic benchmark

The committed model was trained from 1,050 synthetic tickets:

```text
630 training
168 validation
252 held-out test
```

The test split uses templates that are absent from the training split. Vocabulary can overlap because bag-of-words models cannot infer arbitrary unseen synonyms without pretrained semantic representations.

| Engine | Category accuracy | Category macro F1 | Priority macro F1 | Unclassified rate | Avg. latency* |
|---|---:|---:|---:|---:|---:|
| Rules | 58.7% | 72.6% | 29.5% | 41.3% | 0.032 ms |
| Classical ML | 72.2% | 72.3% | 40.7% | 0% | 0.077 ms |
| Neural network | 75.4% | 75.2% | 42.9% | 0% | 0.124 ms |

\*Illustrative local measurements from the committed training run. Latency is hardware-dependent and should not be treated as a universal benchmark.

The rule engine’s macro F1 is high relative to its accuracy because it is very precise when it matches, but it abstains on 41.3% of the test set. This is a useful lesson: one metric cannot describe an entire system.

## How the three engines differ

### 1. Deterministic rules

```text
normalized text
      ↓
explicit regular expressions
      ↓
weighted rule match
      ↓
category + priority
```

Strengths:

- deterministic;
- inspectable;
- low latency;
- no labels or training required;
- easy to guarantee behavior for known phrases.

Limitations:

- incomplete coverage;
- brittle phrasing dependence;
- manual maintenance;
- growing interaction complexity.

### 2. Classical Machine Learning

```text
ticket text + metadata
      ↓
word, bigram, character, and metadata tokens
      ↓
TF-IDF vector
      ↓
multiclass softmax regression
      ↓
class probability distribution
```

The model learns one weight per feature and class. The project exposes the largest local feature contributions for the predicted category.

### 3. Neural network

```text
TF-IDF input vector
      ↓
fully connected hidden layer
      ↓
ReLU
      ↓
dropout during training
      ↓
softmax output
```

The neural network is implemented directly in JavaScript. It includes:

- forward propagation;
- categorical cross-entropy;
- mini-batch gradient descent;
- backpropagation;
- L2 regularization;
- inverted dropout;
- early stopping;
- serialization and loading.

## Training lifecycle

```text
synthetic source templates
          ↓
dataset generation
          ↓
train / validation / test split
          ↓
fit TF-IDF on training only
          ↓
train parameters on training set
          ↓
select best epoch using validation loss
          ↓
final evaluation on untouched test set
          ↓
serialize artifacts
          ↓
load artifacts for inference
```

The vectorizer is fitted on training data only. This prevents validation and test vocabulary statistics from leaking into feature construction.

## Intentional overfitting-pressure experiment

`artifacts/training-history.json` includes `overfitCategory`.

That experiment uses:

- a very small training subset;
- an oversized hidden layer;
- no dropout;
- no L2 regularization;
- a controlled fraction of corrupted labels;
- many epochs.

The dashboard visualizes the resulting generalization gap between training and validation loss. The goal is educational: show how a network can increasingly fit a small, noisy sample without achieving equivalent validation quality.

## Project structure

```text
support-ticket-ai-benchmark/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   ├── workflows/ci.yml
│   └── pull_request_template.md
├── artifacts/                  # Committed trained artifacts and reports
├── data/support-tickets.jsonl  # Reproducible synthetic dataset
├── docs/
│   ├── AI_CRASH_COURSE_HANDS_ON_LAB_2.md
│   ├── ARCHITECTURE.md
│   └── MODEL_CARD.md
├── examples/                   # Ready-to-run JSON requests
├── public/                     # Browser dashboard
├── scripts/                    # GitHub publication helpers
├── src/
│   ├── data/                   # Dataset generator and templates
│   ├── evaluation/             # Metrics
│   ├── models/                 # Rules, regression, neural network
│   ├── preprocessing/          # Normalization and TF-IDF
│   ├── server.js               # REST API and static dashboard
│   └── train.js                # Full training pipeline
├── tests/                      # Node test runner suites
├── Dockerfile
├── docker-compose.yml
└── package.json
```

## Automated tests

```bash
npm test
```

The suite covers:

- deterministic data generation;
- dataset validation;
- text normalization;
- input validation;
- TF-IDF fitting and serialization;
- rule matching and abstention;
- softmax-regression training and reload;
- neural-network training and reload;
- metrics and confusion matrices;
- committed artifact loading;
- HTTP API behavior;
- invalid-request handling.

## GitHub Actions

The CI workflow runs on supported Node versions and executes:

```text
npm ci
npm run check
npm test
npm run verify
npm run benchmark
```

A second job retrains the complete project to verify that the generated dataset and artifacts can be rebuilt from source.

## Publish to your GitHub account

Create an empty GitHub repository named:

```text
support-ticket-ai-benchmark
```

Then run on macOS or Linux:

```bash
./scripts/publish_to_github.sh \
  https://github.com/sergiofigueras/support-ticket-ai-benchmark.git
```

On Windows PowerShell:

```powershell
.\scripts\publish_to_github.ps1 `
  -RepositoryUrl "https://github.com/sergiofigueras/support-ticket-ai-benchmark.git"
```

## Course chapter

The full LinkedIn-course article is included here:

```text
docs/AI_CRASH_COURSE_HANDS_ON_LAB_2.md
```

It includes the theory, implementation walkthrough, equations, code excerpts, architecture diagrams, exercises, review questions, mastery criteria, and the instruction for the next course block.

## Educational limitations

This repository uses synthetic templates and small models to make every implementation inspectable and runnable on an ordinary laptop.

It is not intended for real customer-impacting routing without:

- representative historical data;
- privacy review;
- bias and segment analysis;
- calibrated confidence thresholds;
- operational monitoring;
- human escalation and correction workflows;
- security and abuse testing.

The neural network is built from scratch for education. Production NLP systems commonly use mature frameworks and pretrained embeddings or transformers.

## License

MIT. See [LICENSE](LICENSE).
