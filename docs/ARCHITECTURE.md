# Architecture

## Runtime view

```text
Browser / API client
        │
        ▼
Node.js HTTP server
        │
        ├── input validation
        ├── deterministic RulesEngine
        ├── StatisticalTicketEngine (softmax regression)
        └── StatisticalTicketEngine (neural network)
                 │
                 ▼
        committed JSON artifacts
```

## Training view

```text
Template library
      ↓
Reproducible synthetic generator
      ↓
Train / validation / test rows
      ↓
TF-IDF fitted on training only
      ↓
┌─────────────────────────┬─────────────────────────┐
│ Softmax regression      │ Dense neural network    │
│ category + priority     │ category + priority     │
└──────────────┬──────────┴──────────────┬──────────┘
               │                         │
               └─────────────┬───────────┘
                             ↓
                     Held-out benchmark
                             ↓
                  JSON artifacts and reports
```

## Design principles

- No external model API.
- No hidden training service.
- Shared input and evaluation contracts.
- Training-only vocabulary fitting.
- Explicit serialization schemas.
- Deterministic random seeds.
- Models can be reloaded without retraining.
- Rules may abstain rather than invent a match.
- The dashboard is a client of the same public API.
