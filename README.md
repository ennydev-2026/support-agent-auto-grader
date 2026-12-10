# support-agent-auto-grader

**LLM-as-a-Judge** portfolio project: an auto-grader that scores a support agent’s replies on a 1–5 rubric (accuracy, tone, policy), calibrates against human labels with Cohen’s κ, and checks position and length bias.

**Owner:** [Enny Rodríguez](https://github.com/ennydev-2026)

## Specification

The build spec is **[docs/SDD.md](docs/SDD.md)** (Spec-Driven Design v1). It covers architecture, data (synthetic only), eval metrics, milestones, and mock/offline cost controls. Implementation follows that document.

## Stack (planned)

Python · Claude API (or swappable provider) · Pydantic · pandas · scikit-learn

## Status

Spec only — see [docs/SDD.md](docs/SDD.md) before implementing.