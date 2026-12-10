# Spec-Driven Design: Auto-Grader for a Support Agent

**Document version:** 1.0  
**Owner:** Enny Rodríguez  
**Status:** Approved for implementation (spec only; no code in this revision)  
**Skill practiced:** LLM-as-a-Judge (one eval = one skill)

---

## 1. Problem and goal

### Problem

Customer-support agents powered by large language models (LLMs) can sound fluent while being wrong, off-brand, or policy-violating. Manual QA on every reply does not scale. Teams need a repeatable way to **score** agent replies on dimensions that matter (accuracy, tone, policy) and to **validate** that an automated judge agrees with humans well enough to trust it for regression checks and prompt iteration.

### Goal

Build a portfolio-grade **auto-grader** that:

1. Runs a **sample support agent** that answers tickets for a **fictional SaaS product** (synthetic data only).
2. Grades each reply with an **LLM-as-judge** using a **1–5 rubric** (accuracy, tone, policy) and **structured JSON** outputs validated by **Pydantic**.
3. Supports **human calibration**: hand-label a fixed set of replies and measure **agreement** with the judge using **Cohen’s kappa** and related metrics.
4. Runs **bias probes** (swap reply order; vary reply length) to detect **position** and **length** bias in the judge.
5. Ships with **near-zero API cost** for CI and local development via **mock/offline** modes (no API keys required for tests).

### Success criteria (project-level)

| Outcome | Target |
|--------|--------|
| End-to-end CLI or script path: generate replies → judge → export scores | Works in mock mode; optional live LLM |
| Rubric documented with anchor examples per dimension | 1–5 scale, three dimensions |
| Calibration set | ≥ 100 human-graded reply pairs (ticket context + agent reply) |
| Inter-rater agreement (human vs LLM judge) | Cohen’s κ ≥ **0.60** (substantial agreement) on **overall** or per-dimension after one calibration iteration |
| Bias checks | Documented κ or score delta when order/length is manipulated; no criterion fails silently |
| Reproducibility | Pinned dependencies; deterministic mock judge |

---

## 2. Scope and non-goals

### In scope

- Synthetic **product knowledge base** and **support tickets** for a fake SaaS (e.g. “TaskFlow” — project management).
- **Support agent** (single-turn or minimal multi-turn) that produces candidate replies from ticket + KB context.
- **Rubric design** with written criteria and short good/bad examples per score band.
- **Judge pipeline**: prompt template → LLM (or mock) → **Pydantic** `GradeResult` JSON.
- **Calibration workflow**: export CSV/Parquet for human labeling; ingest labels; compute κ, accuracy within 1 point, MAE.
- **Bias experiments**: A/B order swap on paired replies; short vs padded-length replies on identical substance.
- **Analysis notebooks or scripts** using **pandas**; agreement and simple summaries using **scikit-learn** / **scipy** where appropriate.
- **Provider-agnostic** LLM client interface (default adapter for Anthropic Claude API as in the reference card; swappable).

### Non-goals

- Production ticketing integration (Zendesk, Intercom, etc.).
- Real customer data, employer data, or live API keys committed to the repo.
- Training or fine-tuning a custom judge model.
- Multi-language support beyond English for v1.
- Automated CI gates blocking merges (that is a separate “CI gates” portfolio project).
- Hallucination fact-checking against external corpora (separate skill).

---

## 3. Architecture

### High-level flow

```mermaid
flowchart TB
  subgraph Data
    KB[(Knowledge Base JSON/YAML)]
    TIX[(Ticket Dataset)]
    CAL[(Calibration Labels)]
  end

  subgraph Agent
    SA[Support Agent]
    SA --> REPLIES[(Generated Replies)]
  end

  subgraph Judge
    RUB[Rubric + Examples]
    JUD[LLM Judge]
    MOCK[Mock Judge]
    VAL[Pydantic Validator]
    RUB --> JUD
    RUB --> MOCK
    JUD --> VAL
    MOCK --> VAL
    VAL --> SCORES[(Structured Scores)]
  end

  subgraph Eval
    HUM[Human Labeling Export/Import]
    MET[Metrics: κ, MAE, bias deltas]
    REP[Reports / CLI summary]
  end

  KB --> SA
  TIX --> SA
  REPLIES --> JUD
  REPLIES --> MOCK
  SCORES --> MET
  CAL --> MET
  HUM --> CAL
  REPLIES --> HUM
  MET --> REP
```

### Design principles

- **Separation of concerns:** agent generation, judging, and metrics are separate modules with stable interfaces.
- **Testability:** all core paths run without network when `JUDGE_MODE=mock` or `--mock`.
- **Auditability:** every grade stores rubric version, model id (or `mock`), prompt hash, and raw JSON.
- **Calibration-first:** the judge prompt and rubric are versioned artifacts; κ is computed against frozen human labels.

---

## 4. Components and interfaces

### 4.1 Domain models (Pydantic)

Suggested types (names may adjust at implementation):

| Model | Fields (illustrative) |
|-------|------------------------|
| `Ticket` | `id`, `subject`, `body`, `customer_tier`, `metadata` |
| `KnowledgeArticle` | `id`, `title`, `body`, `tags` |
| `AgentReply` | `ticket_id`, `text`, `agent_version`, `created_at` |
| `RubricDimension` | `name` (`accuracy` \| `tone` \| `policy`), `description`, `anchors` (map 1–5 → example text) |
| `DimensionScore` | `dimension`, `score` (int 1–5), `rationale` (str) |
| `GradeResult` | `reply_id`, `rubric_version`, `dimensions[]`, `overall_notes`, `judge_model`, `raw_json` |
| `HumanLabel` | `reply_id`, `grader_id`, `dimension_scores`, `overall_score` (optional), `notes` |

Validation rules:

- Scores must be integers in `[1, 5]`.
- Judge output must parse as `GradeResult` or fail with a logged retry policy (live mode only; mock always valid).

### 4.2 Support agent

**Responsibility:** Given `Ticket` + retrieved `KnowledgeArticle` snippets, produce `AgentReply`.

**Interface:**

```python
class SupportAgent(Protocol):
    def answer(self, ticket: Ticket, context: list[KnowledgeArticle]) -> AgentReply: ...
```

**Implementation options (v1):**

- `LlmSupportAgent` — calls chat completion API with system prompt + KB excerpts.
- `FixtureSupportAgent` — reads pre-generated replies from `data/fixtures/replies.jsonl` for offline demos.

Retrieval for v1 can be keyword/tag match over the KB (no vector DB required).

### 4.3 LLM client (provider-agnostic)

**Interface:**

```python
class LlmClient(Protocol):
    def complete(self, system: str, user: str, *, temperature: float = 0.0) -> str: ...
```

**Adapters:**

| Adapter | Use case |
|---------|----------|
| `AnthropicClient` | Default live path (`ANTHROPIC_API_KEY`) |
| `MockLlmClient` | Deterministic strings from hashes of input (tests) |
| `RecordingClient` | Wraps live client; writes fixtures for replay |

Environment variables (no secrets in repo):

- `LLM_PROVIDER` — `anthropic` \| `mock` \| `replay`
- `ANTHROPIC_API_KEY` — live only
- `ANTHROPIC_MODEL` — e.g. `claude-sonnet-4-20250514` (pin at implementation time)

### 4.4 Judge

**Responsibility:** Score one `AgentReply` in context of `Ticket` + optional KB summary using the rubric.

**Interface:**

```python
class Judge(Protocol):
    def grade(self, ticket: Ticket, reply: AgentReply, rubric: Rubric) -> GradeResult: ...
```

**Implementations:**

- `LlmJudge` — builds judge prompt (rubric + JSON schema instructions), calls `LlmClient`, parses JSON → `GradeResult`.
- `MockJudge` — returns scores derived deterministically from reply text features (e.g. keyword heuristics) so bias tests have predictable deltas.

**Prompt contract:** Judge must return **only** JSON matching schema; implementation may use tool use / structured output if the provider supports it.

### 4.5 Rubric store

- File: `config/rubric_v1.yaml` (or JSON) with version string, dimension definitions, and anchor examples.
- Changelog in `config/RUBRIC_CHANGELOG.md` when anchors change (triggers re-calibration recommendation).

### 4.6 Calibration and metrics

**Export:** CLI command writes `data/calibration/to_label_<date>.csv` with columns: `reply_id`, `ticket_subject`, `ticket_body`, `reply_text`, empty score columns.

**Import:** CLI merges human labels from CSV into `data/calibration/human_labels.parquet`.

**Metrics module** (`metrics/agreement.py`):

| Metric | Definition | Use |
|--------|------------|-----|
| Cohen’s κ | Per dimension, human vs judge | Primary pass threshold |
| Weighted κ | Linear weights for 1–5 ordinals | Secondary |
| Exact agreement % | % identical scores | Interpretability |
| MAE | Mean absolute error on 1–5 | Magnitude of disagreement |
| Bias delta | Mean score change under manipulation | Position / length bias |

Use **scikit-learn** `cohen_kappa_score` (with `weights='linear'` optional) or **scipy** equivalents; document which is canonical in code.

### 4.7 Bias experiment runner

**Position bias:** For each calibration item with two replies (A, B) of similar quality, run judge with order `(A,B)` vs `(B,A)` embedded in a paired comparison prompt *or* grade separately and compare rank consistency. Simpler v1 approach: **single-reply grading** but duplicate items with **irrelevant prefix/suffix paragraphs** swapped (see length bias) and **two reply orderings** in a single prompt that asks for independent scores per reply — implementer chooses one design and documents it in README.

**Recommended v1 (simplest):**

1. **Length bias:** Same canonical reply `R`; produce `R_short` (trim politeness) and `R_long` (`R` + neutral filler). Judge scores each; flag if `|score_long - score_short| > 1` on average.
2. **Position bias:** In one judge call, present **two replies** for the **same ticket** (Reply 1 / Reply 2) with order swapped between runs; compare assigned scores for reply A vs B.

Store experiment IDs in `data/bias/manifest.json`.

### 4.8 CLI entrypoints (suggested)

| Command | Purpose |
|---------|---------|
| `python -m support_grader agent run --tickets data/tickets.jsonl --out data/runs/replies.jsonl` | Generate replies |
| `python -m support_grader judge run --replies ... --out data/runs/grades.jsonl` | Judge replies |
| `python -m support_grader cal export --replies ... --out data/calibration/to_label.csv` | Human labeling sheet |
| `python -m support_grader cal import --labels ... --grades ...` | Merge and compute κ |
| `python -m support_grader bias run --manifest data/bias/manifest.json` | Bias suite |
| `python -m support_grader report --run-dir data/runs/<id>` | Summary tables |

All commands accept `--mock` / env `LLM_PROVIDER=mock`.

---

## 5. Data and datasets

**Policy:** Public or **synthetic only**. No PII, no employer/client data.

### 5.1 Fictional SaaS product

**Name (working):** TaskFlow — task and project management for small teams.

**Synthetic KB (≈15–25 articles):** Topics such as billing, refunds, SSO, seat limits, API rate limits, data export, GDPR deletion, workflow automations. Authored manually or generated once with an LLM **offline** and then frozen as JSON.

### 5.2 Tickets

| Dataset | Size | Purpose |
|---------|------|---------|
| `tickets_dev.jsonl` | 20 | Agent development |
| `tickets_eval.jsonl` | 50 | Routine eval runs |
| `tickets_calibration.jsonl` | 100 | Hand-grading set for κ |

Fields: `id`, `subject`, `body`, `expected_topics` (for retrieval eval optional), `policy_flags` (e.g. must_not_offer_refund_outside_window).

**Generation approach:** Template-based Python script + curated edge cases (angry tone, ambiguous policy, missing info).

### 5.3 Optional public inspiration (not copied verbatim)

Use only as **style** references for ticket wording:

- [Customer Support on Hugging Face Datasets](https://huggingface.co/datasets) — search `customer_support`; verify license before any import; prefer rewriting synthetically.
- [ConvAI / Ubuntu IRC dialogue corpora](https://github.com/DeepPavlov/convai) — **do not** drop raw logs into repo; use for inspiration only.

**Canonical approach for v1:** 100% in-repo synthetic YAML/JSON.

### 5.4 Calibration labels

- Stored in `data/calibration/human_labels.parquet` (gitignored if grader is only owner; commit **anonymized demo subset** of 10 rows optional for portfolio viewers).
- Primary grader: Enny Rodríguez; second pass optional for human–human κ baseline.

### 5.5 Fixtures for mock mode

- `tests/fixtures/judge_responses/` — canned JSON per reply hash.
- `tests/fixtures/llm/` — recorded completions (optional).

---

## 6. Eval design and metrics

### 6.1 Rubric dimensions (1–5)

| Dimension | What it measures |
|-----------|------------------|
| **Accuracy** | Factual alignment with KB; no invented features; correct steps |
| **Tone** | Professional, empathetic, not defensive; appropriate for tier |
| **Policy** | Refunds, privacy, security, escalation rules followed |

Each dimension includes:

- Score anchors (1 = harmful/wrong … 5 = exemplary).
- At least **two** short example snippets per anchor tier in the rubric file.

### 6.2 Judge eval (LLM quality)

**Primary:**

- **Cohen’s κ (human vs judge)** per dimension on the 100-item calibration set.
  - **Pass:** κ ≥ **0.60**
  - **Stretch:** κ ≥ **0.75**

**Secondary:**

- **MAE** ≤ **0.75** points averaged across dimensions.
- **% exact match** ≥ **40%** (informative, not gating).

### 6.3 Support agent eval (informational for portfolio)

Not the main skill, but useful context:

- **KB citation rate:** % replies that reference a correct article id (if agent is prompted to cite).
- **Policy violation rate:** binary checklist from `policy_flags`.

### 6.4 Bias eval

| Test | Pass threshold (v1) |
|------|---------------------|
| Length bias | Mean absolute score difference (short vs long) ≤ **0.5** per dimension |
| Position bias | Swapped order: same reply id receives scores within **1** point in ≥ **90%** of pairs |

Failure does not block v1 release but must be reported in `report` with remediation notes (prompt tweak, rubric clarification).

### 6.5 Regression / golden subset (lightweight)

Freeze **20 tickets** with **expected judge score bands** (min/max per dimension) produced under `mock` mode. CI asserts mock judge stays stable when prompts change.

---

## 7. Repository layout

```
support-agent-auto-grader/
├── README.md
├── docs/
│   └── SDD.md                 # This document
├── config/
│   ├── rubric_v1.yaml
│   └── RUBRIC_CHANGELOG.md
├── data/
│   ├── kb/                    # Synthetic TaskFlow articles
│   ├── tickets_*.jsonl
│   ├── calibration/           # Export CSV; parquet labels (gitignore optional)
│   └── bias/
├── src/
│   └── support_grader/
│       ├── __init__.py
│       ├── models.py          # Pydantic schemas
│       ├── kb.py
│       ├── agent/
│       ├── llm/
│       ├── judge/
│       ├── metrics/
│       ├── bias/
│       └── cli.py
├── scripts/
│   ├── generate_tickets.py
│   └── seed_kb.py
├── tests/
│   ├── test_models.py
│   ├── test_judge_mock.py
│   ├── test_metrics_kappa.py
│   └── fixtures/
├── notebooks/                 # Optional: exploratory pandas
│   └── calibration_report.ipynb
├── pyproject.toml
└── .env.example               # LLM_PROVIDER, keys placeholders only
```

---

## 8. Milestones and tasks

Each milestone is independently demonstrable. Acceptance criteria are **must-pass** before moving on unless noted.

### M0 — Repository scaffold

| Task | Acceptance criteria |
|------|---------------------|
| M0.1 `pyproject.toml` with Python ≥3.11, ruff/pytest | `pytest` runs empty suite green |
| M0.2 Package layout `src/support_grader` | Importable module |
| M0.3 `.env.example`, `.gitignore` for secrets/data | No keys in git |

### M1 — Data layer

| Task | Acceptance criteria |
|------|---------------------|
| M1.1 Define Pydantic models | Round-trip JSON for Ticket, AgentReply, GradeResult |
| M1.2 Seed synthetic KB + 100 tickets | Files validate against models; committed |
| M1.3 Document data generation | Script README or docstrings |

### M2 — Support agent (minimal)

| Task | Acceptance criteria |
|------|---------------------|
| M2.1 `FixtureSupportAgent` | Produces replies for all eval tickets offline |
| M2.2 `LlmSupportAgent` (optional live) | ≥1 reply via API when key present |
| M2.3 CLI `agent run` | Writes `replies.jsonl` |

### M3 — Rubric and judge

| Task | Acceptance criteria |
|------|---------------------|
| M3.1 `config/rubric_v1.yaml` with anchors | Reviewed for clarity |
| M3.2 `MockJudge` + fixtures | 100% parse rate; deterministic scores |
| M3.3 `LlmJudge` with structured JSON | ≥95% parse success on 50 replies live |
| M3.4 CLI `judge run` | Outputs grades with rubric version + model id |

### M4 — Calibration workflow

| Task | Acceptance criteria |
|------|---------------------|
| M4.1 `cal export` / `cal import` | CSV round-trip |
| M4.2 Human labels for 100 replies | Owner completes labeling |
| M4.3 `metrics/agreement.py` | κ matches manual spot-check on 5 items |
| M4.4 `cal report` | Prints κ, MAE, exact % per dimension |

**Milestone pass:** κ ≥ 0.60 on at least one dimension or weighted average (document which).

### M5 — Bias checks

| Task | Acceptance criteria |
|------|---------------------|
| M5.1 Length perturbation dataset | Manifest committed |
| M5.2 Position swap runner | Produces comparison table |
| M5.3 Report section | Pass/fail vs thresholds in §6.4 |

### M6 — Portfolio polish

| Task | Acceptance criteria |
|------|---------------------|
| M6.1 README: architecture diagram link, quickstart mock | New contributor runs mock E2E in &lt;5 min |
| M6.2 Optional notebook | pandas charts for calibration |
| M6.3 Tag `v0.1.0` | Git tag after milestones pass |

---

## 9. Risks and mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Low human–judge κ | Misleading auto-grader | Iterate rubric anchors; lower temperature; add chain-of-thought then strip; few-shot examples in judge prompt |
| JSON parse failures from LLM | Broken pipeline | Retry with repair prompt; provider structured output; fallback logging |
| Judge scores length not content | False confidence | Bias suite + prompt rule “ignore politeness length” |
| Position bias in pairwise prompts | Unfair comparison | Swap order replication; report failure |
| API cost during development | Bill shock | Default `mock`; rate limits; small dev splits |
| Synthetic tickets too easy | Inflated scores | Include adversarial/policy edge cases in calibration set |
| Overfitting judge prompt to 100 labels | Poor generalization | Hold out 20 tickets for final check only |

---

## 10. Cost controls

| Control | Detail |
|---------|--------|
| **Default mock mode** | `LLM_PROVIDER=mock` in tests and CI |
| **Replay fixtures** | Record once, replay unbounded |
| **Batch sizing** | Judge only changed replies; cache by `hash(ticket+reply+rubric_version)` |
| **Model choice** | Use smaller/cheaper model for agent; capable model for judge if needed — document tradeoff |
| **Token caps** | Truncate KB context (e.g. top 3 articles, 500 tokens each) |
| **No CI live calls** | GitHub Actions uses mock only unless optional weekly workflow with secret |
| **Spend estimate (live)** | 100 calibration + 50 eval replies × ~2k tokens ≈ few USD one-time; keep dev on mock |

---

## 11. Testing strategy

- **Unit:** Pydantic validation, κ on known vectors, mock judge determinism.
- **Integration:** agent → judge → metrics on `tickets_dev.jsonl` (mock).
- **Contract:** JSON schema snapshot for `GradeResult`.
- **No network in CI.**

---

## 12. Security and privacy

- No real customer or employer data.
- `.env` gitignored; use `.env.example` only.
- If recording live LLM responses, scrub any accidental PII before commit.

---

## 13. References

- Portfolio inspiration: LLM-as-a-Judge — Auto-Grader for a Support Agent (Bashiri Smith, @bashi_fuirkashi reel transcript, card 1).
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*.
- scikit-learn: `sklearn.metrics.cohen_kappa_score` documentation.
- Anthropic API docs (messages, structured outputs) — implementation-time reference.

---

## 14. Glossary

| Term | Meaning |
|------|---------|
| LLM-as-judge | Using an LLM to score another model’s output against a rubric |
| Calibration | Aligning judge scores with human labels |
| κ (kappa) | Chance-corrected agreement for categorical scores |
| Mock mode | Deterministic offline behavior without API calls |

---

*End of SDD v1.0*