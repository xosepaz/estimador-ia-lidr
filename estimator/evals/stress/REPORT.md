# CAG Stress Test — Report

> Empirical map of where this CAG breaks. Run against a real estimator
> (real `gpt-4o-mini` calls, real synthetic PDFs) on 2026-08-20.

**Run parameters actually used:**

| Setting               | Value                                          |
|-----------------------|-------------------------------------------------|
| Model                 | `gpt-4o-mini` (PRIMARY_MODEL)                    |
| Scenarios             | growing, pivot, contradiction                    |
| Attachment sizes (KB) | 0, 20, 100 (5 and 50 skipped — see note below)   |
| Repeats per cell       | 3 (size 0), 2 (size 20), 1 (size 100)             |
| Latency budget        | 8000 ms (default)                                |
| Cost budget per turn  | $0.02 (default)                                  |
| Total turns observed  | 54 rows in `results.csv` (36 successful, 18 hard failures) |
| Wall-clock to run     | ~21 min, run in 3 sequential foreground chunks   |
| Total spend           | ~$0.09 (real OpenAI cost)                        |

**Methodology note — why not the full 5×3×3 grid.** The original plan was
the full cross-product (5 attachment sizes × 3 scenarios × 3 repeats × 20
turns = 900 calls). Two things changed that:

1. This dev environment cannot sustain an unattended multi-hour background
   process reliably — a first full-scale attempt was silently killed
   partway through. The run was restructured into self-contained
   foreground chunks (start server → run one `(scenario, size)` slice →
   stop server), each bounded to fit the tool's per-call time budget.
2. Given (1), the attachment-size sweep was thinned to 0 / 20 / 100 KB
   (low / medium / near-truncation-cap) instead of the full 5-point
   sweep, and repeats were reduced as size grew (size 100 KB costs ~30s
   of LLM latency per turn). This still clears the ≥50-row floor
   (54 rows) and covers the full range of attachment stress, just with
   less resolution at the 5 KB / 50 KB points.

## 1. Summary table

One row per `(scenario, attachment_size_kb)` cell actually run.

| Scenario       | KB  | n  | errors | P50 ms | P95 ms | Total $ | Drift pass % |
|----------------|----:|---:|-------:|-------:|-------:|--------:|-------------:|
| growing        |   0 |  8 |      3 |   8687 |   9696 |  0.0076 |         100.0 |
| growing        |  20 |  2 |      2 |      — |      — |  0.0000 |            — |
| growing        | 100 |  1 |      1 |      — |      — |  0.0000 |            — |
| pivot          |   0 |  9 |      3 |   8510 |   9845 |  0.0060 |         100.0 |
| pivot          |  20 | 15 |      2 |   9697 |  17797 |  0.0535 |         100.0 |
| pivot          | 100 |  1 |      1 |      — |      — |  0.0000 |            — |
| contradiction  |   0 | 14 |      3 |   6132 |  11008 |  0.0138 |         100.0 |
| contradiction  |  20 |  2 |      2 |      — |      — |  0.0000 |            — |
| contradiction  | 100 |  2 |      1 |  10914 |  10914 |  0.0044 |            — |

**The dominant number in this table is the `errors` column, not the
latency/cost columns.** 18 of 54 rows (33%) are hard failures
(`InstructorRetryException` → HTTP 502), not degraded-but-served
responses. Every scenario × size cell has at least one. `pivot × 20 KB`
is the one cell that survived long enough (n=15, reaching turn 7) to say
anything about the shape of the later curves — most other cells died at
turn 1 or 2.

## 2. Three curves (as tables)

### 2a. Latency vs context size

`tokens_in` (system + history + transcript + extracted attachment text)
bucketed against median latency, pooled across all successful rows.

| `tokens_in` bucket | Median latency (ms) | n  | min–max (ms) |
|--------------------|---------------------:|---:|--------------:|
|      0–999         |                    — |  0 |             — |
|   1000–2999        |                4250  |  7 |    1742–6040  |
|   3000–6999        |                8510  |  9 |    4599–9845  |
|   7000–14999       |               10038  |  7 |   1938–11008  |
|      15000+        |               11646  | 13 |   3866–33241  |

Clean monotonic relationship: latency roughly triples from the smallest
to the largest `tokens_in` bucket. No successful call ever landed under
1000 tokens — the system prompt (scope + output format + detail level +
few-shot examples + `<project_metadata>`) is a hard floor of ~1–2K
tokens before any transcript or history is added.

### 2b. Cost accumulated vs turn index (per scenario, size = 0)

Cumulative `cost_usd` at each successfully-observed turn (repeats
pooled — most repeats died by turn 2–3, so later turns have fewer
samples backing them).

| Scenario       | Turns that ever completed  | Cumulative cost ($) |
|----------------|-----------------------------|---------------------:|
| growing        | 1, 1, 2, 2, 3               |               0.0076 |
| pivot          | 1, 2, 3, 4, 5, 6            |               0.0060 |
| contradiction  | 1, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7 | 0.0138          |

No cell reached anywhere near turn 20 — `contradiction` got the deepest
single trace (to turn 7) before that session also hard-failed. The
planned "cost at turn 20" comparison is **not answerable** with this
data: the pipeline doesn't survive long enough for it to matter.

### 2c. Memory drift pass rate vs turn index

Turn-1 fact (`project_name`, mostly "Nimbus"/"Helios"/"Atlas") checked
against the session snapshot at every later turn that was actually
reached.

| Turn N | Drift pass rate (%) | n  |
|-------:|---------------------:|---:|
|      2 |                 100.0 |  7 |
|      3 |                 100.0 |  5 |
|      4 |                 100.0 |  3 |
|      5 |                 100.0 |  3 |
|      6 |                 100.0 |  3 |
|      7 |                 100.0 |  6 |

**100% pass rate at every depth reached.** In the turns this CAG
actually got to complete, it never forgot the project name — the
LLM-extractor `ProjectMetadata` mechanism and the `<project_metadata>`
system-prompt block work as designed, at least up to turn 7 (the
deepest this run reached before failures cut sessions short).

## 3. Reading: where the CAG starts to break

**Paragraph 1 — the dominant failure mode.** This CAG does not degrade
silently — it fails hard, and it fails *early*. 33% of all turns
(18/54) raised `InstructorRetryException` (502) because `gpt-4o-mini`
could not make `sum(phase.cost_eur)` equal `total_cost_eur` within 6
retries, most often on turn 1 or 2, before memory pressure, history
length, or attachment size ever became relevant. This is reproducible
outside the conversational path too — the same failure appears on the
plain `POST /api/v1/estimate` endpoint given an equally detailed
description. Memory drift, in the turns that *did* complete, was a
non-issue: 100% pass rate through turn 7. So for this system, the
dominant risk is not "forgets the project name at turn 12" — it's
"one in three calls never returns a usable answer at all," and that
risk is present from turn 1.

**Paragraph 2 — what this implies for the RAG decision.** The classic
RAG pitch — "retrieval keeps the prompt small so the model doesn't lose
the thread by turn 15" — doesn't apply to *this* failure mode, because
this CAG never gets deep enough for context-length pressure to be the
bottleneck; it dies from output-schema arithmetic before that. What the
latency curve (2a) does support is a narrower, still-real argument for
RAG/retrieval: `tokens_in` climbing past 15K (the 50–100 KB attachment
regime) triples median latency versus the 1–3K baseline, and every
100 KB-attachment call in this run either hard-failed or took over
10s. If RAG only pulled the 1-2 relevant sections of a 100 KB spec
instead of the whole (truncated-to-60K) document, the attachment-heavy
cells would likely look like the cheap 1-3K bucket instead of the
15K+ one. The harder, more urgent problem this data surfaces — output
schema reliability under Instructor's retry loop — is orthogonal to
CAG vs RAG and needs its own fix regardless of which memory strategy
wins in the live session.

## 4. Four claims to defend

1. My CAG does not degrade gradually with turn count — it fails hard
   (33% of calls, `InstructorRetryException` → 502) before turn depth
   becomes the bottleneck; no session in this run got past turn 7.
2. Cost per turn is not clearly super-linear in this data because no
   scenario survived long enough to show it — the honest finding is
   that "cost at turn 20" is unmeasurable until the schema-reliability
   problem is fixed first.
3. The dominant latency bottleneck is `tokens_in`, specifically the
   extracted-attachment text at 50-100 KB: median latency triples
   (4.25s → 11.6s) from the smallest to the largest token bucket, and
   every 100 KB attachment call took ≥10.9s or hard-failed outright.
4. To improve reliability without touching the CAG's constants, I'd
   attack the `<output_schema>` phase-sum validator first — it's the
   single point responsible for 100% of the observed hard failures,
   and it fails regardless of conversational depth, attachment size, or
   scenario type, i.e. before any of the memory-specific machinery this
   session is supposed to be stress-testing ever gets exercised.

## 5. Reproducibility

```bash
# Rebuild the fixtures (deterministic; same paragraph, same byte counts).
uv run python -m evals.stress.fixtures.build_pdfs

# Real run against a live estimator. This environment cannot hold an
# unattended background run for the full grid reliably — run it in
# bounded (scenario-set, size) chunks instead, e.g.:
uv run uvicorn app.main:app --port 8123 &
uv run python -m evals.stress.run \
    --http http://localhost:8123 \
    --scenarios growing,pivot,contradiction \
    --attachment-sizes 0 \
    --repeats 3 \
    --output /tmp/chunk_size0.csv
# repeat per size, then concatenate the chunk CSVs (keeping one header).

# Quick sanity check.
wc -l evals/stress/results.csv          # ≥ 50 rows + header
head -1 evals/stress/results.csv        # 22-column schema
```

`results.csv` is committed alongside this report (not gitignored) since
it's the exercise's deliverable, not a regeneratable dev artefact.
