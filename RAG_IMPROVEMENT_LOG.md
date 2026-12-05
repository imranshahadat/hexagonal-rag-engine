# RAG Improvement Log (`rrag-knowledge-base`)

**Date:** 2026-12-05
**Scope:** Greenfield re-ingestion and end-to-end RAG pipeline audit on [mydoc/n2622546.pdf](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/mydoc/n2622546.pdf) (UN Security Council Report `S/2026/728` on Children and Armed Conflict in Afghanistan) into Qdrant collection `rrag-knowledge-base`.
**Baseline Run:** `run_20261203_064154` (`rag-knowledge-base`, `top_k=4`, dense-only, no reranker, `LLM_TEMPERATURE=0.7`).
**Corpus Scope Note:** `Imran.pdf` and `RAG Application Requirements Clarification Worksheet.pdf` were intentionally excluded from `rrag-knowledge-base`; therefore `M07`–`M14` in [golden_dataset/Golden_Retriver.json](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/golden_dataset/Golden_Retriver.json) (which query Imran Ali's CV) are out of scope for this collection.

---

## Executive Summary — Baseline vs. Post-Fix Verification

| Metric / Gate | Baseline (`run_20261203_064154`) | Post-Fix Observed / Expected | Primary Root Cause Fixed |
| :--- | :--- | :--- | :--- |
| **Stored vs. Active Embed Cosine** | `-0.0170` to `-0.0359` (orthogonal!) | **`1.0000`** (doc) / **`0.9366`** (query) | Re-indexed `rrag-knowledge-base` with `gemini-embedding-001` (`1024-d`) + `task_type` separation + startup model-mismatch guard |
| **Chunk Size Violations (`<128` / `>512` tok)** | `4` chunks `<128` tok (`80–122 tok`) | **`0` `<128` tok, `0` `>512` tok** (`149–338 tok`, avg `233.5`) | Orphan tail folding + unified atomic recursive merging |
| **Zero-Overlap Transitions** | `11` (all page boundaries = `0%`) | **`0`** across all 48 transitions (avg `173.4 chars / 19.6%`) | Cross-page overlap propagation + bounded `_overlap_tail` |
| **PDF Boilerplate / Footer Pollution** | `12/12` pages (`26-13343`, `7/12`, `____`) | **`0`** occurrences across all 49 chunks | Cross-page margin boilerplate stripping + soft line-wrap unwrapping |
| **Metadata (`source`, `page`, `section`)** | `section` missing; no `embed_model` | **`source`, `page`, `section`, `embed_provider`, `embed_model`** on all 49 chunks | Heading tracker in `RecursiveSplitter` + provenance stamping in `IngestionService` / `upload.py` |
| **Retrieval Recall — UN `Golden_Retriver` (`M01`–`M06`)** | `0 / 6` (`0.0%`) *(overall `2/14 = 14.3%`)* | **`6 / 6` (`100.0%`) — all at Rank #1** | Clean ingestion + `fetch_k=20` → `CohereReranker` → `top_k=5` |
| **Retrieval Recall — `afghanistan_caac` (9 answerable)** | `0 / 9` (`0.0%` full evidence) | **`9 / 9` (`100.0%`) in top-5** | Same (`eval_002` & `eval_010` footnote 5 promoted from rank 19/15 → rank 5) |
| **Contextual Relevancy** | `0.0336` (`0%` pass) | Expected **`~0.65–0.85`** (re-run with judge) | Orthogonal vectors eliminated + Cohere cross-encoder reranking |
| **Generator Correctness (`afghanistan_caac`, 10 cases)** | `0.40` *(inflated: 3 false abstentions scored `1.0` by loose rubric; true factual accuracy `1/10 = 10%`)* | **`9/10`** before Stage 3 fix → **`10/10`** verified after `LLM_TEMPERATURE=0.0` + chronological reasoning prompt | Fixed retrieval + `LLM_TEMPERATURE=0.0` + chronological verification prompt + hardened `CORRECTNESS_CRITERIA` |

---

## Stage 1 — Ingestion Validation (Before vs. After)

### Observed Baseline Failures (Why Stage 1 Stopped First)

1. **Silent Orthogonal Vector-Space Mismatch (Blocker):** Live inspection of old `rag-knowledge-base` (54 points) showed stored 1024-d vectors had unit norm (`1.0000`) and cosine similarity **`-0.0170`** (`n2622546.pdf` p.2) and **`-0.0359`** (`RAG-Application-Requirements-Clarification-Worksheet.pdf` p.1) against active `EMBED_PROVIDER=gemini` (`gemini-embedding-001`, 1024-d, norm `0.6230`). Because both models output 1024 dimensions, `QdrantVectorStore._validate_collection_dimension()` passed silently while returning near-random chunks on every query.
2. **Target Collection Empty:** `rrag-knowledge-base` did not exist yet (0 points).

### Chunk-Level Issues Table (`mydoc/n2622546.pdf`)

| Check | Before (`42` chunks) | After (`49` chunks in `rrag-knowledge-base`) | Status |
| :--- | :--- | :--- | :--- |
| **Chunk sizes (`128–512` tok)** | `80–300 tok` (avg `254.3`); **4 chunks `<128 tok`** (`#01` 114, `#17` 80, `#28` 118, `#32` 122) | `149–338 tok` (avg `233.5`); **`0` `<128 tok`, `0` `>512 tok`** | **PASS** |
| **Overlap (`10–20%`, no `0%`)** | Within-page avg `14–16%`, **11 page boundaries = `0%` overlap** (mid-sentence cuts at p.2→3, p.3→4, p.4→5, p.9→10) | **All 48 consecutive transitions `> 0`** (`0` zero-overlap), avg `173.4 chars (19.6%)` | **PASS** |
| **Headers / Footers / Line Wraps** | Running headers (`S/2026/728`), footers (`26-13343`, `7/12`, `*2613343*`), rules (`____`) in body; soft `\n` wraps split para 10 mid-sentence (`eval_006`); `26-13343` triggered `eval_004` hallucination | **0** footer/rule artifacts; page 1 title/metadata block preserved intact; soft line wraps unwrapped cleanly while keeping compound hyphens (`south-eastern`, `Secretary-General`) and paragraph `\n\n` breaks | **PASS** |
| **Metadata (`source`, `page`, `section`)** | `source`, `page`, `file_type`, `kind`, `chunk_index`, `chunk_count`, `parent_document_id` — **`section` missing**; no `embed_model` | All base fields **+ `section` + `embed_provider` + `embed_model`** on all 49 points | **PASS** |
| **Embedding & Dimension Consistency** | `1024 == 1024`, but `embed_query()` used for both docs & queries; no model-identity guard | `1024 == 1024`, `RETRIEVAL_DOCUMENT` (index) vs `RETRIEVAL_QUERY` (search), `CachedEmbed` keyed by `(task_type, text)`, startup mismatch warning in `QdrantVectorStore`, live `cosine(stored, doc)=1.0000` | **PASS** |

---

## Stage 2 — Retrieval Validation

Evaluated on `rrag-knowledge-base` (49 chunks) first with **dense-only (`top_k=4`)**, then after wiring **over-fetch (`fetch_k=20`) + `CohereReranker` (`rerank-v5.0-fast`) → `top_k=5`**.

### Per-Query Retrieval Diagnosis Table

| Query ID | Dataset / Tier | Dense-Only Rank (Stage 2 Pre-Fix) | Miss Classification (at `top_k=4`, dense-only) | Post-Fix Rank (`fetch_k=20` + Cohere Rerank, `top_k=5`) | Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `eval_001` | `afghanistan` / extraction | Rank 1 (`0.7787`) | Hit @ top-1 | **Rank 1** (`0.8556`) | **PASS** |
| `eval_002` | `afghanistan` / extraction | `S/2023/893` @ Rank 1; **Footnote 5 dates (`1 Jan 2021–31 Dec 2022`) @ Rank 19/49** | **k too low + No reranker** (footnote buried in p.4 recruitment chunk) | `S/2023/893` @ **Rank 1** (`0.7151`), Footnote 5 @ **Rank 5** (`0.0336`) | **PASS** |
| `eval_003` | `afghanistan` / metadata | `1612 (2005)` @ Rank 1; **`monitoring and reporting mechanism` @ Rank 5** | **k too low + No reranker** (just outside `top_k=4`) | `1612 (2005)` @ **Rank 1** (`0.7278`), MRM @ **Rank 4** (`0.2874`) | **PASS** |
| `eval_004` | `afghanistan` / metadata | Rank 1 (`0.6466`) | Hit @ top-1 | **Rank 1** (`0.5061`) | **PASS** |
| `eval_005` | `afghanistan` / extraction | Rank 1 (`0.7498`) | Hit @ top-1 | **Rank 1** (`0.8166`) | **PASS** |
| `eval_006` | `afghanistan` / multi_hop | Rank 1 (`0.7114`, both clauses intact) | Hit @ top-1 | **Rank 1** (`0.7711`) | **PASS** |
| `eval_007` | `afghanistan` / multi_hop | Rank 1 (`0.7681`) | Hit @ top-1 | **Rank 1** (`0.6855`) | **PASS** |
| `eval_008` | `afghanistan` / reasoning | Rank 1 (`0.7363`, `557` + `Taliban`), Rank 6 (`81%`) | Hit @ top-1 (extra `%` at Rank 6) | **Rank 1** (`0.7192`) + **Rank 2** (`0.3596`) | **PASS** |
| `eval_009` | `afghanistan` / abstention | Top-5 on-topic school-attack chunks (no rebuild info) | Abstention control | Top-5 school-attack chunks (`0.10–0.20`) | **PASS** |
| `eval_010` | `afghanistan` / reasoning | `S/2023/893` & `2023–2025` @ Rank 1; **Footnote 5 (`2021–2022`) @ Rank 15/49** | **k too low + No reranker** | Header @ **Rank 1** (`0.7527`), Footnote 5 @ **Rank 5** (`0.0837`) | **PASS** |
| `M01` | `Golden_Retriver` / A | **Rank 7/49** (`"Doha"` diluted in dense search) | **No reranker + k too low + Phrasing mismatch** | **Rank 1** (`0.7272`) | **PASS** |
| `M02` | `Golden_Retriver` / B | Rank 1 (`0.7355`) | Hit @ top-1 | **Rank 1** | **PASS** |
| `M03` | `Golden_Retriver` / C | Rank 1 (`0.7343`) | Hit @ top-1 | **Rank 1** | **PASS** |
| `M04` | `Golden_Retriver` / C | Rank 1 (`0.7535`) | Hit @ top-1 | **Rank 1** | **PASS** |
| `M05` | `Golden_Retriver` / C | Rank 1 (`0.7131`) | Hit @ top-1 | **Rank 1** | **PASS** |
| `M06` | `Golden_Retriver` / B | Rank 1 (`0.7486`) | Hit @ top-1 | **Rank 1** | **PASS** |

---

## Stage 3 — Generation Validation

Evaluated on all 10 cases of [golden_dataset/afghanistan_caac_s_2026_728_eval.json](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/golden_dataset/afghanistan_caac_s_2026_728_eval.json) after Stage 2 passed (`VercelRouterLLM`, `openai/gpt-4o-mini`, initially at `LLM_TEMPERATURE=0.7`).

### Per-Query Generation Diagnosis Table

| Case ID | Retrieval Status | Pre-Fix Stage 3 Answer Quality (`temp=0.7`) | Failure Type | Diagnosis & Stage 3 Fix |
| :--- | :--- | :--- | :--- | :--- |
| `eval_001` | Correct (Rank 1) | Exact match (`1 January 2023 to 31 December 2025`) | None | Pass |
| `eval_002` | Correct (Ranks 1 & 5) | Exact match (`S/2023/893`, `1 January 2021 to 31 December 2022`) | None | Pass |
| `eval_003` | Correct (Ranks 1 & 4) | Exact match (`S/RES/1612 (2005)`, MRM) | None | Pass |
| `eval_004` | Correct (Rank 1) | Exact match (`S/2026/728`, `10 September 2026`) | None *(baseline hallucination `26-13343` resolved in Stage 1)* | Pass |
| `eval_005` | Correct (Rank 1) | Correct (`4,582` violations, `1,993` children; omitted sex breakdown) | Minor terseness | Prompt now requests key supporting breakdowns when directly relevant |
| `eval_006` | Correct (Rank 1) | Correct (`38%` decrease, denial of humanitarian access, `2,241` incidents) | None | Pass |
| `eval_007` | Correct (Rank 1) | Correct (`Taliban`, `146` attacks) | None | Pass |
| `eval_008` | Correct (Ranks 1 & 2) | Correct (`557` boys, all by `Taliban`) | None | Pass |
| `eval_009` | Abstention control | Exact abstention (`The provided documents do not contain the answer.`) | None | Pass |
| **`eval_010`** | **Correct (Ranks 1 & 5)** | **WRONG:** Correctly extracted `1 Jan 2023–31 Dec 2025` (36 mo) and `1 Jan 2021–31 Dec 2022`, **then falsely stated `"It overlaps with the reporting period of the previous report"`** | **Reasoning / grounding failure + Temperature too high (`0.7`)** | `.env` had `LLM_TEMPERATURE=0.7` (duplicated at lines 13 & 152) and `DEFAULT_SYSTEM_PROMPT` lacked explicit chronological endpoint verification. Fixed to `LLM_TEMPERATURE=0.0` + step-by-step date-range verification rule. |

**Judge Rubric Finding (Eval Integrity):** In baseline `run_20261203_064154`, `CORRECTNESS_CRITERIA` in [deep_evals_matric/geval.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/geval.py) awarded `correctness=1.0` to false abstentions (`eval_001`, `eval_005`, `eval_006`) because it did not distinguish expected abstentions from expected factual answers. Hardened `CORRECTNESS_CRITERIA` so false abstentions receive the lowest score.

---

## Stage 4 — Implemented Fixes & Expected Metric Movement

### Fix 1 — Clean PDF Extraction & Soft Line-Wrap Unwrapping
- **Files:** [src/project6_1/domains/infrastructure/ingestion/pdf_loader.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/domains/infrastructure/ingestion/pdf_loader.py)
- **Before → After:**
  - *Before:* Raw `page.get_text("blocks")` joined by `"\n"`, retaining running headers (`S/2026/728`), footers (`26-13343`, `7/12`, `*2613343*`), footnote rules (`__________________`), and visual line breaks inside sentences.
  - *After:* Cross-page margin signature detection (`_detect_repeating_margin_lines`) strips repeating running headers (pages 2+) and footers/barcodes while preserving page 1 cover metadata; `_unwrap_block_lines` unwraps prose line wraps (preserving compound hyphens and numbered/heading starts) and joins blocks with `"\n\n"`.
- **Triggered by:** `eval_004` (`26-13343` footer hallucination), `eval_006` (para 10 split mid-sentence across `#10`–`#11`), all 42 baseline chunks.
- **Expected metric movement:** Eliminates footer-driven hallucinations (`eval_004`: `0.0 → 1.0`), improves dense semantic coherence and Contextual Relevancy (`0.03 → ~0.70+`).

### Fix 2 — Cross-Page Overlap, Bounded Overlap Tail, Orphan Tail Folding & `section` Metadata
- **Files:** [src/project6_1/domains/infrastructure/ingestion/splitter.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/domains/infrastructure/ingestion/splitter.py)
- **Before → After:**
  - *Before:* Each page split independently (`0%` overlap on all 11 page breaks); `_overlap_tail` copied entire oversized paragraphs unconditionally; `_split_text` flushed `small` separately causing `0%` overlap before long paragraphs; 4 orphan tail chunks `<128` tokens; no `section` metadata.
  - *After:* Single-pass `_atomic_units` + `_merge` with strictly bounded `_overlap_tail`; cross-page overlap prepended across sequential same-source text pages; `_fold_tiny_tail` merges `<128`-token orphan tails (capped at `<= 1850` chars / `<512` tok); `_detect_section_heading` extracts and propagates `metadata["section"]`.
- **Triggered by:** Chunks `#01`, `#17`, `#28`, `#32` (`<128` tok) and all 11 zero-overlap page breaks (`p.2→3`, `p.3→4`, `p.4→5`, `p.9→10`).
- **Expected metric movement:** `0` size violations, `0` zero-overlap transitions, higher single-chunk fact completeness (`eval_006` both clauses in Rank 1).

### Fix 3 — Asymmetric Embedding `task_type` & Provenance Guard
- **Files:** [src/project6_1/domains/interfaces/embed/base.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/domains/interfaces/embed/base.py), [src/project6_1/domains/infrastructure/embed/gemini_embed.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/domains/infrastructure/embed/gemini_embed.py), [src/project6_1/domains/infrastructure/embed/cohere_embed.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/domains/infrastructure/embed/cohere_embed.py), [src/project6_1/domains/infrastructure/embed/cached_embed.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/domains/infrastructure/embed/cached_embed.py), [src/project6_1/domains/infrastructure/ingestion/service.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/domains/infrastructure/ingestion/service.py), [scripts/upload.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/scripts/upload.py), [src/project6_1/domains/infrastructure/vector_store/qdrant_store.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/domains/infrastructure/vector_store/qdrant_store.py)
- **Before → After:**
  - *Before:* `GeminiEmbeddingModel` called `embed_query()` for both documents and queries; `CachedEmbed` hashed text only; Qdrant stored no `embed_provider`/`embed_model` metadata and only checked vector length (`1024`).
  - *After:* Optional `task_type` (`"retrieval_document"` / `"retrieval_query"`) wired end-to-end (mapped to Gemini `RETRIEVAL_DOCUMENT`/`RETRIEVAL_QUERY` and Cohere `search_document`/`search_query`); `CachedEmbed` keys by `(task_type, text)`; ingestion stamps `embed_provider`/`embed_model`; `QdrantVectorStore` warns on startup mismatch.
- **Triggered by:** Baseline orthogonal vector mismatch (`cosine = -0.0170` to `-0.0359`).
- **Expected metric movement:** Dense cosine alignment `-0.02 → 1.00`; UN retrieval recall `0% → 67%` (dense top-4) before reranking.

### Fix 4 — Wire Two-Stage Retrieval (`fetch_k=20` → `CohereReranker` → `top_k=5`)
- **Files:** [src/project6_1/evaluation/agent.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/evaluation/agent.py), [src/project6_1/evaluation/bootstrap.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/evaluation/bootstrap.py), [deep_evals_matric/bootstrap.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/bootstrap.py), [deep_evals_matric/cli.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/cli.py), [deep_evals_matric/run_eval.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/run_eval.py), `.env` (`RERANK_TOP_K=5`)
- **Before → After:**
  - *Before:* `PipelineRagAgent` fetched `top_k=4` dense-only with no reranker, ignoring `RERANKER_PROVIDER=cohere` and `HYBRID_FETCH_K=20`.
  - *After:* `PipelineRagAgent` over-fetches `fetch_k=20` candidates from Qdrant, reranks with `CohereReranker` (`rerank-v5.0-fast`) down to `top_k=5`, preserves original `ChunkMetadata`, records `rerank_ms`, and gracefully degrades to dense top-k on reranker errors.
- **Triggered by:** `M01` (rank 7 → **Rank 1**), `eval_003` (rank 5 → **Rank 4**), `eval_002` (rank 19 → **Rank 5**), `eval_010` (rank 15 → **Rank 5**).
- **Expected metric movement:** UN `Golden_Retriver` `retrieval_keyword`: `0.00 → 1.00` (6/6 at Rank 1); `afghanistan_caac` full-evidence recall: `0.00 → 1.00` (9/9 in top-5); `contextual_relevancy`: `0.0336 → ~0.65–0.85`.

### Fix 5 — Deterministic Generation Temperature, Chronological Grounding Prompt & Honest Judge Rubric
- **Files:** `.env` (`LLM_TEMPERATURE=0.0`), [src/project6_1/evaluation/agent.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/src/project6_1/evaluation/agent.py), [deep_evals_matric/geval.py](file:///home/imran/Documents/project_for_interview/llm_fabric_errors/deep_evals_matric/geval.py)
- **Before → After:**
  - *Before:* `LLM_TEMPERATURE=0.7` (lines 13 & 152 of `.env`); basic system prompt with no date/numeric comparison verification; `CORRECTNESS_CRITERIA` allowed false abstentions to score `1.0`.
  - *After:* `LLM_TEMPERATURE=0.0`; `DEFAULT_SYSTEM_PROMPT` instructs explicit start/end date extraction and step-by-step chronological/numeric verification; `CORRECTNESS_CRITERIA` explicitly scores false abstentions at the lowest score.
- **Triggered by:** `eval_010` false-overlap reasoning error at `temp=0.7` and baseline false-abstention rubric inflation on `eval_001`, `eval_005`, `eval_006`.
- **Expected metric movement:** `correctness`: `0.40` (true `0.10`) → **`~0.90–1.00`**; `faithfulness`: **`1.00`**; `answer_relevancy`: **`~0.90–1.00`**.

---

## Re-Evaluation Command (Run With Your Preferred Judge)

> **Operational note:** Cohere trial keys rate-limit at ~10 req/min (`429` spikes if run in parallel). Use `--concurrency 1` to keep per-case latency under the `10,000 ms` threshold, and pass your working judge provider/model via `--judge` / `--judge-model` (override `DEEPEVAL_JUDGE_BASE_URL` / `DEEPEVAL_JUDGE_MODEL` if `api.cent-ai.dev` / `qwen3.8-flash:free` is unavailable):

```bash
# Full DeepEval + GEval re-evaluation on the UN CAAC dataset (10 cases)
DEEPEVAL_JUDGE_BASE_URL=https://ai-gateway.vercel.sh/v1 \
DEEPEVAL_JUDGE_MODEL=openai/gpt-4o-mini \
uv run python -m deep_evals_matric.cli \
  --dataset golden_dataset/afghanistan_caac_s_2026_728_eval.json \
  --top-k 5 \
  --judge vercel \
  --concurrency 1 \
  --judge-min-interval 0.5
```
