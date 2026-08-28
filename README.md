# Incremental Knowledge Base System

An automated, incremental knowledge-management pipeline for Databricks. It watches your
documentation sources (OneNote, email, Excel/YAML/SQL/DOCX files), figures out **what
changed**, uses an LLM + Databricks Vector Search to decide **where that change belongs**
in an existing knowledge base, formats it, and stages it in a **draft** table for a human
to approve before it ever goes live.

> People write docs in OneNote → Power Automate captures them → this pipeline diffs the
> changes, routes them to the right chapter/section, and formats them → a reviewer
> approves in a Databricks App → the live KB and its Vector Search index update.

---

## Key features

- **Incremental by design** — compares dated snapshots and only processes paragraph-level
  diffs, not whole documents.
- **Multi-source ingestion** — OneNote deltas, emails, Excel/CSV, YAML metric definitions,
  SQL files and notebooks, and DOCX, each with a type-specific chunker.
- **Semantic routing** — a two-level (chapter + section) Vector Search index decides
  between `MODIFY`, `NEW_SECTION`, and `NEW_CHAPTER` from similarity scores.
- **Human-in-the-loop** — nothing is written to the live table automatically. A Databricks
  App shows live-vs-draft side by side with MD5 row-hash diff highlighting and
  approve/reject controls.
- **Fully traceable** — every draft row carries its `pipeline_run_id` and source
  `chunk_ids`; every run is logged to MLflow with parent/child runs and artifacts.
- **Multi-KB from one codebase** — all tables, volume paths, endpoints, and thresholds
  come from a single `kb_registry.json` entry per KB.

---

## Architecture

```
        KNOWLEDGE SOURCES
  OneNote (Power Automate) | Emails | Excel / YAML / SQL | DOCX
                         |
                         v
  STEP 0  Content Extraction  (Incremental_Content_Extraction)
    - Compare OneNote page snapshots between FROM and TO dates
    - Paragraph-level diffing (capture only what changed)
    - Emails: direct fetch for the date range, hash-based dedup
    -> delta CSV in the Output volume
                         |
                         v
  STEP 1  Chunking  (Incremental_KB_Step1_Chunking)
    - Read delta CSV + auto-discover files in the Inputs volume
    - Route each source to a type-specific chunker
    -> step1_chunks.parquet  (logged to MLflow)
                         |
                         v
  STEP 2  Classification & Bucketing  (Incremental_KB_Step2_Bucketing)
    - LLM assigns topic + sub-topics to each chunk
    - Build an enriched query (topics + keywords + summary)
    - Query the Vector Search index for the best matching KB entry
    - Assign an action from the similarity score:
        score > 0.7    -> MODIFY        (update an existing section)
        score 0.6-0.7  -> NEW_SECTION   (add a section to an existing chapter)
        score < 0.6    -> NEW_CHAPTER   (create a new chapter)
    -> step2_bucketed.parquet  (logged to MLflow)
                         |
                         v
  STEP 3  Format & Update Draft  (Incremental_KB_Step3_Update)
    - Group chunks by action + target section
    - LLM formats content by type (business rules / technical / process / reference)
    - MODIFY merges into existing text; NEW_SECTION / NEW_CHAPTER generate structure
    - Write to the DRAFT table only
    -> kb_sections_draft  (rows tagged with action_type)
                         |
                         v
  setup_row_hash  -> MD5(level || chapter || section || content) on live + draft
                         |
                         v
  REVIEW & APPROVE  (Databricks App)
    - Side-by-side LIVE vs DRAFT, changed rows highlighted by hash mismatch
    - Approve -> promote rows to the live table + re-sync Vector Search index
    - Reject  -> discard the draft rows
```

---

## Repository layout

```
INCREMENTAL_KNOWLEDGE/
├── config.py                                  # Reads kb_registry.json, exposes all vars (%run ./config)
├── Incremental_Content_Extraction.py          # Step 0: OneNote / email delta extraction
├── Incremental_KB_Step1_Chunking.py           # Step 1: read + chunk all sources
├── Incremental_KB_Step2_Bucketing.py          # Step 2: LLM classify + Vector Search match
├── Incremental_KB_Step3_Update.py             # Step 3: format + write to draft table
├── setup_row_hash - after step 3 update.py    # Post-step: row hashes for the review app
├── Offline Docx Chunker and Ingestion ...py   # Standalone: full DOCX -> Delta table + VS (initial load)
├── KB Table - Chapter-section-content formatter.py   # Utility: raw content -> chapter/section/content
├── chunkers/
│   ├── paragraph_chunker.py                   # OneNote delta + plain text
│   ├── excel_chunker.py                       # Excel / CSV row-wise
│   ├── yaml_chunker.py                        # YAML metric definitions
│   ├── sql_code_chunker.py                    # SQL statements + notebooks
│   └── docx_chunker.py                        # Word document hierarchy
├── README.md                                  # Detailed system guide (start here)
└── README_FULL_SYSTEM_AND_ROADMAP.md          # Full architecture notes + roadmap
```

> The detailed docs live in [`INCREMENTAL_KNOWLEDGE/README.md`](INCREMENTAL_KNOWLEDGE/README.md)
> and [`INCREMENTAL_KNOWLEDGE/README_FULL_SYSTEM_AND_ROADMAP.md`](INCREMENTAL_KNOWLEDGE/README_FULL_SYSTEM_AND_ROADMAP.md).

---

## Tables

| Table                 | Role                                            | Updated by          |
| --------------------- | ----------------------------------------------- | ------------------- |
| `kb_sections`         | **LIVE** — source of truth, queried by users    | Review app (approve)|
| `kb_sections_draft`   | **DRAFT** — pending changes for review           | Step 3 (pipeline)   |
| `kb_vector_search`    | **VS INDEX** — Delta Sync index on the live table| Automatic sync      |

Content is structured as **Chapter → Section → Content**. Key columns include `level`,
`chapter`, `section`, `content`, `topics`, `sub_topics`, `embed_text`, `action_type`
(draft only), `chunk_ids`, `pipeline_run_id`, `row_hash`, and `created_at`.

---

## Configuration

All infrastructure settings live in one file, **`kb_registry.json`** (git-ignored — it
contains catalog, schema, table, and volume details):

```
/Volumes/<catalog>/<schema>/<volume>/<KB>/kb_registry.json
```

Every notebook begins with `%run ./config`, which reads the registry and exposes paths,
table names, thresholds, and the Vector Search / embedding / LLM endpoints. The registry
is an array of `knowledge_bases`; set `KB_ID = "<kb_id>"` before `%run ./config` to select
one.

Defaults: embedding model `databricks-gte-large-en`, routing thresholds
`modify = 0.7` / `new_section = 0.6`.

---

## Running the pipeline

Prerequisites: `kb_registry.json` has the right `from_reference_date` /
`to_reference_date`, the input CSV exists at the configured path, and the Vector Search
endpoint is running.

```
1. Incremental_Content_Extraction     # produce the delta CSV
2. Incremental_KB_Step1_Chunking       # chunk all content
3. Incremental_KB_Step2_Bucketing      # classify + route
4. Incremental_KB_Step3_Update         # format + write draft
5. setup_row_hash                      # compute hashes for the app
6. Open the review app                 # review & approve
```

Between runs, update the `date_range` block in `kb_registry.json`.

Adding a new KB (own tables, VS index, volume paths, LLM settings — same pipeline code) is
a registry entry plus one-time infrastructure and bootstrap; see the step-by-step in
[`INCREMENTAL_KNOWLEDGE/README.md`](INCREMENTAL_KNOWLEDGE/README.md#how-to-add-a-new-knowledge-base).

---

## Status

- [x] Content extraction (OneNote diff + email)
- [x] Step 1 chunking (all file types)
- [x] Step 2 bucketing (LLM + Vector Search)
- [x] Step 3 update (draft table formatting)
- [x] Row-hash computation
- [x] Central config (multi-KB ready)
- [x] Review app (side-by-side diff + approve/reject)
- [ ] Orchestrator notebook (single-click full pipeline)
- [ ] Scheduled job (weekly automated runs)
- [ ] Automated notebook discovery (find & track SQL notebooks without manual placement)
```
