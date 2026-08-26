# Incremental Knowledge Base System

## What This System Does

This is an **automated knowledge management pipeline** that keeps an internal Knowledge Base up-to-date by:

1. **Detecting what changed** — comparing snapshots of OneNote pages (and emails) between two dates
2. **Understanding where it belongs** — using AI to classify new content and Vector Search to find the best matching section in the existing KB
3. **Applying changes safely** — writing to a draft table that humans review before anything goes live
4. **Showing the diff visually** — a Databricks App displays before/after comparisons so reviewers can approve or reject changes

> **In short**: People write documentation in OneNote → Power Automate captures it → this pipeline figures out what changed, where it goes, and formats it for the KB → a human reviews it → it goes live.

---

## How Knowledge Flows Through the System

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         KNOWLEDGE SOURCES                                │
│   OneNote Pages (via Power Automate)  │  Emails  │  Excel/YAML/SQL files│
└──────────────────────────┬──────────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  STEP 0: Content Extraction                                              │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │ • Takes two reference dates from config (e.g., June 18 → June 19) │  │
│  │ • For each page: compares state on FROM date vs state on TO date  │  │
│  │ • Extracts paragraph-level diffs (what was added/modified/deleted) │  │
│  │ • Emails: each new email = new content (no diffing needed)        │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│  Output: Delta CSV → /Volumes/.../Output/kb_incremental_output.csv        │
└──────────────────────────┬───────────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  STEP 1: Chunking                                                        │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │ • Reads the delta CSV + auto-discovers files in Inputs volume     │  │
│  │ • Splits content into digestible chunks using type-specific logic:│  │
│  │   - OneNote delta → paragraph chunker                             │  │
│  │   - Excel/CSV → row-wise chunker                                  │  │
│  │   - YAML → per-metric-definition chunker                          │  │
│  │   - SQL → per-statement chunker                                   │  │
│  │ • Each chunk = one atomic piece of knowledge to route             │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│  Output: step1_chunks.parquet (logged to MLflow)                         │
└──────────────────────────┬───────────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  STEP 2: Classification & Bucketing (LLM + Vector Search)                │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │ • LLM classifies each chunk → assigns topic + sub-topics          │  │
│  │ • Builds an "enriched query" combining topics + content summary   │  │
│  │ • Queries Vector Search index to find best matching KB section     │  │
│  │ • Based on similarity score, assigns an ACTION:                   │  │
│  │                                                                    │  │
│  │   Score > 0.7  → MODIFY    (update existing section)              │  │
│  │   Score 0.6–0.7 → NEW_SECTION (add section to existing chapter)   │  │
│  │   Score < 0.6  → NEW_CHAPTER  (create entirely new chapter)       │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│  Output: step2_bucketed.parquet (logged to MLflow)                        │
└──────────────────────────┬───────────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  STEP 3: Format & Update Draft Table                                     │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │ • Groups chunks by their assigned action + target section         │  │
│  │ • LLM formats the content based on type (technical, business      │  │
│  │   rules, process docs, reference material)                        │  │
│  │ • MODIFY: merges new content into existing section text           │  │
│  │ • NEW_SECTION: LLM generates section name + formatted content     │  │
│  │ • NEW_CHAPTER: LLM groups chunks into topics, creates chapter     │  │
│  │   structure with sections                                         │  │
│  │ • Writes everything to the DRAFT table only (never touches live)  │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│  Output: kb_sections_draft table (rows marked with action_type)            │
└──────────────────────────┬───────────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  REVIEW & APPROVE (Databricks App)                                       │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │ • Shows side-by-side comparison: LIVE (current) vs DRAFT (new)    │  │
│  │ • Uses MD5 row hashes to highlight which rows actually changed    │  │
│  │ • Reviewer sees: chapter nav (left) + content preview (right)     │  │
│  │ • Actions: Approve (→ promotes to live) or Reject (→ discard)     │  │
│  │ • On approve: live table updated + Vector Search index re-synced  │  │
│  └────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## How Vector Search Powers the Routing

The core intelligence of this system is in **Step 2 (Bucketing)** — deciding where a piece of new content belongs in the existing KB. This is where Databricks Vector Search plays a critical role.

### The Problem
When new content arrives (e.g., someone updated a OneNote page about "Databricks cluster best practices"), the system needs to decide:
- Does this update an existing section? → **MODIFY**
- Is this a new topic within an existing chapter? → **NEW_SECTION**
- Is this entirely new subject matter? → **NEW_CHAPTER**

### The Solution: Two-Level Semantic Matching

We use a **single Vector Search index** (`kb_vector_search`) that contains both chapter-level and section-level entries. Each row has an `embed_text` column that encodes:

| Level | embed_text contents | Purpose |
|-------|--------------------|---------|
| Chapter | Chapter name + all section names + keywords | Broad topic matching |
| Section | Chapter > Section path + keywords + content preview | Precise section matching |

**Matching flow:**
1. The LLM classifies the chunk and builds an **enriched query** (topics + keywords + content summary)
2. This query is sent to Vector Search → returns top matches with similarity scores
3. The system checks:
   - Best **section-level** match score → determines if we should MODIFY
   - Best **chapter-level** match score → determines if we should add NEW_SECTION
   - If nothing matches well → NEW_CHAPTER

**Why this works:** By embedding topic metadata (not just raw content), the vector search can match new content to the *concept* of a section, even if the wording is very different. A chunk about "scaling cluster costs" will semantically match the existing section "Clusters & Compute" even though those exact words don't appear.

### Embedding Model
- **Model**: `databricks-gte-large-en` (Databricks-hosted)
- **Endpoint**: `vector_search_endpoint_testing`
- **Source column**: `embed_text` (computed per-row, tailored to level)

---

## How the App Shows Changes

The review app (`kb-app-new-version`) provides a human-in-the-loop review interface:

### Change Detection
After Step 3 writes to the draft table, `setup_row_hash` computes:
```
row_hash = MD5(level || chapter || section || content)
```
for both the **live** and **draft** tables. Rows where the hash differs = rows that changed.

### Visual Layout
```
┌──────────────────────────────────────────────────────────┐
│  Chapter Sidebar (left)  │  Content Preview (right)      │
│                          │                               │
│  📖 Our Platform         │  ┌─────────────────────────┐  │
│    ├─ Feature Spaces     │  │  BEFORE (live version)  │  │
│    ├─ Clusters  ← NEW    │  │  ... existing content ...│  │
│    └─ Data Pipelines     │  ├─────────────────────────┤  │
│  📖 Core Concepts        │  │  AFTER (draft version)  │  │
│  📖 NEW: Prompt Eng ←    │  │  ... updated content ... │  │
│                          │  │  [+ highlighted diffs]   │  │
│                          │  └─────────────────────────┘  │
│                          │                               │
│                          │  [✅ Approve] [❌ Reject]     │
└──────────────────────────────────────────────────────────┘
```

### What Happens on Approve
1. Draft row content is written to the **live table** (`kb_sections`)
2. The Vector Search index automatically syncs (it's a Delta Sync index on the live table)
3. The next query against the KB will include the new/updated content

### What Happens on Reject
- Draft row is discarded
- Live table remains unchanged
- VS index stays as-is

---

## Tables Involved

| Table | Role | Updated By |
|-------|------|------------|
| `kb_sections` | **LIVE** — the source of truth, queried by users | App (on approve) |
| `kb_sections_draft` | **DRAFT** — pending changes for review | Step 3 (pipeline) |
| `kb_vector_search` | **VS INDEX** — auto-synced from live table | Delta Sync (automatic) |

### Table Schema (key columns)
```
├── level            ("chapter" or "section")
├── chapter          (chapter name)
├── section          (section name, NULL for chapter-level rows)
├── content          (formatted markdown content)
├── topics           (assigned topic path)
├── sub_topics       (keywords)
├── embed_text       (text used for vector embedding)
├── chapter_index    (ordering)
├── section_index    (ordering within chapter)
├── content_length   (character count)
├── action_type      (MODIFY / NEW_SECTION / NEW_CHAPTER — draft only)
├── chunk_ids        (source chunk IDs — traceability)
├── pipeline_run_id  (MLflow run ID — traceability)
├── row_hash         (MD5 for diff detection)
└── created_at       (timestamp)
```

---

## Configuration

All configuration is centralized in **one JSON file**:

**Path**: `/Volumes/your-catalog-name/your_schema/your_volume/YOUR-KB/kb_registry.json`

Every notebook starts with `%run ./config` which reads this file and exposes variables.

### Key Config Sections

| Section | What it controls |
|---------|------------------|
| `tables.live` / `tables.draft` | Target table names |
| `vector_search.endpoint` / `.index` | VS endpoint and index |
| `embedding.model` | Which embedding model to use |
| `llm_endpoint` | Which LLM for classification/formatting |
| `thresholds.modify` / `.new_section` | Score cutoffs for routing decisions |
| `volume_paths.inputs` / `.output` | Where raw files and delta CSV live |
| `date_range.from_reference_date` / `.to_reference_date` | Which dates to compare |
| `sources_onenote_delta` | Input/output CSV file names |

### Multi-KB Support
The registry is an array (`knowledge_bases: [...]`). To add a second KB:
1. Add another entry with a different `kb_id`
2. Set `KB_ID = "your_kb_id"` before `%run ./config`
3. All paths, tables, and settings resolve to that KB's config

---

## Traceability & MLflow

Every pipeline run is fully traceable:

```
MLflow Experiment: /Users/.../YOUR-KB-EXPERIMENT
└── Run: pipeline_run_20260619_104500 (parent)
    ├── step1_chunking (child)
    │   └── Artifact: step1/step1_chunks.parquet
    ├── step2_bucketing (child)
    │   └── Artifact: step2/step2_bucketed.parquet
    └── step3_update (child)
        └── Artifact: step3/step3_results.json
```

Each draft table row stores `pipeline_run_id` and `chunk_ids` — you can trace any KB change back to:
- Which pipeline run created it
- Which source chunks fed into it
- Which MLflow artifacts contain the intermediate data

---

## File Structure

```
/Workspace/Users/your-email/INCREMENTAL_KNOWLEDGE/
├── README.md                          ← This file
├── config                             ← Reads kb_registry.json, exposes all variables
├── Incremental_Content_Extraction     ← Step 0: Diff OneNote snapshots
├── Incremental_KB_Step1_Chunking      ← Step 1: Split into chunks
├── Incremental_KB_Step2_Bucketing     ← Step 2: LLM classify + VS match
├── Incremental_KB_Step3_Update        ← Step 3: Format + write to draft
├── setup_row_hash                     ← Post-step: Hash computation for app
└── chunkers/
    ├── paragraph_chunker              ← OneNote delta + text files
    ├── excel_chunker                  ← Excel/CSV row-wise chunking
    ├── yaml_chunker                   ← YAML metric definitions
    └── sql_code_chunker               ← SQL statements + notebooks
```

---

## Running the Pipeline

### Prerequisites
- `kb_registry.json` has correct `from_reference_date` and `to_reference_date`
- Input CSV exists at the configured path (captured by Power Automate)
- Vector Search endpoint is running

### Execution Order
```bash
1. Run: Incremental_Content_Extraction   # Produces delta CSV
2. Run: Incremental_KB_Step1_Chunking    # Chunks all content
3. Run: Incremental_KB_Step2_Bucketing   # Classifies + routes
4. Run: Incremental_KB_Step3_Update      # Formats + writes draft
5. Run: setup_row_hash                   # Prepares hashes for app
6. Open: kb-app-new-version              # Review & approve
```

### What to Change Between Runs
Update `kb_registry.json`:
```json
"date_range": {
  "from_reference_date": "2026-06-19",
  "to_reference_date": "2026-06-26"
}
```

---

## How to Add a New Knowledge Base

The system is designed to support **multiple independent KBs** from a single codebase. Each KB has its own tables, vector search index, volume paths, and LLM settings — all controlled by one entry in `kb_registry.json`.

### Step-by-Step: Adding a New KB

#### 1. Plan Your KB

Before touching config, decide:

| Decision | Example |
|----------|---------|
| What is this KB about? | "Sales Playbook", "Data Engineering Standards" |
| What are the sources? | OneNote pages? Emails? Excel files? All of these? |
| Where will raw data land? | A new Volume path for inputs/outputs |
| What tables will store it? | New live + draft tables in Unity Catalog |
| Who reviews changes? | Which team uses the review app? |

#### 2. Create Infrastructure

```sql
-- Create the live table (same schema as kb_sections)
CREATE TABLE catalog.schema.your_kb_sections LIKE
  `your-catalog-name`.your_schema.kb_sections;

-- Create the draft table
CREATE TABLE catalog.schema.your_kb_sections_draft LIKE
  `your-catalog-name`.your_schema.kb_sections_draft;
```

Create a Volume path for your KB's files:
```
/Volumes/your-catalog/your-schema/your-volume/YOUR-KB/
├── Inputs/      ← Raw files land here (PA captures, excel, yaml, etc.)
└── Output/      ← Delta CSV output written here by Step 0
```

Create a Vector Search index on the live table:
```python
# The index syncs automatically when the live table changes
vsc.create_delta_sync_index(
    endpoint_name="vector_search_endpoint_testing",
    source_table_name="catalog.schema.your_kb_sections",
    index_name="catalog.schema.your_kb_vector_search",
    pipeline_type="TRIGGERED",
    primary_key="id",
    embedding_source_column="embed_text",
    embedding_model_endpoint_name="databricks-gte-large-en"
)
```

#### 3. Add Entry to `kb_registry.json`

Add a new object to the `knowledge_bases` array:

```json
{
  "kb_id": "sales_playbook",
  "display_name": "Sales Playbook Knowledge Base",
  "catalog": "your-catalog",
  "schema": "your-schema",
  "tables": {
    "live": "sales_kb_sections",
    "draft": "sales_kb_sections_draft"
  },
  "vector_search": {
    "endpoint": "vector_search_endpoint_testing",
    "index": "sales_kb_vector_search"
  },
  "mlflow": {
    "experiment": "/Users/your-email/SALES-PLAYBOOK-KB",
    "docx_source_name": "Sales Playbook"
  },
  "embedding": {
    "model": "databricks-gte-large-en",
    "source_column": "embed_text"
  },
  "llm_endpoint": "your-llm-endpoint",
  "thresholds": {
    "modify": 0.7,
    "new_section": 0.6
  },
  "volume_paths": {
    "base": "/Volumes/your-catalog/your-schema/your-volume/SALES-KB",
    "inputs": "/Volumes/your-catalog/your-schema/your-volume/SALES-KB/Inputs",
    "output": "/Volumes/your-catalog/your-schema/your-volume/SALES-KB/Output"
  },
  "sources_onenote_delta": [
    {
      "type": "onenote_delta",
      "input_file": "sales_kb_incremental.csv",
      "output_file": "sales_kb_incremental_output.csv",
      "description": "OneNote delta export for sales documentation"
    }
  ],
  "docx_template": {
    "source_docx": "Sales_Playbook.docx",
    "title": "Sales Playbook",
    "style": "default"
  },
  "date_range": {
    "from_reference_date": "2026-06-18",
    "to_reference_date": "2026-06-19"
  }
}
```

#### 4. Bootstrap the KB (One-Time)

Every KB needs an initial set of chapters and sections — the Vector Search index needs something to match against. Two options:

**Option A: From a DOCX file** (recommended for existing documentation)
1. Place your baseline document at `{volume_paths.base}/{docx_template.source_docx}`
2. Run the Offline Docx Chunker notebook with `KB_ID = "sales_playbook"`
3. This populates the live table with chapter + section rows

**Option B: Manual seeding** (for new KBs with no existing docs)
1. Insert a few chapter-level and section-level rows manually into the live table
2. Ensure `embed_text` is populated for each row
3. The VS index will sync and be ready for matching

#### 5. Set Up the Data Source

**For OneNote sources:**
1. Create a Power Automate flow that captures OneNote page content daily
2. Flow writes to a CSV at `{volume_paths.inputs}/{sources_onenote_delta[0].input_file}`
3. CSV must have columns: `source`, `page`, `Title`, `Content`, `SourceLink`, `CapturedOn`

**For file-based sources (Excel, YAML, SQL):**
1. Drop files directly into the `Inputs` volume
2. Step 1 auto-discovers them by extension:
   - `.xlsx` / `.xls` → excel chunker
   - `.yaml` / `.yml` → yaml chunker
   - `.sql` → sql chunker
   - `.ipynb` → sql notebook chunker
   - `.txt` / `.md` → paragraph chunker

**For email sources:**
1. Power Automate captures emails to the same CSV
2. Rows with `source = "email"` are treated as new content (no diffing)

#### 6. Run the Pipeline

```python
# In any notebook cell BEFORE %run ./config:
KB_ID = "sales_playbook"
```

Then run the pipeline in order (Steps 0 → 1 → 2 → 3 → hash → app).

The `config` notebook resolves all paths, tables, and settings for `"sales_playbook"` automatically.

### What You Get

After setup, your new KB has:

```
┌─────────────────────────────────────────────────────┐
│  sales_playbook KB                                   │
│                                                      │
│  Live Table     → sales_kb_sections                  │
│  Draft Table    → sales_kb_sections_draft            │
│  VS Index       → sales_kb_vector_search             │
│  MLflow Exp     → /Users/.../SALES-PLAYBOOK-KB       │
│  Input Volume   → .../SALES-KB/Inputs/               │
│  Output Volume  → .../SALES-KB/Output/               │
│  Review App     → same app (filtered by KB)          │
│                                                      │
│  Shares the SAME pipeline code — just different data │
└─────────────────────────────────────────────────────┘
```

### Tuning Tips for New KBs

| What to tune | When | How |
|---|---|---|
| `thresholds.modify` (default 0.7) | Too many false MODIFYs — chunks modifying wrong sections | Raise to 0.75 or 0.8 |
| `thresholds.new_section` (default 0.6) | Too many NEW_CHAPTERs when content fits existing chapters | Lower to 0.5 |
| `llm_endpoint` | Need faster/cheaper processing | Switch to a lighter model |
| Chunker choice | Excel files have multi-row logical groups | Use `excel_chunker` with `group_by` config |
| Taxonomy in Step 2 | LLM keeps misclassifying topics | Add domain-specific examples to the SYSTEM_PROMPT |

---

## Current Status

- [x] Content Extraction (OneNote diff + email)
- [x] Step 1 Chunking (all file types)
- [x] Step 2 Bucketing (LLM + Vector Search)
- [x] Step 3 Update (draft table formatting)
- [x] Row hash computation
- [x] Central config (multi-KB ready)
- [x] Review App (side-by-side diff + approve/reject)
- [ ] Orchestrator notebook (single-click full pipeline)
- [ ] Scheduled Job (weekly automated runs)
- [ ] Additional KB entries (multi-KB production use)
