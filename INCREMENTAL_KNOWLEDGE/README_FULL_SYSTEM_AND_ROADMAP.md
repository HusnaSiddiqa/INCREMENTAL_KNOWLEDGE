# Incremental Knowledge Base System

## Overview

An automated knowledge management pipeline that maintains internal Knowledge Bases (KBs) in Delta tables. Knowledge is structured as **Chapter → Section → Content**, where each section contains explanations, key fields, KPI calculations, business rules, and technical documentation.

**Current state:** Content is manually fed via Excel files, SQL code, text instructions, DOCX documents, and OneNote/Email captures (via Power Automate).

**Catalog:** `your-catalog-name`  
**Schema:** `your_schema`  
**Registry:** `/Volumes/your-catalog-name/your_schema/your_volume/YOUR-KB/kb_registry.json`

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         KNOWLEDGE SOURCES                            │
│  OneNote (Power Automate) │ Emails │ Excel/YAML/SQL │ DOCX files    │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────────┐
│  STEP 0: Content Extraction (Incremental_Content_Extraction)         │
│  • Compares OneNote page snapshots between FROM and TO dates         │
│  • Paragraph-level diffing (only captures what actually changed)     │
│  • Emails: direct fetch for date range (no diffing needed)           │
│  Output: delta CSV → /Volumes/.../Output/kb_incremental_output          │
└──────────────────────────┬───────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────────┐
│  STEP 1: Chunking (Incremental_KB_Step1_Chunking)                    │
│  • Reads delta CSV + auto-discovers files in Inputs volume           │
│  • Type-specific chunkers:                                           │
│    - paragraph_chunker (OneNote delta, text)                         │
│    - excel_chunker (business rules, mappings)                        │
│    - yaml_chunker (metric view definitions)                          │
│    - sql_code_chunker (SQL files, .ipynb with SQL)                   │
│    - docx_chunker (Word documents)                                   │
│  Output: step1_chunks.parquet (logged to MLflow)                     │
└──────────────────────────┬───────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────────┐
│  STEP 2: Classification & Bucketing (Incremental_KB_Step2_Bucketing)  │
│  • LLM classifies each chunk → assigns topic + sub_topics            │
│  • Builds enriched query (topics + keywords + content summary)       │
│  • Queries Vector Search index for best matching KB section          │
│  • Assigns ACTION based on similarity score:                         │
│      Score > 0.7  → MODIFY (update existing section)                 │
│      Score 0.6–0.7 → NEW_SECTION (add to existing chapter)           │
│      Score < 0.6  → NEW_CHAPTER (create new chapter)                 │
│  Output: step2_bucketed.parquet (logged to MLflow)                   │
└──────────────────────────┬───────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────────┐
│  STEP 3: Format & Update (Incremental_KB_Step3_Update)                │
│  • Groups chunks by action + target section                          │
│  • LLM formats content using type-specific templates:                │
│    - business_rules: KPI/metric structure                            │
│    - technical: feature/tool documentation                           │
│    - process: workflow/how-to format                                  │
│    - reference: glossary/definitions                                 │
│  • MODIFY: merges into existing section                              │
│  • NEW_SECTION: generates section name + content                     │
│  • NEW_CHAPTER: creates full chapter structure                       │
│  Output: kb_sections_draft table (rows with action_type)              │
└──────────────────────────┬───────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────────┐
│  REVIEW & APPROVE (Databricks App: kb-app-new-version)               │
│  • Side-by-side: LIVE (current) vs DRAFT (proposed changes)          │
│  • MD5 row hashes highlight which rows actually changed              │
│  • Approve → promotes to live table + syncs Vector Search index      │
│  • Reject → discards draft changes                                   │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Codebase Structure

```
INCREMENTAL_KNOWLEDGE/
├── config                              # Shared config (%run ./config)
│                                       # Reads from kb_registry.json
│                                       # Provides: paths, thresholds, LLM, VS, MLflow
│
├── Incremental_Content_Extraction      # STEP 0: OneNote/Email delta extraction
│   ├── Module 1: OneNote paragraph-level diff (Spark window functions)
│   └── Module 2: Email hash-based dedup + noise stripping
│
├── Incremental_KB_Step1_Chunking       # STEP 1: Read & chunk all sources
│   └── INPUT_MANIFEST defines what to process and how
│
├── Incremental_KB_Step2_Bucketing      # STEP 2: LLM classify + Vector Search match
│   ├── Creates/verifies VS endpoint & index
│   ├── LLM topic assignment from existing taxonomy
│   └── Two-level semantic matching (chapter → section)
│
├── Incremental_KB_Step3_Update         # STEP 3: Format + write to draft table
│   ├── Content type detection & templates
│   ├── LLM content formatter (format_new/modify)
│   └── Writes to draft table only (never touches live)
│
├── setup_row_hash                      # Post-Step 3: MD5 hashing for diff detection
│
├── Offline Docx Chunker and Ingestion  # Standalone: Full DOCX → Delta table
│   to Delta Table and Vector Search    # (for initial KB load from Word docs)
│
├── KB Table - Chapter-section-content  # Utility: formats raw content into
│   formatter                           # chapter/section/content structure
│
├── chunkers/                           # Type-specific chunking modules
│   ├── paragraph_chunker               # OneNote delta, plain text
│   ├── excel_chunker                   # Excel/CSV row-wise
│   ├── yaml_chunker                    # Per-metric-definition
│   ├── sql_code_chunker                # Per-SQL-statement
│   └── docx_chunker                    # Word doc hierarchy extraction
│
├── README.md                           # Original README
└── README_FULL_SYSTEM_AND_ROADMAP.md   # This file
```

---

## Key Infrastructure

| Component | Details |
| --- | --- |
| Vector Search Endpoint | `vector_search_endpoint_testing` |
| Embedding Model | `databricks-gte-large-en` (managed) |
| LLM Endpoint | `your-llm-endpoint` |
| MLflow Experiment | `/Users/your-email/YOUR-KB-EXPERIMENT` |
| Live Table | `your-catalog-name.your_schema.kb_sections` |
| Draft Table | `your-catalog-name.your_schema.kb_sections_draft` |
| VS Index | `your-catalog-name.your_schema.kb_vector_search` |
| Review App | `kb-app-new-version` |
| Input Volume | `/Volumes/your-catalog-name/your_schema/your_volume/YOUR-KB/Inputs/` |

### KB Registry (`kb_registry.json`)

Central configuration file that defines:
- Multiple KB entries (currently `your_kb_id`, can add more)
- Per-KB: catalog, schema, tables, volume paths, VS config, thresholds
- Global settings: MLflow artifact paths, workspace base
- Date ranges for incremental extraction
- Chunking context (source descriptions, file-level context hints)

---

## How Vector Search Powers Routing

### The Problem
When new content arrives, the system decides:
- Does this update an existing section? → **MODIFY**
- Is this a new topic within an existing chapter? → **NEW_SECTION**
- Is this entirely new subject matter? → **NEW_CHAPTER**

### The Solution: Two-Level Semantic Matching

Single Vector Search index with both chapter-level and section-level entries:

| Level | embed_text contents | Purpose |
| --- | --- | --- |
| Chapter | Chapter name + all section names + keywords | Broad topic matching |
| Section | Chapter > Section path + keywords + content preview | Precise section matching |

**Flow:**
1. LLM classifies chunk → builds enriched query (topics + keywords + summary)
2. Query sent to Vector Search → returns top matches with similarity scores
3. Score > 0.7 (section match) → MODIFY
4. Score 0.6–0.7 (chapter match) → NEW_SECTION
5. Score < 0.6 → NEW_CHAPTER

---

## MLflow Run Structure

```
Experiment: /Users/.../YOUR-KB-EXPERIMENT
└── pipeline_run_20260717_090000 (parent)
    ├── step1_chunking (nested child)
    │   └── artifact: step1/step1_chunks.parquet
    ├── step2_bucketing (nested child)
    │   └── artifact: step2/step2_bucketed.parquet
    └── step3_merge (nested child)
        └── artifact: step3/...
```

---

## Current Input Flow

### How content gets into the system today:

1. **OneNote** → Power Automate triggers on page update → stores full page content with timestamp → stored in CSV → pipeline diffs between dates
2. **Email** → Power Automate captures → direct fetch for date range → hash-based dedup
3. **Excel/SQL/YAML/DOCX** → Manually placed in UC Volume (`Inputs/`) → auto-discovered by Step 1
4. **Text instructions** → Manually placed in volume

### What each source contributes:

| Source | What it captures | Precision for "how" |
| --- | --- | --- |
| OneNote | Planning notes, decisions, what's being built | LOW — intent, not implementation |
| Email | Discussions, approvals, timelines | LOW — coordination, not code |
| Excel | Business rules, data mappings, KPI definitions | HIGH — structured reference data |
| SQL notebooks | Actual logic, transformations, calculations | HIGHEST — the real implementation |
| YAML | Metric view definitions | HIGH — declarative definitions |
| DOCX | Formatted documentation | MEDIUM — often curated summaries |

---

---

# NEW USE CASE: Automated Notebook Discovery

## Problem Statement

Currently, SQL notebooks and Excel files must be **manually placed** in the Inputs volume. Team members write about their work in OneNote and discuss it via email, but the actual implementation lives in:
- SQL notebooks in shared folders
- SQL notebooks in individual team member folders
- Excel files attached to emails or stored in SharePoint

**Gap:** The system doesn't know WHICH notebooks to look at or WHEN they've changed. OneNote/email contains "signals" (intent, planning, mentions of tables/KPIs) but the real knowledge lives in the notebooks.

## The Precision Problem

| Signal Source | Says | Reality |
| --- | --- | --- |
| OneNote | "We're updating pricing logic this sprint" | 3 notebooks across 2 folders, touched by 2 people |
| Email | "Pricing fix deployed" | Notebook named `analysis_v2_final.sql` with no obvious link |
| Notebook | Contains the actual SQL, tables, logic | But nobody told the KB about it |

Risks of pure signal-based discovery:
- People plan more than they do (emails about things that never happen)
- People do things they never write about (quick fixes, ad-hoc notebooks)
- Notebook naming has no guaranteed correlation to OneNote topics
