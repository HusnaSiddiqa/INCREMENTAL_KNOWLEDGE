# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,Configuration & MLflow Initialization
# ============================================================
# INCREMENTAL KB — STEP 1: READ & CHUNK ALL SOURCES
# ============================================================
# This notebook:
#   1. Reads input files from UC Volume (or paths)
#   2. Reads incremental delta output from Notebook 1 (OneNote/Email changes)
#   3. Chunks each source using the appropriate chunker
#   4. Produces a unified chunks DataFrame logged to MLflow
#
# Input Sources:
#   - OneNote/Email delta (CSV from Incremental_Content_Extraction)
#   - Excel files (business rules, mappings)
#   - YAML files (metric view definitions)
#   - SQL code files (.sql, .ipynb with SQL)
#   - Text files (instructions, process docs)
#
# Output: All chunks unified in a single DataFrame, logged to MLflow
# ============================================================

# Load shared config FIRST (provides DELTA_CSV_PATH, INPUTS_VOLUME, etc.)
%run ./config

import os
import json
import mlflow
import pandas as pd
from datetime import datetime
from pathlib import Path

# --- LOCAL CHUNKING PARAMS (not KB-specific) ---
# All paths come from %run ./config (Cell 2): DELTA_CSV_PATH, INPUTS_VOLUME,
# MLFLOW_EXPERIMENT, KB_ID, INPUT_CSV_PATH, OUTPUT_VOLUME, etc.
CHUNKING_CONFIG = {
    "min_chunk_length": 20,
    "max_chunk_length": 2000,
}

# --- INPUT MANIFEST ---
# Defines which files to process and how to chunk them
# Paths are resolved from %run ./config (DELTA_CSV_PATH, INPUTS_VOLUME)
INPUT_MANIFEST = {
    "onenote_delta": {
        "type": "delta_csv",
        "path": DELTA_CSV_OUTPUT_PATH,
        "chunker": "paragraph",  # Uses chunk_delta_output()
    },
    "excel": {
        "type": "excel",
        "paths": [],  # Add your Excel file paths here
        "chunker": "excel",
        "group_by": None,  # Set to column name for grouped chunking
    },
    "yaml_metrics": {
        "type": "yaml",
        "paths": [],  # Add your YAML metric view paths here
        "chunker": "yaml",
    },
    "sql_code": {
        "type": "sql",
        "paths": [],  # Add .sql file paths here
        "chunker": "sql",
    },
    "sql_notebooks": {
        "type": "sql_notebook",
        "paths": [],  # Add .ipynb paths with SQL cells
        "chunker": "sql_notebook",
    },
    "text_instructions": {
        "type": "text",
        "paths": [],  # Add .txt instruction file paths
        "chunker": "paragraph",
    },
    "docx": {
        "type": "docx",
        "paths": [],  # Auto-discovered .docx files from volume
        "chunker": "docx",
    },
}

# --- MLflow handled via config helpers ---
# create_pipeline_run() / get_latest_pipeline_run() set experiment internally

print("=" * 60)
print("INCREMENTAL KB — STEP 1: READ & CHUNK")
print("=" * 60)
print(f"  KB: {KB_ID}")
print(f"  Delta CSV: {DELTA_CSV_OUTPUT_PATH}")
print(f"  Inputs Volume: {INPUTS_VOLUME}")
print(f"  MLflow Experiment: {MLFLOW_EXPERIMENT}")
print(f"  Timestamp: {datetime.now().isoformat()}")
print()

# COMMAND ----------

# DBTITLE 1,Load Shared Config
# MAGIC %run ./chunkers/excel_chunker

# COMMAND ----------

# DBTITLE 1,Load YAML Chunker
# MAGIC %run ./chunkers/yaml_chunker

# COMMAND ----------

# DBTITLE 1,Load Paragraph Chunker
# MAGIC %run ./chunkers/paragraph_chunker

# COMMAND ----------

# DBTITLE 1,Load SQL Code Chunker
# MAGIC %run ./chunkers/sql_code_chunker

# COMMAND ----------

# DBTITLE 1,Load DOCX Chunker
# MAGIC %run ./chunkers/docx_chunker

# COMMAND ----------

# DBTITLE 1,Auto-Discover Files from Volume
# ============================================================
# AUTO-DISCOVER FILES FROM INPUT VOLUME
# ============================================================
# Scans the input volume path and populates INPUT_MANIFEST paths
# based on file extensions.
# ============================================================

def discover_files(volume_path: str, manifest: dict) -> dict:
    """
    Scans a volume path and assigns files to manifest categories by extension.
    
    Mapping:
        .xlsx, .xls  → excel
        .yaml, .yml  → yaml_metrics
        .sql         → sql_code
        .ipynb       → sql_notebooks
        .txt, .md    → text_instructions
    """
    extension_map = {
        '.xlsx': 'excel',
        '.xls': 'excel',
        '.csv': 'excel',  # CSV uses same row-wise chunker as Excel
        '.yaml': 'yaml_metrics',
        '.yml': 'yaml_metrics',
        '.sql': 'sql_code',
        '.ipynb': 'sql_notebooks',
        '.txt': 'text_instructions',
        '.md': 'text_instructions',
        '.docx': 'docx',
    }
    
    if not os.path.exists(volume_path):
        print(f"⚠️  Volume path does not exist: {volume_path}")
        print("  Skipping auto-discovery. Populate INPUT_MANIFEST manually.")
        return manifest
    
    discovered = {cat: [] for cat in manifest if 'paths' in manifest[cat]}
    
    for root, dirs, files in os.walk(volume_path):
        for f in files:
            ext = Path(f).suffix.lower()
            if ext in extension_map:
                category = extension_map[ext]
                full_path = os.path.join(root, f)
                if category in discovered:
                    discovered[category].append(full_path)
    
    # Update manifest with discovered paths
    for category, paths in discovered.items():
        if paths and category in manifest:
            manifest[category]['paths'] = paths
    
    # Print summary
    print("Files discovered from volume:")
    total = 0
    for cat, paths in discovered.items():
        if paths:
            print(f"  {cat}: {len(paths)} files")
            for p in paths[:3]:  # Show first 3
                print(f"    • {Path(p).name}")
            if len(paths) > 3:
                print(f"    ... and {len(paths) - 3} more")
            total += len(paths)
    
    if total == 0:
        print("  No files found. Check volume path or add paths manually.")
    else:
        print(f"\n  Total: {total} files across {sum(1 for p in discovered.values() if p)} categories")
    
    return manifest


# Run discovery
INPUT_MANIFEST = discover_files(INPUTS_VOLUME, INPUT_MANIFEST)

# Always include the delta CSV (from Incremental_Content_Extraction → Output volume)
if DELTA_CSV_OUTPUT_PATH and os.path.exists(DELTA_CSV_OUTPUT_PATH):
    print(f"\n✅ Delta CSV found: {DELTA_CSV_OUTPUT_PATH}")
else:
    print(f"\n⚠️  Delta CSV not found: {DELTA_CSV_OUTPUT_PATH}")
    print("  Run Incremental_Content_Extraction notebook first.")

# COMMAND ----------

INPUT_MANIFEST

# COMMAND ----------

# DBTITLE 1,Execute Chunking - All Sources
# ============================================================
# EXECUTE CHUNKING — ALL SOURCES
# ============================================================
# Routes each file to the appropriate chunker based on manifest config.
# Collects all chunks into a unified list.
# ============================================================

all_chunks = []
errors = []

print("=" * 60)
print("CHUNKING ALL SOURCES")
print("=" * 60)

# --- 1. OneNote/Email Delta (from Incremental_Content_Extraction) ---
try:
    if DELTA_CSV_OUTPUT_PATH and os.path.exists(DELTA_CSV_OUTPUT_PATH):
        print(f"\n─── OneNote/Email Delta ───")
        try:
            delta_chunks = chunk_delta_output(DELTA_CSV_OUTPUT_PATH)
            all_chunks.extend(delta_chunks)
            print(f"  ✓ {len(delta_chunks)} chunks from delta output")
        except Exception as e:
            errors.append(('delta_csv', str(e)))
            print(f"  ✗ Error: {e}")
except Exception as e:
    print(e)

finally:
    # --- 2. Excel Files ---
    excel_paths = INPUT_MANIFEST.get('excel', {}).get('paths', [])
    # Exclude delta CSV from excel paths to avoid double-processing
    excel_paths = [x for x in excel_paths if x != DELTA_CSV_INPUT_PATH]
    if excel_paths:
        print(f"\n─── Excel Files ({len(excel_paths)}) ───")
        group_by = INPUT_MANIFEST.get('excel', {}).get('group_by')
        for fp in excel_paths:
            try:
                if group_by:
                    chunks = chunk_excel_grouped(fp, group_by_column=group_by)
                else:
                    chunks = chunk_excel(fp)
                all_chunks.extend(chunks)
                print(f"  ✓ {Path(fp).name}: {len(chunks)} chunks")
            except Exception as e:
                errors.append((fp, str(e)))
                print(f"  ✗ {Path(fp).name}: {e}")

    # --- 3. YAML / Metric Views ---
    yaml_paths = INPUT_MANIFEST.get('yaml_metrics', {}).get('paths', [])
    if yaml_paths:
        print(f"\n─── YAML/Metric Views ({len(yaml_paths)}) ───")
        for fp in yaml_paths:
            try:
                chunks = chunk_yaml(fp)
                all_chunks.extend(chunks)
                print(f"  ✓ {Path(fp).name}: {len(chunks)} chunks")
            except Exception as e:
                errors.append((fp, str(e)))
                print(f"  ✗ {Path(fp).name}: {e}")

    # --- 4. SQL Code Files (with LLM business rules extraction) ---
    sql_paths = INPUT_MANIFEST.get('sql_code', {}).get('paths', [])
    if sql_paths:
        print(f"\n─── SQL Code Files ({len(sql_paths)}) — LLM-enhanced ───")
        for fp in sql_paths:
            try:
                chunks = chunk_sql_file_with_llm(fp)
                all_chunks.extend(chunks)
                print(f"  ✓ {Path(fp).name}: {len(chunks)} chunks (with business rules)")
            except Exception as e:
                errors.append((fp, str(e)))
                print(f"  ✗ {Path(fp).name}: {e}")

    # --- 5. SQL Notebooks (with LLM business rules extraction) ---
    nb_paths = INPUT_MANIFEST.get('sql_notebooks', {}).get('paths', [])
    if nb_paths:
        print(f"\n─── SQL Notebooks ({len(nb_paths)}) — LLM-enhanced ───")
        for fp in nb_paths:
            try:
                chunks = chunk_sql_notebook_with_llm(fp)
                all_chunks.extend(chunks)
                print(f"  ✓ {Path(fp).name}: {len(chunks)} chunks (with business rules)")
            except Exception as e:
                errors.append((fp, str(e)))
                print(f"  ✗ {Path(fp).name}: {e}")

    # --- 6. Text Instructions ---
    txt_paths = INPUT_MANIFEST.get('text_instructions', {}).get('paths', [])
    if txt_paths:
        print(f"\n─── Text Instructions ({len(txt_paths)}) ───")
        for fp in txt_paths:
            try:
                chunks = chunk_text_file(fp)
                all_chunks.extend(chunks)
                print(f"  ✓ {Path(fp).name}: {len(chunks)} chunks")
            except Exception as e:
                errors.append((fp, str(e)))
                print(f"  ✗ {Path(fp).name}: {e}")

    # --- 7. DOCX Files (Heading-based hierarchy) ---
    docx_paths = INPUT_MANIFEST.get('docx', {}).get('paths', [])
    if docx_paths:
        print(f"\n─── DOCX Files ({len(docx_paths)}) — Heading hierarchy ───")
        for fp in docx_paths:
            try:
                chunks = chunk_docx(fp)
                all_chunks.extend(chunks)
                print(f"  ✓ {Path(fp).name}: {len(chunks)} chunks")
            except Exception as e:
                errors.append((fp, str(e)))
                print(f"  ✗ {Path(fp).name}: {e}")

    # --- Summary ---
    print(f"\n{'=' * 60}")
    print("CHUNKING SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Total chunks: {len(all_chunks)}")

    # Breakdown by source type
    from collections import Counter
    type_counts = Counter(c.get('source_type', 'unknown') for c in all_chunks)
    for stype, count in type_counts.most_common():
        print(f"    {stype}: {count}")

    if errors:
        print(f"\n  ⚠️  Errors: {len(errors)}")
        for src, err in errors:
            print(f"    • {src}: {err}")

# COMMAND ----------

# DBTITLE 1,Append Chunking Context to Each Chunk
# ============================================================
# APPEND CHUNKING CONTEXT TO EACH CHUNK
# ============================================================
# Resolves context per chunk based on:
#   1. file_contexts (specific file match — highest priority)
#   2. source_contexts (source type match — fallback)
#   3. kb_description (global KB context — always included)
#
# Context is prepended to chunk_text so embeddings capture it.
# ============================================================

import fnmatch

# Map source_type back to manifest category for lookup
TYPE_TO_CATEGORY = {
    'excel': 'excel',
    'yaml': 'yaml_metrics',
    'sql': 'sql_code',
    'sql_notebook': 'sql_notebooks',
    'onenote_delta': 'onenote_delta',
    'text_instructions': 'text_instructions',
    'docx': 'docx',
    'docx_flat': 'docx',
}


def resolve_chunk_context(chunk: dict) -> str:
    """
    Resolves the most relevant context string for a chunk.
    
    Priority (only ONE is used — most specific wins):
        1. file_contexts — matches source_file against file patterns
        2. source_contexts — matches source_type category
    
    Returns:
        Context string to prepend to chunk_text
    """
    # 1. File-specific context (highest priority)
    source_file = chunk.get('source_file', '')
    if source_file and CHUNKING_FILE_CONTEXTS:
        for pattern, file_entry in CHUNKING_FILE_CONTEXTS.items():
            if fnmatch.fnmatch(source_file, pattern) or pattern in source_file:
                return file_entry.get('context', '')
    
    # 2. Source-type context (fallback)
    source_type = chunk.get('source_type', '')
    category = TYPE_TO_CATEGORY.get(source_type, source_type)
    source_ctx = CHUNKING_SOURCE_CONTEXTS.get(category, '')
    if source_ctx:
        return source_ctx
    
    return ''


def resolve_source_chapter(chunk: dict) -> str:
    """
    Resolves the chapter name for a chunk from the registry.
    
    Priority:
        1. file_contexts chapter_name (explicit override)
        2. chunk's own 'chapter' field (from docx or structured chunker)
        3. Empty string (LLM will generate chapter name)
    """
    source_file = chunk.get('source_file', '')
    
    # 1. Registry chapter_name override
    if source_file and CHUNKING_FILE_CONTEXTS:
        for pattern, file_entry in CHUNKING_FILE_CONTEXTS.items():
            if fnmatch.fnmatch(source_file, pattern) or pattern in source_file:
                ch_name = file_entry.get('chapter_name')
                if ch_name:
                    return ch_name
    
    # 2. Chunk's own chapter metadata (from docx/structured chunkers)
    return chunk.get('chapter', '')


def resolve_source_section(chunk: dict) -> str:
    """
    Resolves the section name for a chunk.
    Uses chunker-provided 'section' field (docx, yaml, etc.)
    """
    return chunk.get('section', '')


# --- Apply context + resolve source_chapter/source_section for all chunks ---
context_applied = 0
chapter_resolved = 0

for chunk in all_chunks:
    # Resolve and prepend context
    context_str = resolve_chunk_context(chunk)
    if context_str:
        chunk['chunk_text'] = f"[Context: {context_str}]\n\n{chunk['chunk_text']}"
        chunk['chunking_context'] = context_str
        context_applied += 1
    
    # Resolve source_chapter and source_section
    chunk['source_chapter'] = resolve_source_chapter(chunk)
    chunk['source_section'] = resolve_source_section(chunk)
    if chunk['source_chapter']:
        chapter_resolved += 1

print(f"✅ Chunking context applied to {context_applied}/{len(all_chunks)} chunks")
print(f"✅ Source chapter resolved for {chapter_resolved}/{len(all_chunks)} chunks (will skip LLM grouping)")
print(f"   File contexts: {list(CHUNKING_FILE_CONTEXTS.keys())}")

# Show sample
if all_chunks:
    sample_chunk = all_chunks[0]
    print(f"\n--- Sample chunk ---")
    print(f"   source_chapter: {sample_chunk.get('source_chapter', '')}")
    print(f"   source_section: {sample_chunk.get('source_section', '')}")
    print(f"   text preview: {sample_chunk['chunk_text'][:200]}...")

# COMMAND ----------

# DBTITLE 1,Build Unified Chunks DataFrame & Log to MLflow
# ============================================================
# BUILD UNIFIED CHUNKS DATAFRAME & LOG TO MLFLOW
# ============================================================
# Creates a standardized DataFrame from all chunks and logs it
# as a parquet artifact in MLflow for traceability.
# ============================================================

import tempfile

# Standardize all chunks into a flat DataFrame
standardized = []
for i, chunk in enumerate(all_chunks):
    standardized.append({
        'chunk_id': i,
        'chunk_text': chunk.get('chunk_text', ''),
        'source_type': chunk.get('source_type', 'unknown'),
        'source_file': chunk.get('source_file', ''),
        'source_path': chunk.get('source_path', ''),
        'change_type': chunk.get('change_type', 'NEW'),
        'context_before': chunk.get('context_before', ''),
        'context_after': chunk.get('context_after', ''),
        'page': chunk.get('page', ''),
        'sheet_name': chunk.get('sheet_name', ''),
        'metric_name': chunk.get('metric_name', ''),
        'statement_type': chunk.get('statement_type', ''),
        'tables_referenced': str(chunk.get('tables_referenced', '')),
        'chunking_context': chunk.get('chunking_context', ''),
        'source_chapter': chunk.get('source_chapter', ''),
        'source_section': chunk.get('source_section', ''),
        'chunk_length': len(chunk.get('chunk_text', '')),
    })

chunks_df = pd.DataFrame(standardized)

print(f"Unified Chunks DataFrame: {len(chunks_df)} rows")
print(f"Columns: {list(chunks_df.columns)}")
print(f"\nChunk length stats:")
print(f"  Mean: {chunks_df['chunk_length'].mean():.0f} chars")
print(f"  Min:  {chunks_df['chunk_length'].min()} chars")
print(f"  Max:  {chunks_df['chunk_length'].max()} chars")
print()

# --- Log to MLflow (Nested Run Structure) ---
# Step 1 creates the PARENT pipeline run, then nests itself inside it.
# Subsequent steps (Step 2, 3, ...) will find this parent and nest under it.

# Create parent pipeline run
pipeline_run_id = create_pipeline_run()  # uses MLFLOW_EXPERIMENT from config

# Log Step 1 as a nested child under the pipeline parent
with mlflow.start_run(run_id=pipeline_run_id):
    with mlflow.start_run(run_name="step1_chunking", nested=True) as run:
        
        # Log parameters
        mlflow.log_param("total_chunks", len(chunks_df))
        mlflow.log_param("source_types", list(type_counts.keys()))
        mlflow.log_param("error_count", len(errors))
        mlflow.log_param("delta_csv_path", DELTA_CSV_OUTPUT_PATH)
        
        # Log metrics
        mlflow.log_metric("total_chunks", len(chunks_df))
        mlflow.log_metric("avg_chunk_length", chunks_df['chunk_length'].mean())
        for stype, count in type_counts.items():
            mlflow.log_metric(f"chunks_{stype}", count)
        
        # Log chunks as parquet artifact
        with tempfile.TemporaryDirectory() as tmpdir:
            parquet_path = os.path.join(tmpdir, "step1_chunks.parquet")
            chunks_df.to_parquet(parquet_path, index=False)
            mlflow.log_artifact(parquet_path, artifact_path="step1")
        
        ACTIVE_RUN_ID = run.info.run_id
        print(f"✅ Logged to MLflow (nested under pipeline run)")
        print(f"   Pipeline run: {pipeline_run_id}")
        print(f"   Step 1 run:   {ACTIVE_RUN_ID}")
        print(f"   Artifact:     step1/step1_chunks.parquet ({len(chunks_df)} chunks)")

# Display preview
display(chunks_df.head(10))

# COMMAND ----------

display(chunks_df)