# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,Shared Configuration - Incremental Knowledge Base
# ============================================================
# INCREMENTAL KB — SHARED CONFIGURATION
# ============================================================
# Central config for all pipeline notebooks.
# Usage: %run ./config
#
# Reads from central registry:
#   /Volumes/.../YOUR-KB/kb_registry.json
#
# Set KB_ID before running this cell to switch KBs:
#   KB_ID = "your_kb_id"  (default)
#   %run ./config
# ============================================================

import json

# --- KB SELECTOR (set before %run ./config to switch KBs) ---
KB_ID = "your_kb_id" 
if 'KB_ID' not in dir():
    KB_ID = "your_kb_id"  # Default KB

# --- LOAD CENTRAL REGISTRY ---
REGISTRY_PATH = "path/to/your/kb_registry.json"

with open(REGISTRY_PATH, "r") as f:
    _registry = json.load(f)

# Find the KB entry
_kb_entry = None
for kb in _registry["knowledge_bases"]:
    if kb["kb_id"] == KB_ID:
        _kb_entry = kb
        break

if _kb_entry is None:
    raise ValueError(f"KB '{KB_ID}' not found in registry. Available: {[kb['kb_id'] for kb in _registry['knowledge_bases']]}")

_global = _registry["global_settings"]

# --- UNITY CATALOG (from registry) ---
CATALOG = _kb_entry["catalog"]
SCHEMA = _kb_entry["schema"]
KB_TABLE = f"`{CATALOG}`.`{SCHEMA}`.{_kb_entry['tables']['live']}"
DRAFT_TABLE = f"`{CATALOG}`.`{SCHEMA}`.{_kb_entry['tables']['draft']}"

# --- VOLUME PATHS (from registry) ---
VOLUME_BASE = _kb_entry["volume_paths"]["base"]
INPUTS_VOLUME = _kb_entry["volume_paths"]["inputs"]
OUTPUT_VOLUME = _kb_entry["volume_paths"]["output"]

# --- INPUT FILES (derived from sources_onenote_delta) ---
_source = _kb_entry["sources_onenote_delta"][0] if _kb_entry.get("sources_onenote_delta") else {}

DELTA_CSV_INPUT_PATH = f"{INPUTS_VOLUME}/{_source.get('input_file', '')}" if _source.get('input_file') else None

DELTA_CSV_OUTPUT_PATH = f"{OUTPUT_VOLUME}/{_source.get('output_file', '')}" if _source.get('output_file') else None

SOURCE_DOCX = f"{VOLUME_BASE}/{_kb_entry['docx_template']['source_docx']}"

# --- DATE RANGE (from registry) ---
_date_range = _kb_entry.get("date_range", {})

FROM_REFERENCE_DATE = _date_range.get("from_reference_date")
TO_REFERENCE_DATE = _date_range.get("to_reference_date")

# --- MLFLOW (from registry) ---
MLFLOW_EXPERIMENT = _kb_entry["mlflow"]["experiment"]
DOCX_SOURCE_NAME = _kb_entry["mlflow"]["docx_source_name"]

# --- VECTOR SEARCH (from registry) ---
VS_ENDPOINT_NAME = _kb_entry["vector_search"]["endpoint"]
VS_INDEX_NAME = f"{CATALOG}.{SCHEMA}.{_kb_entry['vector_search']['index']}"
EMBEDDING_MODEL = _kb_entry["embedding"]["model"]
EMBEDDING_SOURCE_COLUMN = _kb_entry["embedding"]["source_column"]

# --- LLM ENDPOINT (from registry) ---
LLM_ENDPOINT = _kb_entry["llm_endpoint"]

# --- CHUNKING CONTEXT (from registry) ---
# file_contexts supports two formats:
#   Old: {"filename": "context string"}
#   New: {"filename": {"context": "...", "chapter_name": "..."}}
CHUNKING_CONTEXT = _kb_entry.get("chunking_context", {})
CHUNKING_KB_DESCRIPTION = CHUNKING_CONTEXT.get("kb_description", "")
CHUNKING_SOURCE_CONTEXTS = CHUNKING_CONTEXT.get("source_contexts", {})
_raw_file_contexts = CHUNKING_CONTEXT.get("file_contexts", {})

# Normalize file_contexts: always resolve to {"context": str, "chapter_name": str|None}
CHUNKING_FILE_CONTEXTS = {}
for _fname, _val in _raw_file_contexts.items():
    if isinstance(_val, str):
        CHUNKING_FILE_CONTEXTS[_fname] = {"context": _val, "chapter_name": None}
    elif isinstance(_val, dict):
        CHUNKING_FILE_CONTEXTS[_fname] = {
            "context": _val.get("context", ""),
            "chapter_name": _val.get("chapter_name", None)
        }
    else:
        CHUNKING_FILE_CONTEXTS[_fname] = {"context": str(_val), "chapter_name": None}

# --- BUCKETING THRESHOLDS (from registry) ---
THRESHOLD_MODIFY = _kb_entry["thresholds"]["modify"]
THRESHOLD_NEW_SECTION = _kb_entry["thresholds"]["new_section"]

# THRESHOLD_MODIFY = 0.90
# THRESHOLD_NEW_SECTION = 0.80

# --- MLFLOW ARTIFACT PATHS (from global settings) ---
STEP1_ARTIFACT = _global["mlflow_artifact_paths"]["step1"]
STEP2_ARTIFACT = _global["mlflow_artifact_paths"]["step2"]

# --- WORKSPACE PATHS (from global settings) ---
WORKSPACE_BASE = _global["workspace_base"]

# --- MLFLOW NESTED RUN HELPERS ---
# Structure: Experiment → Pipeline Run (parent) → Step Runs (children)
#   pipeline_run_20260617_070012/
#     ├── step1_chunking/   (nested child)
#     │     └── step1/step1_chunks.parquet
#     ├── step2_bucketing/  (nested child)
#     │     └── step2/step2_bucketed.parquet
#     └── step3_merge/     (nested child)
#           └── step3/...

import mlflow
from datetime import datetime


def create_pipeline_run(experiment_path: str = None) -> str:
    """
    Create a NEW parent pipeline run. Call this in Step 1 (first step).
    Returns the parent run_id to pass to subsequent steps.
    """
    mlflow.set_experiment(experiment_path or MLFLOW_EXPERIMENT)
    run_name = f"pipeline_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    parent_run = mlflow.start_run(run_name=run_name)
    parent_run_id = parent_run.info.run_id
    mlflow.log_param("pipeline_type", "incremental_kb")
    mlflow.log_param("started_at", datetime.now().isoformat())
    mlflow.end_run()  # End parent so children can nest under it
    print(f"✅ Created pipeline run: {run_name} (ID: {parent_run_id})")
    return parent_run_id


def get_latest_pipeline_run(experiment_path: str = None) -> str:
    """
    Find the latest parent pipeline run. Call this in Step 2+ to resume.
    Returns the parent run_id.
    """
    mlflow.set_experiment(experiment_path or MLFLOW_EXPERIMENT)
    experiment = mlflow.get_experiment_by_name(experiment_path or MLFLOW_EXPERIMENT)
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.mlflow.runName LIKE 'pipeline_run_%'",
        order_by=["start_time DESC"],
        max_results=5
    )
    # Filter to only parent runs (no parentRunId tag)
    parent_col = "tags.mlflow.parentRunId"
    if parent_col in runs.columns:
        runs = runs[runs[parent_col].isna() | (runs[parent_col] == "")]
    
    if runs.empty:
        raise ValueError("No pipeline runs found. Run Step 1 first to create a pipeline run.")
    
    run_id = runs.iloc[0]["run_id"]
    run_name = runs.iloc[0]["tags.mlflow.runName"]
    print(f"✅ Resuming pipeline run: {run_name} (ID: {run_id})")
    return run_id


print("✅ Config loaded from central registry")
print(f"   Registry: {REGISTRY_PATH}")
print(f"   KB ID:    {KB_ID} ({_kb_entry['display_name']})")
print(f"   KB Table: {KB_TABLE}")
print(f"   Draft:    {DRAFT_TABLE}")
print(f"   VS Index: {VS_INDEX_NAME}")
print(f"   MLflow:   {MLFLOW_EXPERIMENT}")
print(f"   LLM:      {LLM_ENDPOINT}")
print(f"   Thresholds: MODIFY > {THRESHOLD_MODIFY}, NEW_SECTION > {THRESHOLD_NEW_SECTION}")
print(f"   Run Structure: Experiment → pipeline_run_* (parent) → step_* (nested children)")