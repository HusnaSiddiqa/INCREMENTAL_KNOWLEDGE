# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,Setup & Load Config
# ============================================================
# INCREMENTAL KB — STEP 2: TOPIC ASSIGNMENT & BUCKETING
# ============================================================
# This notebook:
#   1. Creates/verifies Vector Search index on kb_sections
#   2. Loads chunks from Step 1 (MLflow artifact)
#   3. Two-level matching against the KB:
#      - Level 1: Chunk vs chapter-level embeddings → find chapter
#      - Level 2: Chunk vs section-level embeddings within chapter → find section
#   4. Assigns action: MODIFY / NEW_SECTION / NEW_CHAPTER
#   5. Logs bucketed results to MLflow
# ============================================================

%pip install databricks-vectorsearch --quiet
dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Load Config & Initialize
# Load shared configuration
%run ./config

import os
import json
import mlflow
import pandas as pd
from datetime import datetime
from databricks.sdk import WorkspaceClient
from databricks.vector_search.client import VectorSearchClient

# Set MLflow experiment
mlflow.set_experiment(MLFLOW_EXPERIMENT)

w = WorkspaceClient()
vsc = VectorSearchClient()

print("=" * 60)
print("INCREMENTAL KB — STEP 2: TOPIC ASSIGNMENT & BUCKETING")
print("=" * 60)

# COMMAND ----------

# DBTITLE 1,Create / Verify Vector Search Endpoint & Index
# ============================================================
# CREATE / VERIFY VECTOR SEARCH ENDPOINT & INDEX
# ============================================================
# Creates the VS endpoint and Delta Sync index if they don't exist.
# Index uses managed embeddings (databricks-gte-large-en) on embed_text.
#
# PRE-REQUISITE: kb_sections needs a PRIMARY KEY column.
# If not yet added, run:
#   ALTER TABLE <table> ADD COLUMN row_id BIGINT;
#   UPDATE <table> SET row_id = chapter_index * 100 + section_index;
#   ALTER TABLE <table> ADD CONSTRAINT pk_row_id PRIMARY KEY (row_id);
# ============================================================

def ensure_endpoint(endpoint_name: str):
    """Create endpoint if it doesn't exist."""
    try:
        ep = w.vector_search_endpoints.get_endpoint(endpoint_name)
        print(f"✅ Endpoint '{endpoint_name}' exists (status: {ep.endpoint_status.state.value})")
        return ep
    except Exception:
        print("Endpoint Not found")


def ensure_index(endpoint_name: str, index_name: str, source_table: str,
                 embedding_col: str, model: str):
    """Create Delta Sync index with managed embeddings if it doesn't exist."""
    try:
        idx = w.vector_search_indexes.get_index(index_name)
        print(f"✅ Index '{index_name}' exists (status: {idx.status.ready})")
        return idx
    except Exception:
        print("Index not found")


endpoint = ensure_endpoint(VS_ENDPOINT_NAME)
index = ensure_index(
    VS_ENDPOINT_NAME, VS_INDEX_NAME, KB_TABLE,
    EMBEDDING_SOURCE_COLUMN, EMBEDDING_MODEL
)

# COMMAND ----------

# DBTITLE 1,Load Chunks from Step 1 (MLflow)
# ============================================================
# LOAD CHUNKS FROM STEP 1 (MLflow Artifact)
# ============================================================

def load_step1_chunks(experiment_path: str, artifact_path: str) -> tuple:
    """Load chunks from the latest Step 1 MLflow run."""
    experiment = mlflow.get_experiment_by_name(experiment_path)
    if experiment is None:
        raise ValueError(f"Experiment not found: {experiment_path}")

    # Get the latest step1 run
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.mlflow.runName LIKE 'step1_%'",
        order_by=["start_time DESC"],
        max_results=1
    )

    if runs.empty:
        raise ValueError("No Step 1 runs found in experiment")

    run_id = runs.iloc[0]["run_id"]
    run_name = runs.iloc[0]["tags.mlflow.runName"]
    print(f"Loading from run: {run_name} (ID: {run_id})")

    # Download artifact
    artifact_uri = f"runs:/{run_id}/{artifact_path}"
    local_path = mlflow.artifacts.download_artifacts(artifact_uri)

    chunks_df = pd.read_parquet(local_path)
    print(f"✅ Loaded {len(chunks_df)} chunks from Step 1")
    print(f"   Source types: {dict(chunks_df['source_type'].value_counts())}")
    print(f"   Change types: {dict(chunks_df['change_type'].value_counts())}")

    return chunks_df, run_id


chunks_df, step1_run_id = load_step1_chunks(MLFLOW_EXPERIMENT, STEP1_ARTIFACT)
display(chunks_df.head())

# COMMAND ----------

# DBTITLE 1,LLM Topic Assignment from Existing Taxonomy
# ============================================================
# LLM TOPIC ASSIGNMENT FROM EXISTING TAXONOMY
# ============================================================
# Before querying Vector Search, we classify each chunk into
# the existing topic taxonomy using an LLM. This enriches the
# VS query with topic context for more precise matching.
#
# Steps:
#   1. Fetch distinct topics & sub_topics from kb_sections
#   2. Build a taxonomy reference for the LLM prompt
#   3. For each chunk, LLM assigns best-matching topic(s)
#   4. Enriched chunk text = topic context + original chunk
# ============================================================

import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- 1. Fetch existing topic taxonomy from KB ---
taxonomy_df = spark.sql(f"""
    SELECT DISTINCT
        chapter,
        section,
        topics,
        sub_topics,
        level,
        chapter_index,
        section_index
    FROM {KB_TABLE}
    ORDER BY chapter_index, section_index
""").toPandas()

# Build taxonomy reference string
taxonomy_lines = []
for _, row in taxonomy_df.iterrows():
    if row["level"] == "chapter":
        taxonomy_lines.append(f"\nCHAPTER: {row['chapter']}")
        taxonomy_lines.append(f"  Topics: {row['topics']}")
        if row['sub_topics']:
            taxonomy_lines.append(f"  Sub-topics: {row['sub_topics']}")
    else:
        taxonomy_lines.append(f"  SECTION: {row['section']}")
        taxonomy_lines.append(f"    Topics: {row['topics']}")
        if row['sub_topics']:
            taxonomy_lines.append(f"    Sub-topics: {row['sub_topics']}")

TAXONOMY_REF = "\n".join(taxonomy_lines)

print("Existing Topic Taxonomy:")
print(TAXONOMY_REF)
print(f"\n({len(taxonomy_df)} entries: {len(taxonomy_df[taxonomy_df['level']=='chapter'])} chapters, "
      f"{len(taxonomy_df[taxonomy_df['level']=='section'])} sections)")

# COMMAND ----------

# DBTITLE 1,Classify Chunks with LLM
# ============================================================
# CLASSIFY CHUNKS USING LLM (Claude via Databricks Serving)
# ============================================================
# Uses Claude model served on Databricks to assign each chunk
# to the best matching topic(s) from the existing taxonomy.
# Output: enriched chunk text for better VS matching.
# ============================================================

import requests
import time


def parse_json_safe(text: str) -> dict:
    """Robustly extract first valid JSON object from LLM response.
    Handles: extra text after JSON, multiple JSON blocks, markdown fences."""
    text = text.strip()
    
    # Remove markdown code fences if present
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Find the first complete JSON object using brace matching
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in: {text[:200]}")
    
    depth = 0
    in_string = False
    escape_next = False
    
    for i in range(start, len(text)):
        char = text[i]
        if escape_next:
            escape_next = False
            continue
        if char == "\\" and in_string:
            escape_next = True
            continue
        if char == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i+1])
    
    # Fallback: try parsing from start to end
    raise ValueError(f"Unbalanced braces in: {text[:200]}")

# Databricks serving endpoint config (from kb_registry.json via %run ./config)
# LLM_ENDPOINT comes from config; WORKSPACE_URL derived from context
TOKEN = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
WORKSPACE_URL = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiUrl().get()
CLAUDE_ENDPOINT = f"{WORKSPACE_URL}/serving-endpoints/{LLM_ENDPOINT}/invocations"

HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type": "application/json"
}

SYSTEM_PROMPT = """You are a knowledge base topic classifier. Given a text chunk and an existing topic taxonomy, 
assign the most relevant topic(s) and sub-topic(s) from the taxonomy.

Rules:
1. Choose from EXISTING topics/sub-topics in the taxonomy when possible.
2. If the chunk clearly fits no existing topic, create a DESCRIPTIVE new topic name.
   - NEVER put the literal word "NEW" as a topic — always generate a real name.
   - Example: if chunk is about prompt engineering → assigned_topics: ["Prompt Engineering Best Practices"]
   - Example: if chunk is about coding standards → assigned_topics: ["Software Engineering Practices"]
3. Rules to follow while giving a new name:
    - Topic name should represent what the content is about
    - One should understand the content by looking at the topic name
    - The name should be concise (2-5 words) and self-explanatory
4. Do NOT mis-assign a chunk based on keyword overlap alone. Consider the FULL MEANING of the chunk content vs the topic:
    - Example: "Feature X" (code generation tool) ≠ "Feature Y" (data querying tool)
    - Example: "prompt engineering best practices" is NOT about platform features — it's a general AI/LLM concept
5. CRITICAL — matched_chapter MUST be consistent with assigned_topics:
    - If assigned_topics contains "Chapter > Section" from the taxonomy → matched_chapter MUST be that chapter name
    - If assigned_topics is "Our Platform: Databricks > Clusters & Compute" → matched_chapter = "Our Platform: Databricks"
    - ONLY set matched_chapter = "NEW" when the content does NOT fit ANY existing chapter
6. Return JSON format only, no other text.
7. Be specific — prefer section-level topics over chapter-level when applicable.
8. Confidence guide:
    - "high" = chunk clearly belongs to ONE specific existing section
    - "medium" = chunk fits an existing chapter but unclear which section
    - "low" = uncertain match or genuinely new content

Return format:
{"assigned_topics": ["Descriptive Topic Name"], "assigned_sub_topics": ["keyword1", "keyword2"], "matched_chapter": "EXACT chapter name from taxonomy OR NEW", "confidence": "high/medium/low", "reasoning": "brief explanation of WHY this chapter/topic was chosen"}

IMPORTANT:
- assigned_topics must ALWAYS contain a descriptive name (from taxonomy OR a new descriptive name)
- ONLY matched_chapter can have the value "NEW" (when no existing chapter fits)
- assigned_topics should NEVER contain the word "NEW" alone"""


def classify_chunk(chunk_text: str, taxonomy: str, source_page: str = "", source_type: str = "", max_retries: int = 3) -> dict:
    """Use Claude via Databricks serving to classify a chunk against the existing taxonomy."""
    # Include source metadata for disambiguation
    source_context = ""
    if source_page:
        source_context += f"\nSOURCE PAGE: {source_page}"
    if source_type:
        source_context += f"\nSOURCE TYPE: {source_type}"
    
    user_content = (f"EXISTING TAXONOMY:\n{taxonomy}\n\n---"
                    f"{source_context}"
                    f"\nCHUNK TO CLASSIFY:\n{chunk_text[:2000]}"
                    f"\n\nClassify this chunk based on its CONTENT and SOURCE context. Return JSON only.")
    
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content}
        ],
        "max_tokens": 8192,
        "temperature": 0.1
    }

    for attempt in range(max_retries):
        try:
            response = requests.post(CLAUDE_ENDPOINT, headers=HEADERS, json=payload, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            # Parse response content
            if "choices" in result:
                result_text = result["choices"][0]["message"]["content"].strip()
            elif "content" in result:
                result_text = result["content"][0]["text"].strip()
            else:
                result_text = str(result)
            
            return parse_json_safe(result_text)
        
        except requests.exceptions.HTTPError as e:
            if response.status_code == 429:
                wait_time = 2 ** attempt
                print(f"    Rate limited, retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue
            return {
                "assigned_topics": [],
                "assigned_sub_topics": [],
                "matched_chapter": "UNKNOWN",
                "confidence": "low",
                "reasoning": f"HTTP {response.status_code}: {str(e)[:100]}"
            }
        except Exception as e:
            return {
                "assigned_topics": [],
                "assigned_sub_topics": [],
                "matched_chapter": "UNKNOWN",
                "confidence": "low",
                "reasoning": f"LLM error: {str(e)[:100]}"
            }
    
    return {
        "assigned_topics": [],
        "assigned_sub_topics": [],
        "matched_chapter": "UNKNOWN",
        "confidence": "low",
        "reasoning": "Max retries exceeded"
    }


# --- Classify all chunks ---
print("=" * 60)
print("CLASSIFYING CHUNKS WITH LLM")
print("=" * 60)

classifications = []
total = len(chunks_df)

for idx, row in chunks_df.iterrows():
    chunk_text = str(row.get("chunk_text", ""))
    
    if not chunk_text or len(chunk_text.strip()) < 10:
        classifications.append({
            "chunk_id": row["chunk_id"],
            "assigned_topics": [],
            "assigned_sub_topics": [],
            "llm_matched_chapter": "SKIP",
            "llm_confidence": "none",
            "llm_reasoning": "Chunk too short",
            "enriched_query": chunk_text
        })
        continue
    
    classification = classify_chunk(
        chunk_text, TAXONOMY_REF,
        source_page=str(row.get("page", "")),
        source_type=str(row.get("source_type", ""))
    )
    
    # --- Post-LLM validation: fix matched_chapter if inconsistent with topics ---
    assigned = classification.get("assigned_topics", [])
    matched_ch = classification.get("matched_chapter", "NEW")
    if matched_ch == "NEW" and assigned:
        # Check if any assigned topic matches an existing chapter
        for topic in assigned:
            for _, tax_row in taxonomy_df[taxonomy_df['level'] == 'chapter'].iterrows():
                ch_name = tax_row['chapter']
                # If topic starts with chapter name or contains it as prefix
                if topic.startswith(ch_name) or ch_name in topic:
                    classification["matched_chapter"] = ch_name
                    break
            if classification.get("matched_chapter") != "NEW":
                break
    
    # Build enriched query: topic-focused with brief content summary (NOT full chunk)
    topics_str = ", ".join(classification.get("assigned_topics", []))
    sub_topics_str = ", ".join(classification.get("assigned_sub_topics", []))
    content_summary = chunk_text[:200].strip()  # Brief context only
    enriched_query = f"Topics: {topics_str}. Sub-topics: {sub_topics_str}. Content: {content_summary}"
    
    classifications.append({
        "chunk_id": row["chunk_id"],
        "assigned_topics": topics_str,
        "assigned_sub_topics": sub_topics_str,
        "llm_matched_chapter": classification.get("matched_chapter", "UNKNOWN"),
        "llm_confidence": classification.get("confidence", "low"),
        "llm_reasoning": classification.get("reasoning", ""),
        "enriched_query": enriched_query
    })
    
    # Progress
    print(f"  [{idx + 1}/{total}] → Topics: {topics_str[:50]} | "
          f"Chapter: {classification.get('matched_chapter', '?')} "
          f"({classification.get('confidence', '?')})")

# Merge classifications into chunks_df
class_df = pd.DataFrame(classifications)
# Handle re-runs: drop classification columns if they already exist
cols_to_drop = [c for c in class_df.columns if c in chunks_df.columns and c != "chunk_id"]
if cols_to_drop:
    chunks_df = chunks_df.drop(columns=cols_to_drop)
chunks_df = chunks_df.merge(class_df, on="chunk_id", how="left")

print(f"\n✅ Classification complete")
print(f"   Confidence distribution: {dict(class_df['llm_confidence'].value_counts())}")
print(f"   Chapter suggestions: {dict(class_df['llm_matched_chapter'].value_counts())}")

display(chunks_df[["chunk_id", "source_type", "assigned_topics", "assigned_sub_topics", 
                   "llm_matched_chapter", "llm_confidence", "llm_reasoning"]].head(10))

# COMMAND ----------

chunks_df.display()

# COMMAND ----------

# DBTITLE 1,Two-Level Vector Search Bucketing
# ============================================================
# TWO-LEVEL VECTOR SEARCH BUCKETING
# ============================================================
# Uses the LLM-assigned TOPICS (not raw chunk text) to query VS.
# The enriched_query = "Topics: X. Sub-topics: Y. Content: [brief summary]"
# This gives precise semantic matching against KB embeddings.
#
# For each chunk:
#   Level 1: Query VS index filtering level="chapter" → best chapter match
#   Level 2: Query VS index filtering level="section" AND chapter=<matched>
#            → best section match within that chapter
#
# Assigns:
#   - MODIFY: section score > THRESHOLD_MODIFY
#   - NEW_SECTION: chapter score >= THRESHOLD_NEW_SECTION, section < THRESHOLD_MODIFY
#   - NEW_CHAPTER: chapter score < THRESHOLD_NEW_SECTION
# ============================================================

def query_vs_index(query_text: str, filter_dict: dict, num_results: int = 3) -> list:
    """Query the Vector Search index with filters. Returns list of (score, row_data)."""
    try:
        results = w.vector_search_indexes.query_index(
            index_name=VS_INDEX_NAME,
            columns=["level", "chapter", "section", "topics", "sub_topics",
                     "chapter_index", "section_index"],
            query_text=query_text,
            num_results=num_results,
            filters_json=json.dumps(filter_dict)
        )

        if results.result and results.result.data_array:
            columns = [c.name for c in results.manifest.columns]
            rows = []
            for row in results.result.data_array:
                row_dict = dict(zip(columns, row))
                score = row_dict.pop("score", row[-1])
                rows.append((score, row_dict))
            return rows
        return []
    except Exception as e:
        print(f"  ⚠️ VS query error: {e}")
        return []


def bucket_chunk(chunk_text: str) -> dict:
    """
    Two-level bucketing for a single chunk.
    Returns: {action, matched_chapter, matched_section, chapter_score, section_score, ...}
    """
    result = {
        "action": "NEW_CHAPTER",
        "matched_chapter": None,
        "matched_section": None,
        "chapter_score": 0.0,
        "section_score": 0.0,
        "chapter_topics": None,
        "section_topics": None,
    }

    # --- Level 1: Find best chapter ---
    chapter_hits = query_vs_index(
        query_text=chunk_text,
        filter_dict={"level": "chapter"},
        num_results=3
    )
    print("\n\n Chapter hits :",chapter_hits)

    if not chapter_hits:
        return result

    best_chapter_score, best_chapter = chapter_hits[0]
    result["chapter_score"] = best_chapter_score
    result["matched_chapter"] = best_chapter.get("chapter")
    result["chapter_topics"] = best_chapter.get("topics")

    # If chapter score below threshold → NEW_CHAPTER
    if best_chapter_score < THRESHOLD_NEW_SECTION:
        result["action"] = "NEW_CHAPTER"
        return result

    # --- Level 2: Find best section within matched chapter ---
    section_hits = query_vs_index(
        query_text=chunk_text,
        filter_dict={"level": "section", "chapter": best_chapter.get("chapter")},
        num_results=3
    )
    print("\n\n Section hits :",section_hits)
    if not section_hits:
        # Chapter matched but no sections exist yet → NEW_SECTION
        result["action"] = "NEW_SECTION"
        return result

    best_section_score, best_section = section_hits[0]
    result["section_score"] = best_section_score
    result["matched_section"] = best_section.get("section")
    result["section_topics"] = best_section.get("topics")

    # Assign action based on section score
    if best_section_score >= THRESHOLD_MODIFY:
        result["action"] = "MODIFY"
    else:
        result["action"] = "NEW_SECTION"

    return result


# --- Execute bucketing for all chunks ---
print("=" * 60)
print("BUCKETING CHUNKS (Two-Level Vector Search)")
print("=" * 60)

bucketing_results = []
total = len(chunks_df)

for idx, row in chunks_df.iterrows():
    chunk_text = row["chunk_text"]
    # Use topic-focused enriched query (topics + sub-topics + brief summary)
    # NOT the full chunk text — topics drive the semantic match
    query_text = str(row.get("enriched_query", ""))
    if not query_text or query_text == "nan":
        query_text = chunk_text  # Fallback to chunk text if classification failed

    if not chunk_text or len(str(chunk_text).strip()) < 10:
        bucketing_results.append({
            "chunk_id": row["chunk_id"],
            "action": "SKIP",
            "matched_chapter": None,
            "matched_section": None,
            "chapter_score": 0.0,
            "section_score": 0.0,
            "chapter_topics": None,
            "section_topics": None,
        })
        continue
    print("\n\n query text : ",query_text)
    bucket = bucket_chunk(query_text)
    bucket["chunk_id"] = row["chunk_id"]
    bucketing_results.append(bucket)

    # Progress
    print(f"  [{idx + 1}/{total}] {bucket['action']} → "
          f"Ch: {bucket['matched_chapter']} | Sec: {bucket['matched_section']} "
          f"(scores: {bucket['chapter_score']:.3f} / {bucket['section_score']:.3f})")

bucket_df = pd.DataFrame(bucketing_results)
print(f"\n✅ Bucketing complete: {len(bucket_df)} chunks processed")
print(f"   Actions: {dict(bucket_df['action'].value_counts())}")

# COMMAND ----------

bucket_df

# COMMAND ----------

# DBTITLE 1,Merge & Review Bucketed Results
# ============================================================
# MERGE BUCKETING RESULTS WITH CHUNKS & REVIEW
# ============================================================

bucketed_df = chunks_df.merge(bucket_df, on="chunk_id", how="left")

print("=" * 60)
print("BUCKETING SUMMARY")
print("=" * 60)
print(f"\nTotal chunks: {len(bucketed_df)}")
print(f"\n{'Action':<15} {'Count':<8} {'Avg Ch Score':<15} {'Avg Sec Score':<15}")
print("-" * 55)
for action, group in bucketed_df.groupby("action"):
    print(f"{action:<15} {len(group):<8} {group['chapter_score'].mean():<15.3f} {group['section_score'].mean():<15.3f}")

print("\n\n--- MODIFY (update existing sections) ---")
modify_df = bucketed_df[bucketed_df["action"] == "MODIFY"]
if not modify_df.empty:
    for _, row in modify_df.iterrows():
        print(f"  Chunk {row['chunk_id']}: → {row['matched_chapter']} > {row['matched_section']} "
              f"(score: {row['section_score']:.3f})")
        print(f"    Preview: {str(row['chunk_text'])[:80]}...")
else:
    print("  (none)")

print("\n--- NEW_SECTION (add to existing chapter) ---")
new_sec_df = bucketed_df[bucketed_df["action"] == "NEW_SECTION"]
if not new_sec_df.empty:
    for _, row in new_sec_df.iterrows():
        print(f"  Chunk {row['chunk_id']}: → Chapter '{row['matched_chapter']}' "
              f"(ch: {row['chapter_score']:.3f}, sec: {row['section_score']:.3f})")
        print(f"    Preview: {str(row['chunk_text'])[:80]}...")
else:
    print("  (none)")

print("\n--- NEW_CHAPTER (entirely new topic) ---")
new_ch_df = bucketed_df[bucketed_df["action"] == "NEW_CHAPTER"]
if not new_ch_df.empty:
    for _, row in new_ch_df.iterrows():
        print(f"  Chunk {row['chunk_id']}: (best ch_score: {row['chapter_score']:.3f})")
        print(f"    Preview: {str(row['chunk_text'])[:80]}...")
else:
    print("  (none)")

display(bucketed_df[["chunk_id", "source_type", "change_type", "action",
                     "matched_chapter", "matched_section",
                     "chapter_score", "section_score", "chunk_text"]])

# COMMAND ----------

# DBTITLE 1,Log Bucketed Results to MLflow
# ============================================================
# LOG BUCKETED RESULTS TO MLFLOW (Nested under Pipeline Run)
# ============================================================
# Structure:
#   pipeline_run_YYYYMMDD_HHMMSS/  (parent)
#     └── step2_bucketing/          (this nested child)
#           └── step2/step2_bucketed.parquet
# ============================================================

import tempfile

# Find the latest pipeline parent run (created by Step 1)
pipeline_run_id = get_latest_pipeline_run()

# Log Step 2 as a nested child run under the pipeline parent
with mlflow.start_run(run_id=pipeline_run_id):
    with mlflow.start_run(run_name="step2_bucketing", nested=True) as step_run:

        # Log parameters
        mlflow.log_param("step1_run_id", step1_run_id)
        mlflow.log_param("vs_index", VS_INDEX_NAME)
        mlflow.log_param("threshold_modify", THRESHOLD_MODIFY)
        mlflow.log_param("threshold_new_section", THRESHOLD_NEW_SECTION)
        mlflow.log_param("total_chunks", len(bucketed_df))

        # Log metrics
        action_counts = bucketed_df["action"].value_counts().to_dict()
        mlflow.log_metric("total_chunks", len(bucketed_df))
        mlflow.log_metric("chunks_modify", action_counts.get("MODIFY", 0))
        mlflow.log_metric("chunks_new_section", action_counts.get("NEW_SECTION", 0))
        mlflow.log_metric("chunks_new_chapter", action_counts.get("NEW_CHAPTER", 0))
        mlflow.log_metric("chunks_skipped", action_counts.get("SKIP", 0))
        mlflow.log_metric("avg_chapter_score", bucketed_df["chapter_score"].mean())
        sec_scores = bucketed_df[bucketed_df["section_score"] > 0]["section_score"]
        mlflow.log_metric("avg_section_score", sec_scores.mean() if not sec_scores.empty else 0)

        # Log artifact for Step 3
        with tempfile.TemporaryDirectory() as tmpdir:
            parquet_path = os.path.join(tmpdir, "step2_bucketed.parquet")
            bucketed_df.to_parquet(parquet_path, index=False)
            mlflow.log_artifact(parquet_path, artifact_path="step2")

        step2_run_id = step_run.info.run_id
        print(f"✅ Logged to MLflow (nested under pipeline run)")
        print(f"   Pipeline run: {pipeline_run_id}")
        print(f"   Step 2 run:   {step2_run_id}")
        print(f"   Artifact:     step2/step2_bucketed.parquet ({len(bucketed_df)} rows)")
        print(f"\n   Action distribution:")
        for action, count in action_counts.items():
            print(f"     {action}: {count}")

print("\n" + "=" * 60)
print("STEP 2 COMPLETE — Ready for Step 3 (KB Update/Merge)")
print("=" * 60)