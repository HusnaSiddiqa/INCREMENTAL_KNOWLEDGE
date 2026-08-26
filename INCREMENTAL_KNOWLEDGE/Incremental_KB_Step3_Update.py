# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,Setup & Install Dependencies
# ============================================================
# INCREMENTAL KB — STEP 3: FORMAT & UPDATE KNOWLEDGE BASE
# ============================================================
# This notebook:
#   1. Loads bucketed chunks from Step 2 (MLflow)
#   2. Detects content type (business rules, technical, process, reference)
#   3. Formats each chunk using type-specific templates via LLM
#   4. Applies updates to kb_sections:
#      - MODIFY → merges new knowledge into existing section
#      - NEW_SECTION → adds formatted section to existing chapter
#      - NEW_CHAPTER → creates new chapter + sections
#   5. Syncs Vector Search index & logs to MLflow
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
import requests
import time
import tempfile
import pandas as pd
from datetime import datetime
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

# LLM endpoint config (from kb_registry.json via %run ./config)
# WORKSPACE_URL and LLM_ENDPOINT come from config
TOKEN = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
WORKSPACE_URL = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiUrl().get()
CLAUDE_ENDPOINT = f"{WORKSPACE_URL}/serving-endpoints/{LLM_ENDPOINT}/invocations"

HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type": "application/json"
}

print("=" * 60)
print("INCREMENTAL KB — STEP 3: FORMAT & UPDATE KB")
print("=" * 60)

# COMMAND ----------

# DBTITLE 1,Content Type Detection & Templates
# ============================================================
# CONTENT TYPE DETECTION & FORMATTING TEMPLATES
# ============================================================
# Each content type has a template that tells the LLM how to
# structure the content for the KB.
# ============================================================

# --- Content Type Templates ---
CONTENT_TEMPLATES = {
    "business_rules": {
        "description": "Business rules, KPIs, metrics, data definitions",
        "triggers": ["excel", "kpi", "metric", "calculation", "business rule", "formula"],
        "template": """Format this knowledge as a BUSINESS RULE / KPI entry:

## [Name of the Rule/KPI]
**Definition:** Plain English explanation of what this measures or does

**Key Tables & Fields:**
- `catalog.schema.table` → `column_name` (what it represents)

**Calculation:**
```
formula or SQL logic here
```

**Business Logic:**
- Condition A → Result X
- Condition B → Result Y

**Example:** One concrete scenario showing how this works

**Notes:** Any caveats or edge cases"""
    },
    
    "technical": {
        "description": "Technical documentation, tools, configurations, platform features",
        "triggers": ["sql_code", "databricks", "cluster", "compute", "genie", "mlflow", "pipeline", "technical", "configuration", "api"],
        "template": """Format this knowledge as TECHNICAL DOCUMENTATION:

## [Feature/Tool Name]
**What:** One-line plain English summary (explain like I'm new to the team)

**How It Works:**
Step-by-step explanation in simple terms

**Configuration:**
- Setting 1: value (why this matters)
- Setting 2: value (when to change)

**Best Practices:**
- Do X because Y
- Avoid Z because W

**Common Issues:**
- Problem → Solution

**Related:** Links to related topics in the KB"""
    },
    
    "process": {
        "description": "Processes, workflows, instructions, how-tos",
        "triggers": ["text_instructions", "process", "workflow", "steps", "procedure", "how to"],
        "template": """Format this knowledge as a PROCESS / WORKFLOW:

## [Process Name]
**Purpose:** Why this process exists (one sentence)

**Prerequisites:**
- What you need before starting

**Steps:**
1. First action (with detail)
2. Second action
3. Third action

**Important Notes:**
- Critical caveat or tip
- Common mistake to avoid

**Owner/Contact:** Team or person responsible"""
    },
    
    "reference": {
        "description": "Glossary terms, definitions, reference material",
        "triggers": ["glossary", "definition", "term", "reference", "concept"],
        "template": """Format this knowledge as a REFERENCE entry:

## [Term/Concept]
**Definition:** Clear, concise explanation

**Context:** When/where this applies in our work

**Related Terms:** Other concepts that connect to this

**Example:** How this is used in practice"""
    }
}


def detect_content_type(row: dict) -> str:
    """
    Detect content type based on source_type, topics, and chunk text.
    Returns: 'business_rules', 'technical', 'process', or 'reference'
    """
    source_type = str(row.get("source_type", "")).lower()
    topics = str(row.get("assigned_topics", "")).lower()
    chunk_text = str(row.get("chunk_text", "")).lower()[:500]
    combined = f"{source_type} {topics} {chunk_text}"
    
    # Score each content type by trigger matches
    scores = {}
    for ctype, config in CONTENT_TEMPLATES.items():
        score = sum(1 for trigger in config["triggers"] if trigger in combined)
        scores[ctype] = score
    
    # Return highest scoring type, default to 'technical'
    best_type = max(scores, key=scores.get)
    return best_type if scores[best_type] > 0 else "technical"


print("✅ Content type templates loaded:")
for ctype, config in CONTENT_TEMPLATES.items():
    print(f"   {ctype}: {config['description']}")

# COMMAND ----------

# DBTITLE 1,LLM Content Formatter
# ============================================================
# LLM CONTENT FORMATTER
# ============================================================
# Uses Claude to format raw chunks according to their content
# type template. Also handles MODIFY (merge) operations.
# ============================================================

def call_claude(system_prompt: str, user_prompt: str, max_retries: int = 3) -> str:
    """Call Claude endpoint and return text response."""
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "max_tokens": 4096,
        "temperature": 0.2
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(CLAUDE_ENDPOINT, headers=HEADERS, json=payload, timeout=90)
            response.raise_for_status()
            result = response.json()
            if "choices" in result:
                return result["choices"][0]["message"]["content"].strip()
            elif "content" in result:
                return result["content"][0]["text"].strip()
            return str(result)
        except requests.exceptions.HTTPError as e:
            if response.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            return f"ERROR: HTTP {response.status_code}"
        except Exception as e:
            return f"ERROR: {str(e)[:200]}"
    return "ERROR: Max retries exceeded"


def format_new_content(chunk_text: str, content_type: str, context: dict = None) -> str:
    """
    Format a raw chunk into structured KB content using the appropriate template.
    """
    template = CONTENT_TEMPLATES[content_type]["template"]
    
    system_prompt = """You are a knowledge base content formatter. 
Your job is to take raw knowledge and restructure it according to the provided template.
Rules:
1. Follow the template structure exactly
2. Keep all factual information from the source
3. Write clearly and concisely — explain for someone new to the team
4. If information for a template section is not available, write "(Not specified)" — don't invent
5. Return ONLY the formatted content, no preamble"""
    
    user_prompt = f"""TEMPLATE TO FOLLOW:
{template}

---
RAW KNOWLEDGE TO FORMAT:
{chunk_text}

---
Format this knowledge according to the template above. Return only the formatted content."""
    
    if context:
        user_prompt += f"\n\nADDITIONAL CONTEXT:\nChapter: {context.get('chapter', 'N/A')}\nSection: {context.get('section', 'N/A')}\nTopics: {context.get('topics', 'N/A')}"
    
    return call_claude(system_prompt, user_prompt)


def format_modify_content(existing_content: str, new_chunk: str, content_type: str) -> str:
    """
    Merge new knowledge into existing section content.
    Preserves existing info, adds new info in the right place.
    """
    template = CONTENT_TEMPLATES[content_type]["template"]
    
    system_prompt = """You are a knowledge base content merger.
Your job is to ADD new knowledge into an existing section WITHOUT losing any existing information.
Rules:
1. KEEP all existing content intact — never remove or shorten existing information
2. ADD the new knowledge in the appropriate place within the existing structure
3. If new info overlaps with existing, merge them (don't duplicate)
4. Maintain the same formatting template structure
5. If new info adds a new sub-point, add it under the right heading
6. Return the COMPLETE updated section content"""
    
    user_prompt = f"""EXISTING SECTION CONTENT:
{existing_content}

---
NEW KNOWLEDGE TO ADD:
{new_chunk}

---
TEMPLATE STRUCTURE FOR REFERENCE:
{template}

---
Merge the new knowledge into the existing section. Keep ALL existing content, add the new info in the right place. Return the complete updated section."""
    
    return call_claude(system_prompt, user_prompt)


print("✅ LLM Content Formatter ready")
print("   Functions: format_new_content(), format_modify_content()")

# COMMAND ----------

# DBTITLE 1,Load Step 2 Bucketed Results
# ============================================================
# LOAD STEP 2 BUCKETED RESULTS FROM MLFLOW
# ============================================================

def load_step2_results() -> pd.DataFrame:
    """Load bucketed chunks from the latest Step 2 run (nested under pipeline parent)."""
    pipeline_run_id = get_latest_pipeline_run()
    
    # Find step2 child run under the pipeline parent
    experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT)
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{pipeline_run_id}' AND tags.mlflow.runName = 'step2_bucketing'",
        order_by=["start_time DESC"],
        max_results=1
    )
    
    if runs.empty:
        raise ValueError("No Step 2 run found under the latest pipeline run")
    
    run_id = runs.iloc[0]["run_id"]
    print(f"Loading from Step 2 run: {run_id}")
    
    artifact_uri = f"runs:/{run_id}/{STEP2_ARTIFACT}"
    local_path = mlflow.artifacts.download_artifacts(artifact_uri)
    
    df = pd.read_parquet(local_path)
    print(f"✅ Loaded {len(df)} bucketed chunks")
    print(f"   Actions: {dict(df['action'].value_counts())}")
    return df, pipeline_run_id


bucketed_df, pipeline_run_id = load_step2_results()
display(bucketed_df[["chunk_id", "action", "matched_chapter", "matched_section", 
                     "chapter_score", "section_score"]].head(10))

# COMMAND ----------

# DBTITLE 1,Create Draft Table — Full Copy of Live KB
# ============================================================
# CREATE DRAFT TABLE — FULL COPY OF LIVE KB
# ============================================================
# Strategy: Copy the ENTIRE live table to draft, then apply
# changes to the draft. This gives two complete versions:
#   - kb_sections       = current production (unchanged)
#   - kb_sections_draft = new version with updates applied
#
# Benefits:
#   - Easy to diff two complete tables side-by-side
#   - Draft is a fully consistent KB (can be queried/tested)
#   - On approval: just swap draft → live + VS sync
#   - action_type column marks what changed (NULL = unchanged)
# ============================================================

# Check if draft table already exists — skip creation if so
try:
    spark.sql(f"DESCRIBE {DRAFT_TABLE}").limit(0).collect()
    draft_exists = True
except:
    draft_exists = False

if draft_exists:
    row_count = spark.sql(f"SELECT COUNT(*) as cnt FROM {DRAFT_TABLE}").collect()[0]["cnt"]
    print(f"ℹ️  Draft table already exists: {DRAFT_TABLE}")
    print(f"   Rows: {row_count} — skipping creation")
else:
    spark.sql(f"""
        CREATE TABLE {DRAFT_TABLE} AS
        SELECT * FROM {KB_TABLE}
    """)
    
    # Reset action tracking columns for fresh run
    spark.sql(f"""
        UPDATE {DRAFT_TABLE}
        SET action_type = NULL,
            chunk_ids = NULL,
            pipeline_run_id = NULL,
            created_at = NULL
    """)
    
    row_count = spark.sql(f"SELECT COUNT(*) as cnt FROM {DRAFT_TABLE}").collect()[0]["cnt"]
    print(f"✅ Draft table created: {DRAFT_TABLE}")
    print(f"   Copied {row_count} rows from live table")
    print(f"   Changes will be applied here (action_type marks what changed)")
    print(f"   NULL action_type = unchanged, MODIFY/NEW_SECTION/NEW_CHAPTER = changed")

# COMMAND ----------

# DBTITLE 1,Execute MODIFY — Update Existing Sections
# ============================================================
# MODIFY — Merge new knowledge into existing sections
# ============================================================
# GROUPED approach: Multiple chunks targeting the same section
# are merged in ONE LLM call to avoid:
#   - Multiple LLM calls for the same section (cost + time)
#   - Content drift from sequential merges
#   - Redundant table writes
#
# Flow:
#   1. Group MODIFY chunks by (chapter, section)
#   2. For each section: combine all chunks → ONE LLM merge call
#   3. Single UPDATE per section
# ============================================================

# Ensure tracking columns exist in draft table (may be missing if created from a source without them)
_existing_cols = {r['col_name'] for r in spark.sql(f"DESCRIBE {DRAFT_TABLE}").select('col_name').collect()}
_required_cols = [("action_type", "STRING"), ("chunk_ids", "STRING"),
                  ("pipeline_run_id", "STRING"), ("created_at", "TIMESTAMP")]
_missing = [(n, t) for n, t in _required_cols if n not in _existing_cols]
if _missing:
    cols_ddl = ", ".join(f"{n} {t}" for n, t in _missing)
    spark.sql(f"ALTER TABLE {DRAFT_TABLE} ADD COLUMNS ({cols_ddl})")
    print(f"  \u2139\ufe0f Added missing columns: {[n for n, _ in _missing]}")

modify_chunks = bucketed_df[bucketed_df["action"] == "MODIFY"].copy()
modify_results = []

print("=" * 60)
print(f"MODIFY: Updating {len(modify_chunks)} chunks across sections")
print("=" * 60)

if not modify_chunks.empty:
    # Group chunks by target section
    grouped = modify_chunks.groupby(["matched_chapter", "matched_section"])
    print(f"  Grouped into {len(grouped)} unique sections\n")
    
    for (chapter, section), group_df in grouped:
        chunk_ids = group_df["chunk_id"].tolist()
        print(f"  [{chapter} > {section}] ({len(group_df)} chunks: {chunk_ids})")
        
        # Fetch existing content
        safe_ch = chapter.replace("'", "''")
        safe_sec = section.replace("'", "''")
        existing = spark.sql(f"""
            SELECT content, topics, sub_topics, embed_text
            FROM {KB_TABLE}
            WHERE chapter = '{safe_ch}' AND section = '{safe_sec}' AND level = 'section'
        """).toPandas()
        
        if existing.empty:
            print(f"    ⚠️ Section not found, treating as NEW_SECTION")
            for cid in chunk_ids:
                modify_results.append({"chunk_id": cid, "status": "fallback_new_section", "action": "NEW_SECTION"})
            continue
        
        existing_content = str(existing.iloc[0]["content"] or "")
        
        # Combine all chunks for this section into one block
        combined_new_knowledge = "\n\n---\n\n".join(
            f"[Chunk {row['chunk_id']}]:\n{str(row['chunk_text'])}"
            for _, row in group_df.iterrows()
        )
        
        # Detect content type from first chunk
        content_type = detect_content_type(group_df.iloc[0])
        print(f"    Content type: {content_type}")
        
        # ONE LLM call to merge all new knowledge into existing section
        if existing_content.strip():
            updated_content = format_modify_content(existing_content, combined_new_knowledge, content_type)
        else:
            updated_content = format_new_content(combined_new_knowledge, content_type,
                                                 context={"chapter": chapter, "section": section})
        
        if updated_content.startswith("ERROR"):
            print(f"    ⚠️ LLM error: {updated_content[:80]}")
            for cid in chunk_ids:
                modify_results.append({"chunk_id": cid, "status": "error", "error": updated_content})
            continue
        
        # UPDATE the existing row in DRAFT table with merged content
        safe_content = updated_content.replace("'", "''")
        new_embed_text = f"Chapter: {chapter}\nSection: {section}\nTopics: {existing.iloc[0]['topics']}\nContent: {updated_content[:500]}"
        safe_embed = new_embed_text.replace("'", "''")
        chunk_ids_json = json.dumps(chunk_ids)
        
        spark.sql(f"""
            UPDATE {DRAFT_TABLE}
            SET content = '{safe_content}',
                embed_text = '{safe_embed}',
                content_length = {len(updated_content)},
                action_type = 'MODIFY',
                chunk_ids = '{chunk_ids_json}',
                pipeline_run_id = '{pipeline_run_id}',
                created_at = current_timestamp()
            WHERE chapter = '{safe_ch}' AND section = '{safe_sec}' AND level = 'section'
        """)
        
        print(f"    ✅ Updated ({len(existing_content)} → {len(updated_content)} chars)")
        for cid in chunk_ids:
            modify_results.append({
                "chunk_id": cid,
                "status": "success",
                "chapter": chapter,
                "section": section,
                "old_length": len(existing_content),
                "new_length": len(updated_content)
            })

print(f"\n✅ MODIFY complete: {sum(1 for r in modify_results if r['status'] == 'success')}/{len(modify_chunks)} successful")

# COMMAND ----------

# DBTITLE 1,Execute NEW_SECTION — Add to Existing Chapter
# ============================================================
# NEW_SECTION — Add new sections to existing chapters
# ============================================================
# LLM-DRIVEN approach:
#   1. Group all NEW_SECTION chunks by matched_chapter
#   2. For each chapter: send ALL chunks to LLM
#   3. LLM decides how many sections to create and which chunks
#      belong together (some chunks may combine into one section)
#   4. LLM returns section names + formatted content for each
#   5. Insert section rows into kb_sections
# ============================================================

# Ensure tracking columns exist in draft table (may be missing if created from a source without them)
_existing_cols = {r['col_name'] for r in spark.sql(f"DESCRIBE {DRAFT_TABLE}").select('col_name').collect()}
_required_cols = [("action_type", "STRING"), ("chunk_ids", "STRING"),
                  ("pipeline_run_id", "STRING"), ("created_at", "TIMESTAMP")]
_missing = [(n, t) for n, t in _required_cols if n not in _existing_cols]
if _missing:
    cols_ddl = ", ".join(f"{n} {t}" for n, t in _missing)
    spark.sql(f"ALTER TABLE {DRAFT_TABLE} ADD COLUMNS ({cols_ddl})")
    print(f"  ℹ️ Added missing columns: {[n for n, _ in _missing]}")

new_section_chunks = bucketed_df[bucketed_df["action"] == "NEW_SECTION"].copy()
# Include any MODIFY fallbacks
fallback_ids = [r["chunk_id"] for r in modify_results if r.get("action") == "NEW_SECTION"]
fallback_chunks = bucketed_df[bucketed_df["chunk_id"].isin(fallback_ids)]
new_section_chunks = pd.concat([new_section_chunks, fallback_chunks]).drop_duplicates(subset="chunk_id")

new_section_results = []

print("=" * 60)
print(f"NEW_SECTION: Processing {len(new_section_chunks)} chunks for existing chapters")
print("=" * 60)

if not new_section_chunks.empty:
    # Group by target chapter
    grouped = new_section_chunks.groupby("matched_chapter")
    print(f"  Grouped into {len(grouped)} chapters\n")
    
    for chapter, group_df in grouped:
        chunk_ids = group_df["chunk_id"].tolist()
        print(f"  Chapter: '{chapter}' ({len(group_df)} chunks: {chunk_ids})")
        
        # Get existing sections for context
        safe_ch = chapter.replace("'", "''")
        existing_sections = spark.sql(f"""
            SELECT section, topics FROM {KB_TABLE}
            WHERE chapter = '{safe_ch}' AND level = 'section'
            ORDER BY section_index
        """).toPandas()
        existing_section_names = existing_sections["section"].tolist()
        
        # Build chunk summaries for LLM
        chunks_for_llm = "\n\n---\n\n".join(
            f"[Chunk {row['chunk_id']}] (Topics: {row.get('assigned_topics', 'N/A')}):\n{str(row['chunk_text'])[:1500]}"
            for _, row in group_df.iterrows()
        )
        
        # Detect content type from first chunk
        content_type = detect_content_type(group_df.iloc[0])
        template = CONTENT_TEMPLATES[content_type]["template"]
        
        # Ask LLM to organize chunks into sections
        organize_prompt = f"""You are organizing new knowledge into sections for a knowledge base chapter.

CHAPTER: {chapter}
EXISTING SECTIONS (do NOT duplicate these): {existing_section_names}
CONTENT FORMAT TEMPLATE:\n{template}

---
NEW KNOWLEDGE CHUNKS TO ORGANIZE:
{chunks_for_llm}

---
INSTRUCTIONS:
1. Decide how many NEW sections to create from these chunks
2. Chunks about the same topic should be COMBINED into ONE section
3. Chunks about different topics should be SEPARATE sections
4. Do NOT create sections that overlap with existing ones: {existing_section_names}
5. For each section, provide a name and formatted content following the template

Return JSON array:
[
  {{
    "section_name": "Concise Section Name",
    "chunk_ids": [0, 1],
    "content": "## Section Name\n**What:** ...formatted content following template..."
  }},
  ...
]

Return ONLY the JSON array, no other text."""
        
        response = call_claude(
            "You organize knowledge base sections. Return valid JSON array only.",
            organize_prompt
        )
        
        if response.startswith("ERROR"):
            print(f"    ⚠️ LLM error: {response[:80]}")
            for cid in chunk_ids:
                new_section_results.append({"chunk_id": cid, "status": "error", "error": response})
            continue
        
        # Parse LLM response — robust extraction of JSON from LLM output
        def _fix_json_newlines(text):
            """Escape raw newlines inside JSON string values (LLMs often forget to escape them)."""
            result = []
            in_string = False
            escape_next = False
            for char in text:
                if escape_next:
                    result.append(char)
                    escape_next = False
                elif char == '\\':
                    result.append(char)
                    escape_next = True
                elif char == '"' and not escape_next:
                    in_string = not in_string
                    result.append(char)
                elif char == '\n' and in_string:
                    result.append('\\n')
                else:
                    result.append(char)
            return ''.join(result)

        def _extract_json_array(text):
            """Extract JSON array from LLM response, handling markdown fences and raw newlines."""
            import re
            text = text.strip()
            # Strip markdown code fences — use first/last approach for robustness
            first_fence = text.find('```')
            last_fence = text.rfind('```')
            if first_fence != -1 and last_fence > first_fence:
                inner = text[first_fence + 3:last_fence]
                # Strip language tag (json, JSON, etc.)
                inner = inner.lstrip()
                if inner.lower().startswith('json'):
                    inner = inner[4:]
                text = inner.strip()
            # Try direct parse first
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
            # Fix unescaped newlines inside JSON strings and retry
            try:
                fixed = _fix_json_newlines(text)
                return json.loads(fixed)
            except json.JSONDecodeError:
                pass
            # Find first [ ... last ] in the text
            first_bracket = text.find('[')
            last_bracket = text.rfind(']')
            if first_bracket != -1 and last_bracket > first_bracket:
                candidate = text[first_bracket:last_bracket + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass
                # Fix newlines in bracket-extracted candidate
                try:
                    fixed = _fix_json_newlines(candidate)
                    return json.loads(fixed)
                except json.JSONDecodeError:
                    pass
                # Remove trailing commas before ] or }
                candidate = re.sub(r',\s*([\]\}])', r'\1', _fix_json_newlines(candidate))
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass
            return None

        sections_plan = _extract_json_array(response)
        if sections_plan is None:
            print(f"    ⚠️ Could not parse LLM JSON — using fallback single section")
            # Fallback: treat all chunks as one section with LLM content
            sections_plan = [{
                "section_name": f"New Section",
                "chunk_ids": chunk_ids,
                "content": response
            }]
        
        print(f"    LLM decided: {len(sections_plan)} new section(s)")
        
        # Get next section_index and chapter_index
        max_idx = spark.sql(f"""
            SELECT COALESCE(MAX(section_index), 0) as max_idx
            FROM {KB_TABLE} WHERE chapter = '{safe_ch}'
        """).collect()[0]["max_idx"]
        
        ch_idx = spark.sql(f"""
            SELECT chapter_index FROM {KB_TABLE}
            WHERE chapter = '{safe_ch}' AND level = 'chapter'
        """).collect()[0]["chapter_index"]
        
        # Insert each section the LLM created
        for sec_plan in sections_plan:
            max_idx += 1
            section_name = sec_plan.get("section_name", f"Section {max_idx}")
            formatted_content = sec_plan.get("content", "")
            sec_chunk_ids = sec_plan.get("chunk_ids", [])
            
            # Build metadata
            section_topics = f"{chapter} > {section_name}"
            sub_topics = ", ".join(set(
                str(group_df[group_df['chunk_id'].isin(sec_chunk_ids)].get('assigned_sub_topics', '')).strip()
                for _ in [1]
            ))
            embed_text = f"Chapter: {chapter}\nSection: {section_name}\nTopics: {section_topics}\nContent: {formatted_content[:500]}"
            
            # Escape for SQL
            safe_section = section_name.replace("'", "''")
            safe_content = formatted_content.replace("'", "''")
            safe_embed = embed_text.replace("'", "''")
            safe_topics = section_topics.replace("'", "''")
            safe_sub = sub_topics.replace("'", "''")
            
            sec_chunk_ids_json = json.dumps(sec_chunk_ids)
            spark.sql(f"""
                INSERT INTO {DRAFT_TABLE}
                (level, chapter, section, content, topics, sub_topics, embed_text,
                 chapter_index, section_index, content_length,
                 action_type, chunk_ids, pipeline_run_id, created_at)
                VALUES (
                    'section', '{safe_ch}', '{safe_section}', '{safe_content}',
                    '{safe_topics}', '{safe_sub}', '{safe_embed}',
                    {ch_idx}, {max_idx}, {len(formatted_content)},
                    'NEW_SECTION', '{sec_chunk_ids_json}', '{pipeline_run_id}', current_timestamp()
                )
            """)
            
            print(f"    ✅ '{section_name}' (chunks: {sec_chunk_ids}, {len(formatted_content)} chars)")
            for cid in sec_chunk_ids:
                new_section_results.append({
                    "chunk_id": cid,
                    "status": "success",
                    "chapter": chapter,
                    "section": section_name,
                    "content_length": len(formatted_content)
                })

print(f"\n✅ NEW_SECTION complete: {sum(1 for r in new_section_results if r['status'] == 'success')}/{len(new_section_chunks)} chunks processed")

# COMMAND ----------

bucketed_df.display()

# COMMAND ----------

# DBTITLE 1,Execute NEW_CHAPTER — Create Chapter + Sections
# ============================================================
# NEW_CHAPTER — Create new chapter with sections
# ============================================================
# Flow:
#   Step A: Get a topic for each chunk via LLM
#   Step B: Standardize topics — group similar ones into standard topics
#           Standard topic = Chapter name
#           Individual topics = Section names
#   Step C: Process ONE standard topic (chapter) at a time —
#           send all its chunks to LLM for formatting
#   Step D: Insert chapter row + section rows
# ============================================================

new_chapter_chunks = bucketed_df[bucketed_df["action"] == "NEW_CHAPTER"].copy()
new_chapter_results = []

print("=" * 60)
print(f"NEW_CHAPTER: Processing {len(new_chapter_chunks)} chunks")
print("=" * 60)

if not new_chapter_chunks.empty:
    
    # ---------------------------------------------------------
    # CHECK: Do chunks have pre-existing source hierarchy?
    # If source_chapter/source_section are populated (from registry
    # chapter_name or from a structured chunker like docx),
    # skip LLM Steps A/B and use the hierarchy directly.
    # ---------------------------------------------------------
    has_source_structure = (
        'source_chapter' in new_chapter_chunks.columns
        and 'source_section' in new_chapter_chunks.columns
        and new_chapter_chunks['source_chapter'].notna().all()
        and (new_chapter_chunks['source_chapter'] != '').all()
    )
    
    if has_source_structure:
        print("\n─── Source hierarchy detected — using structure from registry/chunker ───")
        
        # ---------------------------------------------------------
        # FLAT HIERARCHY CHECK: If source_chapter == source_section
        # for ALL chunks (docx with only H1, no H2), collapse into
        # a single chapter using chapter_name from file_contexts.
        # ---------------------------------------------------------
        is_flat_hierarchy = (new_chapter_chunks['source_chapter'] == new_chapter_chunks['source_section']).all()
        single_source_file = new_chapter_chunks['source_file'].nunique() == 1
        
        if is_flat_hierarchy and single_source_file:
            src_file = new_chapter_chunks['source_file'].iloc[0]
            # Look up chapter_name from CHUNKING_FILE_CONTEXTS
            override_chapter = None
            for pattern, ctx in CHUNKING_FILE_CONTEXTS.items():
                if pattern in src_file or src_file == pattern:
                    override_chapter = ctx.get('chapter_name') if isinstance(ctx, dict) else None
                    break
            
            if not override_chapter:
                # Derive from filename: "Product_Name_KB_Chapter.docx" → "Product Name"
                import re
                override_chapter = src_file.replace('.docx', '').replace('.pdf', '').replace('_', ' ')
                override_chapter = re.sub(r'\b(KB|Chapter|Doc|Document)\b', '', override_chapter, flags=re.IGNORECASE).strip()
                override_chapter = re.sub(r'\s+', ' ', override_chapter).strip()
            
            print(f"  ⚠️ Flat hierarchy detected (source_chapter == source_section)")
            print(f"  → Collapsing into single chapter: '{override_chapter}'")
            print(f"  → Individual values become sections")
            
            # Build ONE chapter with all source_section values as sections
            chapter_plan = [{
                "chapter_name": override_chapter,
                "sections": [
                    {
                        "section_topic": row["source_section"],
                        "chunk_ids": [row["chunk_id"]]
                    }
                    for _, row in new_chapter_chunks.iterrows()
                ]
            }]
        else:
            # Normal multi-level hierarchy: group by source_chapter
            chapter_plan = []
            for chapter_name, chapter_group in new_chapter_chunks.groupby('source_chapter', sort=False):
                sections = []
                for section_name, sec_group in chapter_group.groupby('source_section', sort=False):
                    sections.append({
                        "section_topic": section_name,
                        "chunk_ids": sec_group["chunk_id"].tolist()
                    })
                chapter_plan.append({
                    "chapter_name": chapter_name,
                    "sections": sections
                })
        
        print(f"  Chapters: {len(chapter_plan)}")
        for cp in chapter_plan:
            print(f"    📖 {cp['chapter_name']} ({len(cp['sections'])} sections)")
            for s in cp['sections'][:3]:
                print(f"       └─ {s['section_topic']} (chunks: {s['chunk_ids']})")
            if len(cp['sections']) > 3:
                print(f"       ... and {len(cp['sections']) - 3} more sections")
        
        new_chapter_chunks["chunk_keywords"] = new_chapter_chunks.get("chunking_context", "")
    
    else:
        # ---------------------------------------------------------
        # STEP A: Get a topic for each chunk (LLM-based)
        # ---------------------------------------------------------
        print("\n─── Step A: Generating topics per chunk ───")
    
    chunk_topics = []
    for idx, row in (new_chapter_chunks.iterrows() if not has_source_structure else []):
        chunk_text = str(row["chunk_text"])[:1500]
        
        # Include chunking context for better topic generation
        chunk_context = str(row.get('chunking_context', CHUNKING_KB_DESCRIPTION))
        
        topic_response = call_claude(
            "You generate concise topic names for knowledge chunks. Return JSON only.",
            f"""What is the specific topic of this knowledge chunk?

CONTEXT: {chunk_context}

Rules for topic name:
- 4-7 words maximum, be concise
- Focus on the SPECIFIC concept, not generic wrapper text
- Good: "Pipeline Scheduling and Triggers", "Role-Based Access Control Setup", "Data Validation Rules Engine"
- Bad: "A Comprehensive Overview of the Data Pipeline Scheduling and Configuration System" (too long, too generic)
- The topic should clearly identify what this chunk teaches in a standalone way

Return JSON: {{"topic": "concise topic name (4-7 words)", "keywords": "comma separated keywords"}}

CHUNK:
{chunk_text}

Return ONLY JSON."""
        )
        
        try:
            if topic_response.startswith("```"):
                topic_response = topic_response.split("```")[1]
                if topic_response.startswith("json"):
                    topic_response = topic_response[4:]
            topic_info = json.loads(topic_response)
            topic = topic_info.get("topic", f"Topic {row['chunk_id']}")
            keywords = topic_info.get("keywords", "")
        except:
            topic = str(row.get("assigned_topics", f"Topic {row['chunk_id']}"))
            keywords = str(row.get("assigned_sub_topics", ""))
        
        chunk_topics.append({
            "chunk_id": row["chunk_id"],
            "topic": topic,
            "keywords": keywords
        })
        print(f"  Chunk {row['chunk_id']}: → {topic}")
    
    if not has_source_structure:
        new_chapter_chunks["chunk_topic"] = [ct["topic"] for ct in chunk_topics]
        new_chapter_chunks["chunk_keywords"] = [ct["keywords"] for ct in chunk_topics]
    
    if not has_source_structure:
        # ---------------------------------------------------------
        # STEP B: Standardize topics — group similar into chapters
        # ---------------------------------------------------------
        print("\n─── Step B: Standardizing topics into chapters ───")
        
        all_topics = [ct["topic"] for ct in chunk_topics]
    
        # Include chunking context for better chapter naming
        kb_context = CHUNKING_KB_DESCRIPTION
        file_context = ""
        if new_chapter_chunks["source_file"].nunique() == 1:
            src_file = new_chapter_chunks["source_file"].iloc[0]
            for pattern, ctx in CHUNKING_FILE_CONTEXTS.items():
                if pattern in src_file or src_file == pattern:
                    file_context = ctx.get('context', '') if isinstance(ctx, dict) else ctx
                    break
        
        standardize_response = call_claude(
        "You standardize and group similar topics into a knowledge base hierarchy. Return valid JSON only.",
        f"""You are organizing topics into a knowledge base chapter/section hierarchy.

KB CONTEXT: {kb_context}
SOURCE CONTEXT: {file_context}

Here are individual topics extracted from knowledge chunks:
{json.dumps(all_topics, indent=2)}

Group similar/related topics under ONE standard topic name.
The standard topic will become a CHAPTER name.
The individual topics will become SECTION names within that chapter.

Rules for CHAPTER names:
1. 3-5 words that clearly convey the subject area
2. Include the product/domain reference when it helps clarity (e.g., "Delta Lake Table Optimization" not just "Optimization")
3. A reader should understand what the chapter covers without needing additional context
4. Don't be too generic ("Setup") or too specific ("Step 3 of Pipeline Creation")
5. Good examples: "Authentication and Access Control", "Streaming Ingestion Patterns", "Model Registry and Versioning"

Rules for SECTION names:
1. 3-6 words, concise and specific
2. Drop redundant product prefixes — the chapter already provides context
3. Good: "Cluster Autoscaling Policies", "Token Refresh Flow", "Batch vs Streaming Modes"
4. Bad: "Delta Lake Table Optimization Cluster Autoscaling Configuration and Policies" (too long, redundant with chapter)

Grouping rules:
1. If topics are clearly about the same broad subject, group them under one chapter
2. If a topic is unique/unrelated, it becomes its own chapter with one section
3. Aim for 3-8 sections per chapter (split large groups, merge tiny ones)

Return JSON:
[
  {{
    "chapter_name": "Clear Descriptive Chapter Name",
    "sections": [
      {{"section_topic": "Concise Section Name", "chunk_ids": [0, 1]}},
      {{"section_topic": "Another Section Name", "chunk_ids": [3]}}
    ]
  }},
  ...
]

Chunk IDs and their topics:
{json.dumps([{'chunk_id': ct['chunk_id'], 'topic': ct['topic']} for ct in chunk_topics], indent=2)}

Return ONLY JSON array."""
    )
    
        # Parse standardized structure
        try:
            if standardize_response.startswith("```"):
                standardize_response = standardize_response.split("```")[1]
                if standardize_response.startswith("json"):
                    standardize_response = standardize_response[4:]
            chapter_plan = json.loads(standardize_response)
        except Exception as e:
            print(f"  ⚠️ Parse error: {e}. Falling back to one chapter per topic.")
            chapter_plan = [
                {"chapter_name": ct["topic"], "sections": [{"section_topic": ct["topic"], "chunk_ids": [ct["chunk_id"]]}]}
                for ct in chunk_topics
            ]
    
        print(f"\n  Standardized into {len(chapter_plan)} chapter(s):")
        for cp in chapter_plan:
            print(f"    📖 {cp['chapter_name']}")
            for s in cp["sections"]:
                print(f"       └─ {s['section_topic']} (chunks: {s['chunk_ids']})")
    
    # ---------------------------------------------------------
    # STEP C & D: Process one chapter at a time, format & insert
    # ---------------------------------------------------------
    print("\n─── Step C/D: Formatting & inserting ───")
    
    max_ch_idx = spark.sql(f"""
        SELECT COALESCE(MAX(chapter_index), 0) as max_idx FROM {KB_TABLE}
    """).collect()[0]["max_idx"]
    
    for chapter_info in chapter_plan:
        max_ch_idx += 1
        chapter_name = chapter_info["chapter_name"]
        sections = chapter_info["sections"]
        
        print(f"\n  Creating chapter: '{chapter_name}' ({len(sections)} sections)")
        
        # Insert chapter-level row
        all_keywords = ", ".join(set(
            kw.strip()
            for s in sections
            for cid in s["chunk_ids"]
            for kw in str(new_chapter_chunks[new_chapter_chunks["chunk_id"] == cid]["chunk_keywords"].values[0] if len(new_chapter_chunks[new_chapter_chunks["chunk_id"] == cid]) > 0 else "").split(",")
            if kw.strip()
        ))[:300]
        
        section_names = [s["section_topic"] for s in sections]
        chapter_embed = f"Chapter: {chapter_name}\nSections: {', '.join(section_names)}\nKeywords: {all_keywords[:200]}"
        safe_ch_name = chapter_name.replace("'", "''")
        safe_ch_embed = chapter_embed.replace("'", "''")
        safe_keywords = all_keywords[:200].replace("'", "''")
        
        all_chapter_chunk_ids = [cid for s in sections for cid in s["chunk_ids"]]
        ch_chunk_ids_json = json.dumps(all_chapter_chunk_ids)
        spark.sql(f"""
            INSERT INTO {DRAFT_TABLE}
            (level, chapter, section, content, topics, sub_topics, embed_text,
             chapter_index, section_index, content_length,
             action_type, chunk_ids, pipeline_run_id, created_at)
            VALUES (
                'chapter', '{safe_ch_name}', NULL, NULL,
                '{safe_ch_name}', '{safe_keywords}', '{safe_ch_embed}',
                {max_ch_idx}, 0, 0,
                'NEW_CHAPTER', '{ch_chunk_ids_json}', '{pipeline_run_id}', current_timestamp()
            )
        """)
        print(f"    ✅ Chapter row inserted (draft)")
        
        # Process each section (one LLM call per section)
        for sec_idx, sec_info in enumerate(sections, start=1):
            section_topic = sec_info["section_topic"]
            sec_chunk_ids = sec_info["chunk_ids"]
            
            # Gather all chunks for this section
            sec_chunks = new_chapter_chunks[new_chapter_chunks["chunk_id"].isin(sec_chunk_ids)]
            combined_text = "\n\n---\n\n".join(
                str(row["chunk_text"]) for _, row in sec_chunks.iterrows()
            )
            
            # Detect content type and format
            content_type = detect_content_type(sec_chunks.iloc[0]) if not sec_chunks.empty else "technical"
            formatted = format_new_content(
                combined_text, content_type,
                context={"chapter": chapter_name, "section": section_topic}
            )
            
            if formatted.startswith("ERROR"):
                print(f"    ⚠️ Section '{section_topic}' format error, using raw text")
                formatted = combined_text
            
            # Use section_topic as the section name
            section_name = section_topic
            section_topics_str = f"{chapter_name} > {section_name}"
            section_embed = f"Chapter: {chapter_name}\nSection: {section_name}\nTopics: {section_topics_str}\nContent: {formatted[:500]}"
            
            safe_sec = section_name.replace("'", "''")
            safe_content = formatted.replace("'", "''")
            safe_sec_embed = section_embed.replace("'", "''")
            safe_sec_topics = section_topics_str.replace("'", "''")
            sec_keywords = ", ".join(set(
                kw.strip()
                for _, row in sec_chunks.iterrows()
                for kw in str(row.get("chunk_keywords", "")).split(",")
                if kw.strip()
            ))[:200]
            safe_sub = sec_keywords.replace("'", "''")
            
            sec_cids_json = json.dumps(sec_chunk_ids)
            spark.sql(f"""
                INSERT INTO {DRAFT_TABLE}
                (level, chapter, section, content, topics, sub_topics, embed_text,
                 chapter_index, section_index, content_length,
                 action_type, chunk_ids, pipeline_run_id, created_at)
                VALUES (
                    'section', '{safe_ch_name}', '{safe_sec}', '{safe_content}',
                    '{safe_sec_topics}', '{safe_sub}', '{safe_sec_embed}',
                    {max_ch_idx}, {sec_idx}, {len(formatted)},
                    'NEW_CHAPTER', '{sec_cids_json}', '{pipeline_run_id}', current_timestamp()
                )
            """)
            
            print(f"    ✅ Section '{section_name}' (chunks: {sec_chunk_ids}, {len(formatted)} chars)")
            for cid in sec_chunk_ids:
                new_chapter_results.append({
                    "chunk_id": cid,
                    "status": "success",
                    "chapter": chapter_name,
                    "section": section_name
                })

print(f"\n✅ NEW_CHAPTER complete: {len(new_chapter_results)} sections created across {len(chapter_plan) if new_chapter_chunks.any().any() else 0} chapter(s)")

# COMMAND ----------

# DBTITLE 1,Review Draft & Log to MLflow
# ============================================================
# REVIEW DRAFT TABLE & LOG TO MLFLOW
# ============================================================
# No VS sync here — updates are in the DRAFT table for review.
# VS sync happens AFTER user approves via the App UI.
# ============================================================

# Compile results summary
all_results = {
    "modify": modify_results,
    "new_section": new_section_results,
    "new_chapter": new_chapter_results
}

total_success = sum(
    1 for results in all_results.values()
    for r in results if r.get("status") == "success"
)
total_errors = sum(
    1 for results in all_results.values()
    for r in results if r.get("status") == "error"
)

# Log to MLflow (nested under pipeline run)
with mlflow.start_run(run_id=pipeline_run_id):
    with mlflow.start_run(run_name="step3_update", nested=True) as step_run:
        mlflow.log_param("total_chunks_processed", len(bucketed_df))
        mlflow.log_param("draft_table", DRAFT_TABLE)
        mlflow.log_param("output_mode", "draft_for_review")
        
        mlflow.log_metric("modify_success", sum(1 for r in modify_results if r.get("status") == "success"))
        mlflow.log_metric("modify_errors", sum(1 for r in modify_results if r.get("status") == "error"))
        mlflow.log_metric("new_section_success", sum(1 for r in new_section_results if r.get("status") == "success"))
        mlflow.log_metric("new_section_errors", sum(1 for r in new_section_results if r.get("status") == "error"))
        mlflow.log_metric("new_chapter_success", len(new_chapter_results))
        mlflow.log_metric("total_success", total_success)
        mlflow.log_metric("total_errors", total_errors)
        
        # Log results as artifact
        with tempfile.TemporaryDirectory() as tmpdir:
            results_path = os.path.join(tmpdir, "step3_results.json")
            with open(results_path, "w") as f:
                json.dump(all_results, f, indent=2, default=str)
            mlflow.log_artifact(results_path, artifact_path="step3")
        
        step3_run_id = step_run.info.run_id

# Show draft table contents
print("\n" + "=" * 60)
print("STEP 3 COMPLETE — Draft Ready for Review")
print("=" * 60)
print(f"\n  Pipeline run: {pipeline_run_id}")
print(f"  Step 3 run:   {step3_run_id}")
print(f"  Draft table:  {DRAFT_TABLE}")
print(f"\n  Pending drafts:")
print(f"    MODIFY:      {sum(1 for r in modify_results if r.get('status') == 'success')} sections updated")
print(f"    NEW_SECTION: {sum(1 for r in new_section_results if r.get('status') == 'success')} sections added")
print(f"    NEW_CHAPTER: {len(new_chapter_results)} sections created")
print(f"    Errors:      {total_errors}")
print(f"\n  ⭐ Next step: Review & approve via App UI")
print(f"     Approved rows will be promoted to {KB_TABLE} + VS index synced")

# Display ONLY changed rows in draft (action_type is NOT NULL)
print("\n" + "-" * 60)
print("CHANGES IN DRAFT (rows that differ from live):")
print("-" * 60)
display(
    spark.sql(f"""
        SELECT action_type, chapter, section, content_length, 
               chunk_ids, created_at
        FROM {DRAFT_TABLE}
        WHERE action_type IS NOT NULL
        ORDER BY action_type, chapter, section_index
    """)
)

# Summary comparison
live_count = spark.sql(f"SELECT COUNT(*) as cnt FROM {KB_TABLE}").collect()[0]["cnt"]
draft_count = spark.sql(f"SELECT COUNT(*) as cnt FROM {DRAFT_TABLE}").collect()[0]["cnt"]
changed_count = spark.sql(f"SELECT COUNT(*) as cnt FROM {DRAFT_TABLE} WHERE action_type IS NOT NULL").collect()[0]["cnt"]

print(f"\n  Table comparison:")
print(f"    Live table:   {live_count} rows")
print(f"    Draft table:  {draft_count} rows ({draft_count - live_count} new rows added)")
print(f"    Changed rows: {changed_count} (action_type IS NOT NULL)")