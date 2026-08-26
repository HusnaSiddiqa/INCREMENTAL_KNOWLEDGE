# Databricks notebook source
# DBTITLE 1,Configuration
# ============================================================
# KB TABLE FORMATTER — CONFIGURATION
# ============================================================
# Converts a Delta table (chapter + polished_summary with ##
# section headings inline) into the kb_sections-compatible
# format — ready for Vector Search and the incremental pipeline.
#
# To reuse with a different input table:
#   1. Update INPUT_TABLE and OUTPUT_TABLE
#   2. Update COL_MAP to match the new table's column names
#   All transformation logic stays unchanged.
# ============================================================

# --- Source / Destination ---

INPUT_TABLE  = "`your-catalog-name`.`your_schema`.`kb_section_registry`"  # Replace with your input table
OUTPUT_TABLE = "`your-catalog-name`.`your_schema`.`kb_section_registry_chptr_section_live`"  # Replace with your output table

# --- Column Mapping (input column names → roles) ---
COL_MAP = {
    "chapter"    : "docx_heading",     # Top-level chapter name (revised standard topic)
    "content"    : "polished_summary", # Full text; contains ## section headings inline
    "topic_ctx"  : "topic",            # Comma-separated topic list → enriches embed_text
    "sub_topic_ctx": "sub_topics",     # Comma-separated sub-topics → chapter-level context
}

# --- Parsing Config ---
SECTION_MARKER     = "## "   # Markdown heading level that defines a section
SKIP_INTRO_SECTION = False   # True → drop '## Introduction' from section rows
                             #        (still used to enrich chapter embed_text)

# --- Chapter ordering ---
# Chapters listed here are pinned to the FRONT, in the order declared.
# All remaining chapters follow in their natural input-table row order.
# Leave empty [] to keep the original input order.
CHAPTER_PRIORITY = [
    "Table of Contents",
]

# --- Optional row filter ---
STATUS_FILTER = None   # e.g. "active" to process only active rows; None = all rows

# --- Keyword extraction ---
SUB_TOPICS_TOP_N = 8  # Max keywords extracted per section for sub_topics

print(f"Input  : {INPUT_TABLE}")
print(f"Output : {OUTPUT_TABLE}")
print(f"Marker : '{SECTION_MARKER}'  |  Skip intro: {SKIP_INTRO_SECTION}")
print(f"Filter : status = '{STATUS_FILTER}' (None = all rows)")

# COMMAND ----------

# DBTITLE 1,Transformation Functions
# ============================================================
# TRANSFORMATION FUNCTIONS
# ============================================================
import re
import hashlib
from collections import Counter


def parse_sections(content: str, marker: str = "## ") -> list:
    """
    Splits polished_summary on ## headings into (section_name, section_content) pairs.
    - Preserves ### sub-headings inline within section content.
    - Returns [(chapter_name, full_content)] if no ## headings found (fallback).
    """
    if not content:
        return []

    sections = []
    current_section = None
    current_lines   = []

    for line in content.split('\n'):
        if line.startswith(marker):
            # Flush previous section
            if current_section is not None:
                body = '\n'.join(current_lines).strip()
                if body:
                    sections.append((current_section, body))
            current_section = line[len(marker):].strip()
            current_lines   = []
        else:
            if current_section is not None:
                current_lines.append(line)

    # Flush the last section
    if current_section is not None:
        body = '\n'.join(current_lines).strip()
        if body:
            sections.append((current_section, body))

    return sections


_STOP_WORDS = {
    'the','a','an','is','are','was','were','be','been','being','have','has',
    'had','do','does','did','will','would','could','should','may','might',
    'can','shall','to','of','in','for','on','with','at','by','from','as',
    'into','through','during','before','after','above','below','between',
    'out','off','over','under','again','further','then','once','here','there',
    'when','where','why','how','all','each','every','both','few','more','most',
    'other','some','such','no','nor','not','only','own','same','so','than',
    'too','very','just','because','but','and','or','if','while','about','up',
    'down','that','this','these','those','it','its','what','which','who','whom',
    'their','them','they','we','our','you','your','he','she','his','her','my',
    'me','us','also','like','use','used','using','uses','get','gets','got',
    'make','makes','made','one','two','new','way','thing','things','need',
    'needs','want','still','even','back','well','much','many','take','come',
    'see','know','work','works','first','last','long','great','little','right',
    'think','say',
}


def extract_keywords(content: str, top_n: int = 8) -> str:
    """
    Frequency-based keyword extraction from section content.
    Returns comma-separated string of top bigrams + unigrams.
    Strips ### headings before extraction (structural, not content).
    """
    # Remove ### sub-headings (they are structural markers)
    clean = re.sub(r'^#{1,3}\s+.+', '', content, flags=re.MULTILINE)

    # Unigrams
    words = re.findall(r'\b[a-zA-Z][a-zA-Z\-]{2,}\b', clean.lower())
    words = [w for w in words if w not in _STOP_WORDS]
    freq  = Counter(words)

    # Bigrams (title-cased for readability)
    raw_words   = re.findall(r'\b[a-zA-Z][a-zA-Z\-]{2,}\b', clean)
    bigrams     = []
    for i in range(len(raw_words) - 1):
        w1, w2 = raw_words[i].lower(), raw_words[i+1].lower()
        if w1 not in _STOP_WORDS and w2 not in _STOP_WORDS:
            bigrams.append(f"{raw_words[i]} {raw_words[i+1]}")
    bigram_freq = Counter(bigrams)

    top_bigrams  = [p for p, cnt in bigram_freq.most_common(4) if cnt >= 2]
    top_unigrams = [
        w for w, _ in freq.most_common(20)
        if _ >= 2 and not any(w.lower() in bg.lower() for bg in top_bigrams)
    ]
    keywords = top_bigrams + top_unigrams[:top_n - len(top_bigrams)]
    return ', '.join(keywords[:top_n]) if keywords else ''


def build_section_embed_text(chapter: str, section: str,
                             topic_ctx: str, sub_topics: str, content: str) -> str:
    """
    Builds embed_text for a SECTION-level row.
    Format mirrors kb_sections, enriched with topic_ctx
    from the input table for richer Vector Search matching.
    """
    parts = [
        f"Chapter: {chapter}",
        f"Section: {section}",
    ]
    if topic_ctx:
        parts.append(f"Topics: {topic_ctx}")
    if sub_topics:
        parts.append(f"Keywords: {sub_topics}")
    parts.append(f"Content: {content}")
    return '\n'.join(parts)


def build_chapter_embed_text(chapter: str, sections: list,
                             topic_ctx: str, all_keywords: str) -> str:
    """
    Builds embed_text for a CHAPTER-level row.
    Lists all section names + aggregated keywords for Level 1 matching.
    """
    parts = [
        f"Chapter: {chapter}",
        f"Sections: {', '.join(sections)}",
    ]
    if topic_ctx:
        parts.append(f"Topics: {topic_ctx}")
    if all_keywords:
        parts.append(f"Keywords: {all_keywords}")
    return '\n'.join(parts)


def compute_row_hash(chapter: str, section: str, content: str) -> str:
    """MD5 hash for diff/change detection — compatible with kb_sections."""
    raw = f"{chapter or ''}|{section or ''}|{content or ''}"
    return hashlib.md5(raw.encode('utf-8')).hexdigest()


print("\u2705 Transformation functions loaded")
print("   parse_sections()          — splits ## headings from polished_summary")
print("   extract_keywords()        — frequency-based keyword extraction per section")
print("   build_section_embed_text() — section-level embed for Vector Search")
print("   build_chapter_embed_text() — chapter-level embed for Vector Search")
print("   compute_row_hash()         — MD5 for incremental diff detection")

# COMMAND ----------

# DBTITLE 1,Main Transformation — Build Chapter & Section Rows
# ============================================================
# MAIN TRANSFORMATION
# ============================================================
# For each input row:
#   1. docx_heading       → chapter
#   2. ## headings in polished_summary → sections (1 row each)
#   3. text under each ## heading      → content for that section
#   4. One chapter-level summary row per chapter
# ============================================================

import pandas as pd
from pyspark.sql import functions as F

# --- Read input ---
raw_df = spark.table(INPUT_TABLE)
if STATUS_FILTER:
    raw_df = raw_df.filter(F.col("status") == STATUS_FILTER)
    print(f"Filtered to status = '{STATUS_FILTER}'")

input_pd = raw_df.toPandas()
print(f"Input rows     : {len(input_pd)}")
print(f"Unique chapters: {input_pd[COL_MAP['chapter']].nunique()}")
print()

# ============================================================
# CHAPTER ORDER — driven by Table of Contents
# ============================================================
# The TOC chapter contains sections like "3. Data Processing..."
# We parse those numbers and map every docx_heading to its TOC number.
#   TOC chapter itself  → index 0   (sort_key 00.xx, always first)
#   Chapters listed in TOC → their TOC number (01.xx, 02.xx ...)
#   Chapters NOT in TOC   → appended after the last TOC chapter number
# ============================================================

all_chapters     = list(dict.fromkeys(input_pd[COL_MAP['chapter']].tolist()))
TOC_CHAPTER_NAME = next(
    (ch for ch in all_chapters if 'table of contents' in ch.lower()), None
)
TOC_PATTERN = re.compile(r'^(\d+)\. (.+)$')
toc_number_map = {}  # { stripped_chapter_name : toc_number }

if TOC_CHAPTER_NAME:
    toc_row_pd = input_pd[input_pd[COL_MAP['chapter']] == TOC_CHAPTER_NAME]
    if not toc_row_pd.empty:
        toc_content = (toc_row_pd.iloc[0][COL_MAP['content']] or '').strip()
        for sec_name, _ in parse_sections(toc_content, SECTION_MARKER):
            m = TOC_PATTERN.match(sec_name.strip())
            if m:
                toc_number_map[m.group(2).strip()] = int(m.group(1))

print(f"TOC chapter     : '{TOC_CHAPTER_NAME}'")
print(f"Chapters in TOC : {len(toc_number_map)}")
for name, num in sorted(toc_number_map.items(), key=lambda x: x[1]):
    print(f"  {num:2d}. {name}")
print()


def _match_to_toc(chapter_name):
    """Return TOC number for a chapter name, or None.
    Tries exact match first, then fuzzy contains (>=80% length overlap).
    """
    if chapter_name in toc_number_map:
        return toc_number_map[chapter_name]
    ch_l = chapter_name.lower()
    for toc_name, num in toc_number_map.items():
        t_l = toc_name.lower()
        shorter, longer = (ch_l, t_l) if len(ch_l) <= len(t_l) else (t_l, ch_l)
        if shorter in longer and len(shorter) / len(longer) >= 0.8:
            return num
    return None


chapter_order = {}
max_toc_num   = max(toc_number_map.values()) if toc_number_map else 0
extra_idx     = max_toc_num + 1
non_toc       = []

for ch in all_chapters:
    if TOC_CHAPTER_NAME and ch.lower() == TOC_CHAPTER_NAME.lower():
        chapter_order[ch] = 0          # TOC itself → 00.xx
        continue
    matched = _match_to_toc(ch)
    if matched is not None:
        chapter_order[ch] = matched    # e.g. 3 → 03.xx
    else:
        chapter_order[ch] = extra_idx  # not in TOC → append at end
        non_toc.append((ch, extra_idx))
        extra_idx += 1

if non_toc:
    print(f"Chapters not in TOC (appended after chapter {max_toc_num}):")
    for ch_name, idx in non_toc:
        print(f"  [{idx:02d}] {ch_name}")
    print()

# ============================================================
# EXPLODE ROWS
# ============================================================
section_rows  = []
skipped_intro = 0

for _, row in input_pd.iterrows():
    chapter       = (row[COL_MAP['chapter']]       or '').strip()
    content_raw   = (row[COL_MAP['content']]       or '').strip()
    topic_ctx     = (row[COL_MAP['topic_ctx']]     or '').strip()
    sub_topic_ctx = (row[COL_MAP['sub_topic_ctx']] or '').strip()

    sections = parse_sections(content_raw, SECTION_MARKER)
    if not sections:
        print(f"  \u26a0\ufe0f  No sections found for chapter: '{chapter[:70]}'")
        sections = [(chapter, content_raw)]

    for sec_name, sec_content in sections:
        if SKIP_INTRO_SECTION and sec_name.strip().lower() == 'introduction':
            skipped_intro += 1
            continue
        sec_keywords = extract_keywords(sec_content, top_n=SUB_TOPICS_TOP_N)
        section_rows.append({
            'level'         : 'section',
            'chapter'       : chapter,
            'section'       : sec_name,
            'content'       : sec_content,
            'topics'        : f"{chapter} > {sec_name}",
            'sub_topics'    : sec_keywords,
            '_topic_ctx'    : topic_ctx,
            '_sub_topic_ctx': sub_topic_ctx,
            'chapter_index' : chapter_order.get(chapter, 0),
            'content_length': len(sec_content),
        })

section_df = pd.DataFrame(section_rows)
section_df['section_index'] = section_df.groupby('chapter').cumcount() + 1
section_df['embed_text'] = section_df.apply(
    lambda r: build_section_embed_text(
        r['chapter'], r['section'], r['_topic_ctx'], r['sub_topics'], r['content']
    ), axis=1
)

# --- Chapter-level rows (one per chapter) ---
chapter_rows = []
for chapter_name, grp in section_df.groupby('chapter', sort=False):
    ch_sub_topics = grp['_sub_topic_ctx'].iloc[0] or ', '.join(
        filter(None, grp['sub_topics'].tolist())
    )
    chapter_rows.append({
        'level'         : 'chapter',
        'chapter'       : chapter_name,
        'section'       : None,
        'content'       : None,
        'topics'        : chapter_name,
        'sub_topics'    : ch_sub_topics[:600],
        '_topic_ctx'    : grp['_topic_ctx'].iloc[0],
        '_sub_topic_ctx': '',
        'chapter_index' : grp['chapter_index'].iloc[0],
        'section_index' : 0,
        'content_length': 0,
        'embed_text'    : build_chapter_embed_text(
            chapter_name, grp['section'].tolist(),
            grp['_topic_ctx'].iloc[0], ch_sub_topics[:400]
        ),
    })

chapter_df = pd.DataFrame(chapter_rows)

OUTPUT_COLS = [
    'level', 'chapter', 'section', 'content',
    'topics', 'sub_topics', 'embed_text',
    'chapter_index', 'section_index', 'content_length'
]
final_df = (
    pd.concat([chapter_df[OUTPUT_COLS], section_df[OUTPUT_COLS]], ignore_index=True)
    .sort_values(['chapter_index', 'section_index'])
    .reset_index(drop=True)
)

final_df['row_hash'] = final_df.apply(
    lambda r: compute_row_hash(r['chapter'], r['section'], r['content']), axis=1
)

# sort_key: "00.00" = TOC chapter, "00.01" = TOC sections,
#           "01.00" = Chapter 1 row, "01.01" = its first section, etc.
final_df['sort_key'] = final_df.apply(
    lambda r: f"{int(r['chapter_index']):02d}.{int(r['section_index']):02d}", axis=1
)

# --- Summary ---
print(f"\u2705 Transformation complete")
print(f"   Chapter rows : {len(chapter_df)}")
print(f"   Section rows : {len(section_df)} (skipped intro: {skipped_intro})")
print(f"   Total rows   : {len(final_df)}")
print()
print(f"{'sort_key':<10} {'Chapter':<52} {'Sections':>6}")
print('-' * 70)
for idx_val, grp in final_df[final_df['level'] == 'section'].groupby('chapter_index'):
    ch_key   = f"{int(idx_val):02d}.xx"
    ch_label = grp['chapter'].iloc[0]
    print(f"{ch_key:<10} {ch_label[:51]:<52} {len(grp):>6}")

# COMMAND ----------

# DBTITLE 1,Preview — Structure & Sample Rows
# ============================================================
# PREVIEW
# ============================================================
# Drill-down view: shows chapter → section tree with metadata
# ============================================================

print("=" * 70)
print("KB STRUCTURE PREVIEW")
print("=" * 70)
for ch_name, grp in final_df.groupby('chapter', sort=False):
    ch_row  = grp[grp['level'] == 'chapter']
    sec_rows = grp[grp['level'] == 'section']
    print(f"\n\U0001f4d6 [{grp['chapter_index'].iloc[0]}] {ch_name}")
    print(f"   sub_topics  : {(ch_row['sub_topics'].iloc[0] or '')[:100]}...")
    for _, r in sec_rows.iterrows():
        kw_preview = (r['sub_topics'] or '')[:60]
        print(f"   \u2514\u2500 [{r['section_index']:02d}] {r['section'][:60]}")
        print(f"         keywords  : {kw_preview}")
        print(f"         content   : {r['content_length']:,} chars")

print("\n" + "=" * 70)

# Full table preview
display(
    final_df[['sort_key', 'level', 'chapter', 'section', 'topics', 'sub_topics',
              'content_length', 'chapter_index', 'section_index']]
)

# COMMAND ----------

final_df.display()

# COMMAND ----------

OUTPUT_TABLE

# COMMAND ----------

# DBTITLE 1,Write to Delta Table
# ============================================================
# WRITE TO DELTA TABLE (OVERWRITE — idempotent)
# ============================================================
# Schema matches kb_sections exactly:
#   level, chapter, section, content, topics, sub_topics,
#   embed_text, chapter_index, section_index, content_length, row_hash
#
# Row hash enables downstream Step 3 (Incremental_KB_Step3_Update)
# to detect exactly which sections changed between runs.
# ============================================================

FINAL_COLS = [
    'sort_key',
    'level', 'chapter', 'section', 'content',
    'topics', 'sub_topics', 'embed_text',
    'chapter_index', 'section_index', 'content_length', 'row_hash'
]

spark_df = spark.createDataFrame(final_df[FINAL_COLS])

(
    spark_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(OUTPUT_TABLE)
)

# --- Verify ---
result = spark.table(OUTPUT_TABLE)
row_count = result.count()

print(f"\u2705 Table written: {OUTPUT_TABLE}")
print(f"   Total rows    : {row_count}")
print(f"   Chapter rows  : {result.filter('level = \"chapter\"').count()}")
print(f"   Section rows  : {result.filter('level = \"section\"').count()}")
print()
result.printSchema()

print("\nSample embed_text (first section row):")
sample = result.filter('level = \"section\"').limit(1).collect()[0]
print(sample['embed_text'])

# COMMAND ----------

# %sql
# CREATE TABLE or REPLACE `your-catalog-name`.`your_schema`.OUTPUT_TABLE AS
# SELECT
#     *,
#     CAST(NULL AS STRING) AS action_type,
#     CAST(NULL AS STRING) AS chunk_ids,
#     CAST(NULL AS STRING) AS pipeline_run_id,
#     CAST(NULL AS TIMESTAMP) AS created_at
# FROM `your-catalog-name`.`your_schema`.{OUTPUT_TABLE}