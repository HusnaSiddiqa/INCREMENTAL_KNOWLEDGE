# Databricks notebook source
# DBTITLE 1,Install Dependencies & Config
# MAGIC %pip install python-docx --quiet

# COMMAND ----------

# DBTITLE 1,Parse DOCX - Extract Chapter/Section/Content Hierarchy
# ============================================================
# OFFLINE DOCX CHUNKER — Extract KB Hierarchy
# ============================================================
# Parses the manually-created Knowledge Base docx and extracts:
#   Chapter (Heading 1) → Section (Heading 2) → Content (paragraphs)
#
# Output table structure:
#   chapter | section | content | topics | sub_topics
# ============================================================

from docx import Document
from pathlib import Path
import re

# --- Configuration ---
DOCX_PATH = "/Volumes/your-catalog-name/your_schema/your_volume/your_kb_document.docx"  # Replace with your DOCX path
OUTPUT_TABLE = "`your-catalog-name`.`your_schema`.kb_live_table"  # Replace with your output table

print(f"Input DOCX: {DOCX_PATH}")
print(f"Output Table: {OUTPUT_TABLE}")
print()

# --- Load Document ---
doc = Document(DOCX_PATH)

# --- Extract hierarchy ---
# Strategy: Walk through all paragraphs, track heading levels
#   Heading 1 = Chapter
#   Heading 2 = Section/Topic
#   Normal text = Content under the current section

chapters = []
current_chapter = None
current_section = None
current_content = []

def flush_section():
    """Save current section content to chapters list."""
    global current_chapter, current_section, current_content
    if current_section and current_content:
        content_text = "\n\n".join(current_content)
        chapters.append({
            'chapter': current_chapter or 'Introduction',
            'section': current_section,
            'content': content_text,
        })
    elif current_chapter and not current_section and current_content:
        # Content directly under chapter (no section heading)
        chapters.append({
            'chapter': current_chapter,
            'section': current_chapter,  # Use chapter as section
            'content': "\n\n".join(current_content),
        })
    current_content = []

# --- Helper: Convert DOCX table to markdown text ---
def table_to_markdown(table):
    """Convert a python-docx Table object to markdown table format."""
    rows = []
    for row in table.rows:
        cells = [cell.text.strip().replace('\n', ' ') for cell in row.cells]
        rows.append(cells)
    if not rows:
        return ''
    # Build markdown table
    lines = []
    lines.append('| ' + ' | '.join(rows[0]) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(rows[0])) + ' |')
    for row in rows[1:]:
        # Pad row if fewer cells than header
        padded = row + [''] * (len(rows[0]) - len(row))
        lines.append('| ' + ' | '.join(padded[:len(rows[0])]) + ' |')
    return '\n'.join(lines)

# --- Iterate through document body elements (paragraphs + tables in order) ---
from docx.oxml.ns import qn
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph

for element in doc.element.body:
    if element.tag == qn('w:p'):  # Paragraph element
        para = Paragraph(element, doc)
        style_name = para.style.name.lower()
        text = para.text.strip()

        if not text:
            continue

        # Detect heading levels
        if 'heading 1' in style_name:
            flush_section()
            current_chapter = text
            current_section = None
            current_content = []
        elif 'heading 2' in style_name:
            flush_section()
            current_section = text
            current_content = []
        elif 'heading 3' in style_name:
            current_content.append(f"### {text}")
        else:
            if text:
                current_content.append(text)

    elif element.tag == qn('w:tbl'):  # Table element
        table = DocxTable(element, doc)
        table_md = table_to_markdown(table)
        if table_md:
            current_content.append(table_md)

# Flush the last section
flush_section()

# --- Summary ---
print(f"Parsed: {len(doc.paragraphs)} paragraphs")
print(f"Extracted: {len(chapters)} sections")
print(f"\nChapters found:")
seen_chapters = []
for row in chapters:
    if row['chapter'] not in seen_chapters:
        seen_chapters.append(row['chapter'])
        section_count = sum(1 for r in chapters if r['chapter'] == row['chapter'])
        print(f"  {len(seen_chapters)}. {row['chapter']} ({section_count} sections)")

# COMMAND ----------

# DBTITLE 1,Build DataFrame & Preview
import pandas as pd
import re
from collections import Counter

# Build DataFrame
kb_df = pd.DataFrame(chapters)

# --- Extract topics and sub_topics from content ---
# topics: chapter + section name combined (for vector search matching at topic level)
# sub_topics: keywords extracted from content for richer matching

# Stop words to exclude from keyword extraction
STOP_WORDS = {
    'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
    'should', 'may', 'might', 'can', 'shall', 'to', 'of', 'in', 'for',
    'on', 'with', 'at', 'by', 'from', 'as', 'into', 'through', 'during',
    'before', 'after', 'above', 'below', 'between', 'out', 'off', 'over',
    'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when',
    'where', 'why', 'how', 'all', 'each', 'every', 'both', 'few', 'more',
    'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own',
    'same', 'so', 'than', 'too', 'very', 'just', 'because', 'but', 'and',
    'or', 'if', 'while', 'about', 'up', 'down', 'that', 'this', 'these',
    'those', 'it', 'its', 'what', 'which', 'who', 'whom', 'their', 'them',
    'they', 'we', 'our', 'you', 'your', 'he', 'she', 'his', 'her', 'my',
    'me', 'us', 'also', 'like', 'use', 'used', 'using', 'uses', 'get',
    'gets', 'got', 'make', 'makes', 'made', 'one', 'two', 'new', 'way',
    'thing', 'things', 'need', 'needs', 'want', 'still', 'even', 'back',
    'well', 'much', 'many', 'take', 'come', 'see', 'know', 'work', 'works',
    'first', 'last', 'long', 'great', 'little', 'right', 'think', 'say',
}

def extract_sub_topics(content: str, top_n: int = 8) -> str:
    """Extract meaningful keywords from content for sub_topics.
    Uses frequency-based extraction of distinctive terms."""
    # Remove ### headings (structural, not content)
    clean = re.sub(r'^###\s+.+', '', content, flags=re.MULTILINE)
    
    # Extract words (2+ chars, alphanumeric + hyphens)
    words = re.findall(r'\b[a-zA-Z][a-zA-Z\-]{2,}\b', clean.lower())
    
    # Filter stop words
    words = [w for w in words if w not in STOP_WORDS and len(w) > 2]
    
    # Count frequency
    freq = Counter(words)
    
    # Also extract bigrams (two-word phrases) for richer keywords
    all_words = re.findall(r'\b[a-zA-Z][a-zA-Z\-]{2,}\b', clean)
    bigrams = []
    for i in range(len(all_words) - 1):
        w1, w2 = all_words[i].lower(), all_words[i+1].lower()
        if w1 not in STOP_WORDS and w2 not in STOP_WORDS and len(w1) > 2 and len(w2) > 2:
            bigrams.append(f"{all_words[i]} {all_words[i+1]}")
    
    bigram_freq = Counter(bigrams)
    
    # Combine: top bigrams first, then top unigrams
    top_bigrams = [phrase for phrase, _ in bigram_freq.most_common(4) if _ >= 2]
    top_unigrams = [word for word, _ in freq.most_common(20) 
                    if _ >= 2 and not any(word.lower() in bg.lower() for bg in top_bigrams)]
    
    keywords = top_bigrams + top_unigrams[:top_n - len(top_bigrams)]
    
    return ', '.join(keywords[:top_n]) if keywords else ''


def build_topic(chapter: str, section: str) -> str:
    """Build a topic string combining chapter context + section name.
    This helps with vector search matching at topic level."""
    if chapter == section:
        return chapter
    return f"{chapter} > {section}"


kb_df['topics'] = kb_df.apply(lambda r: build_topic(r['chapter'], r['section']), axis=1)
kb_df['sub_topics'] = kb_df['content'].apply(extract_sub_topics)

# Add metadata columns
kb_df['chapter_index'] = kb_df.groupby('chapter').ngroup() + 1
kb_df['section_index'] = kb_df.groupby(['chapter', 'section']).ngroup() + 1
kb_df['content_length'] = kb_df['content'].str.len()

print(f"KB DataFrame: {len(kb_df)} rows")
print(f"Chapters: {kb_df['chapter'].nunique()}")
print(f"Sections: {kb_df['section'].nunique()}")
print(f"\nContent length stats:")
print(f"  Mean: {kb_df['content_length'].mean():.0f} chars")
print(f"  Min:  {kb_df['content_length'].min()} chars")
print(f"  Max:  {kb_df['content_length'].max()} chars")
print()

# Show all chapters and sections with topics
print("\n" + "=" * 60)
print("FULL KB STRUCTURE (with topics & sub_topics)")
print("=" * 60)
for chapter_name, group in kb_df.groupby('chapter', sort=False):
    print(f"\n\U0001f4d6 {chapter_name}")
    for _, row in group.iterrows():
        print(f"   \u2514\u2500 {row['section']}")
        print(f"      Topic: {row['topics']}")
        print(f"      Sub-topics: {row['sub_topics'] or '(none)'}")
        print(f"      Content: {row['content_length']} chars")

display(kb_df[['chapter', 'section', 'topics', 'sub_topics', 'content_length']])

# COMMAND ----------

# final_kb_df

# COMMAND ----------

# DBTITLE 1,Write to Delta Table
# # ============================================================
# # WRITE TO DELTA TABLE
# # ============================================================
# # Creates the KB reference table for vector search comparison
# # Schema: chapter | section | content | chapter_index | section_index
# # ============================================================

# # Convert to Spark DataFrame — unified table with chapter + section rows
# spark_df = spark.createDataFrame(final_kb_df[['level', 'chapter', 'section', 'content', 'topics', 'sub_topics', 'embed_text', 'chapter_index', 'section_index', 'content_length']])

# # Fix: catalog uses hyphens, not underscores. Backticks required for hyphens.
# OUTPUT_TABLE = "`your-catalog-name`.your_schema.kb_sections"

# # Write to Delta table (overwrite for initial load, schema may change)
# spark_df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(OUTPUT_TABLE)


# # Verify
# row_count = spark.table(OUTPUT_TABLE).count()
# print(f"\u2713 Table created: {OUTPUT_TABLE}")
# print(f"  Rows: {row_count}")
# print(f"  Schema:")
# spark.table(OUTPUT_TABLE).printSchema()

# COMMAND ----------

# DBTITLE 1,Create Embedding Text Columns (Chapter + Section Level)
# ============================================================
# BUILD UNIFIED embed_text COLUMN (Chapter + Section rows)
# ============================================================
# Vector Search uses ONE embedding column per index.
# Solution: Both chapter-level and section-level rows in SAME table
# with a single 'embed_text' column.
#
# Chapter rows: embed_text = chapter name + all sections + keywords
#   → Level 1 matching (which chapter?)
# Section rows: embed_text = chapter + section + keywords + content
#   → Level 2 matching (which section?)
#
# 'level' column distinguishes: "chapter" vs "section"
# ============================================================

# --- Build SECTION-level rows (existing kb_df rows) ---
def build_section_embed_text(row):
    parts = []
    parts.append(f"Chapter: {row['chapter']}")
    parts.append(f"Section: {row['section']}")
    if row['sub_topics']:
        parts.append(f"Keywords: {row['sub_topics']}")
    parts.append(f"Content: {row['content']}")
    return "\n".join(parts)

kb_df['embed_text'] = kb_df.apply(build_section_embed_text, axis=1)
kb_df['level'] = 'section'

# --- Build CHAPTER-level rows (one per chapter, no content) ---
chapter_rows = []
for chapter_name, group in kb_df.groupby('chapter', sort=False):
    sections_list = group['section'].tolist()
    all_keywords = ', '.join(filter(None, group['sub_topics'].tolist()))
    
    embed_text = f"Chapter: {chapter_name}\n"
    embed_text += f"Sections: {', '.join(sections_list)}\n"
    if all_keywords:
        embed_text += f"Keywords: {all_keywords}"
    
    chapter_rows.append({
        'chapter': chapter_name,
        'section': None,
        'content': None,
        'topics': chapter_name,
        'sub_topics': all_keywords,
        'chapter_index': int(group['chapter_index'].iloc[0]),
        'section_index': 0,
        'content_length': 0,
        'embed_text': embed_text,
        'level': 'chapter',
    })

chapter_df = pd.DataFrame(chapter_rows)

# --- Combine: chapter rows + section rows ---
final_kb_df = pd.concat([chapter_df, kb_df[['chapter', 'section', 'content', 'topics', 'sub_topics', 'chapter_index', 'section_index', 'content_length', 'embed_text', 'level']]], ignore_index=True)
final_kb_df = final_kb_df.sort_values(['chapter_index', 'section_index']).reset_index(drop=True)

# --- Preview ---
print("=" * 60)
print(f"UNIFIED KB TABLE: {len(final_kb_df)} rows")
print(f"  Chapter-level rows: {len(chapter_df)} (for Level 1 matching)")
print(f"  Section-level rows: {len(kb_df)} (for Level 2 matching)")
print("=" * 60)

print("\n--- Chapter Rows (embed_text sample) ---")
for _, row in chapter_df.head(2).iterrows():
    print(f"\n  [{row['level'].upper()}] {row['chapter']}")
    print(f"  embed_text: {row['embed_text'][:150]}...")

print("\n--- Section Rows (embed_text sample) ---")
for _, row in kb_df.head(2).iterrows():
    print(f"\n  [{row['level'].upper()}] {row['chapter']} > {row['section']}")
    print(f"  embed_text: {row['embed_text'][:150]}...")

print(f"\nembed_text lengths:")
print(f"  Chapter rows: mean {chapter_df['embed_text'].str.len().mean():.0f} chars")
print(f"  Section rows: mean {kb_df['embed_text'].str.len().mean():.0f} chars")

display(final_kb_df[['level', 'chapter', 'section', 'topics', 'sub_topics', 'content_length']])

# COMMAND ----------

# DBTITLE 1,Preview Table
# kb_df.display()

# COMMAND ----------

# ============================================================
# WRITE TO DELTA TABLE
# ============================================================
# Creates the KB reference table for vector search comparison
# Schema: chapter | section | content | chapter_index | section_index
# ============================================================

# ============================================================
# AUTO-DETECT TOC & ASSIGN SORT KEYS (scalable for any DOCX)
# ============================================================
# 1. Finds "Table of Contents" chapter and parses chapter numbers
# 2. Matches chapters using string similarity
# 3. Numbers sections by document order within each chapter
# 4. Introduction -> x.0, Usage Guidelines -> last
# 5. TOC chapter -> 0 (first), unmatched chapters -> end
# ============================================================
import re
from difflib import SequenceMatcher

# --- Step 1: Auto-detect TOC chapter and parse numbered entries ---
toc_chapter_idx = None
toc_entries = {}  # {chapter_name_from_toc: toc_number}
TOC_PATTERN = re.compile(r"^(\d+)\.\s*(.+)")

for ch_idx, group in final_kb_df.groupby('chapter_index', sort=True):
    ch_rows = group[group['level'] == 'chapter']
    if len(ch_rows) > 0:
        ch_name = ch_rows.iloc[0]['chapter']
        if 'table of contents' in ch_name.lower() or ch_name.lower().strip() == 'contents':
            toc_chapter_idx = int(ch_idx)
            for _, row in group[group['level'] == 'section'].iterrows():
                m = TOC_PATTERN.match(str(row['section']))
                if m:
                    toc_entries[m.group(2).strip()] = int(m.group(1))
            break

print(f"TOC detected: {'Yes' if toc_chapter_idx else 'No'}")
if toc_entries:
    print(f"  Chapters in TOC: {len(toc_entries)}")
    for name, num in sorted(toc_entries.items(), key=lambda x: x[1]):
        print(f"    {num}. {name}")

# --- Step 2: Match chapters to TOC numbers via string similarity ---
def best_toc_match(chapter_name, toc_entries, threshold=0.6):
    """Find the best matching TOC entry for a chapter name."""
    best_num, best_score = None, 0
    for toc_name, toc_num in toc_entries.items():
        score = SequenceMatcher(None, chapter_name.lower(), toc_name.lower()).ratio()
        if score > best_score and score > threshold:
            best_score, best_num = score, toc_num
    return best_num

max_toc_num = max(toc_entries.values()) if toc_entries else 0
chapter_toc_map = {}  # chapter_index -> TOC chapter number

for ch_idx, group in final_kb_df.groupby('chapter_index', sort=True):
    ch_rows = group[group['level'] == 'chapter']
    if len(ch_rows) == 0:
        continue
    ch_name = ch_rows.iloc[0]['chapter']
    ch_idx_int = int(ch_idx)

    if ch_idx_int == toc_chapter_idx:
        chapter_toc_map[ch_idx_int] = 0  # TOC is always chapter 0
    elif toc_entries:
        toc_num = best_toc_match(ch_name, toc_entries)
        if toc_num is not None:
            chapter_toc_map[ch_idx_int] = toc_num
        else:
            # Unmatched chapters -> after the last TOC chapter
            max_toc_num += 1
            chapter_toc_map[ch_idx_int] = max_toc_num
    else:
        # No TOC found -> use sequential numbering
        chapter_toc_map[ch_idx_int] = ch_idx_int

print(f"\nChapter -> TOC mapping:")
for ci, tn in sorted(chapter_toc_map.items(), key=lambda x: x[1]):
    ch_name = final_kb_df[(final_kb_df['chapter_index'] == ci) & (final_kb_df['level'] == 'chapter')]['chapter'].iloc[0]
    print(f"  {tn}: {ch_name}")

# --- Step 3: Get document-order section positions from kb_df ---
# kb_df (from cell 3) preserves original DOCX paragraph order
section_doc_order = {}  # (chapter_name, section_name) -> position within chapter
for chapter_name, grp in kb_df.groupby('chapter', sort=False):
    for pos, (_, row) in enumerate(grp.iterrows()):
        section_doc_order[(chapter_name, row['section'])] = pos

# --- Step 4: Assign sort_keys by document order ---
final_kb_df['sort_key'] = ''
for ch_idx, group in final_kb_df.groupby('chapter_index', sort=True):
    toc_ch = chapter_toc_map.get(int(ch_idx), 0)
    ch_rows = group[group['level'] == 'chapter']

    # Get sections sorted by document order
    section_rows = group[group['level'] == 'section'].copy()
    section_rows['_doc_pos'] = section_rows.apply(
        lambda r: section_doc_order.get((r['chapter'], r['section']), 999), axis=1
    )
    section_rows = section_rows.sort_values('_doc_pos')

    # Separate special sections: Introduction (first) and Usage Guidelines (last)
    intro_mask = section_rows['section'].str.lower() == 'introduction'
    usage_mask = section_rows['section'].str.lower().str.contains('usage guideline', na=False)
    regular_mask = ~intro_mask & ~usage_mask
    regular_sections = section_rows[regular_mask]

    # Chapter-level row -> just the chapter number
    for idx in ch_rows.index:
        final_kb_df.loc[idx, 'sort_key'] = f"{toc_ch}"

    # Introduction -> x.0
    for idx in section_rows[intro_mask].index:
        final_kb_df.loc[idx, 'sort_key'] = f"{toc_ch}.0"

    # Regular sections -> x.1, x.2, ... (document order)
    for pos, idx in enumerate(regular_sections.index, start=1):
        final_kb_df.loc[idx, 'sort_key'] = f"{toc_ch}.{pos}"

    # Usage Guidelines -> always last
    last_num = len(regular_sections) + 1
    for idx in section_rows[usage_mask].index:
        final_kb_df.loc[idx, 'sort_key'] = f"{toc_ch}.{last_num}"
        last_num += 1

# Convert to Spark DataFrame
spark_df = spark.createDataFrame(final_kb_df[['level', 'chapter', 'section', 'content', 'topics', 'sub_topics', 'embed_text', 'chapter_index', 'section_index', 'content_length', 'sort_key']])

# OUTPUT_TABLE = "`your-catalog-name`.`your_schema`.kb_section_registry_updated"

# Write to Delta table (overwrite for initial load, schema may change)
spark_df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(OUTPUT_TABLE)

# Verify
row_count = spark.table(OUTPUT_TABLE).count()
print(f"\n\u2713 Table created: {OUTPUT_TABLE}")
print(f"  Rows: {row_count}")
print(f"  Schema:")
spark.table(OUTPUT_TABLE).printSchema()

# COMMAND ----------

spark.table(OUTPUT_TABLE).display()

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE `your-catalog-name`.`your_schema`.kb_draft_table AS
# MAGIC SELECT
# MAGIC      *,
# MAGIC      CAST(NULL AS STRING) AS action_type,
# MAGIC      CAST(NULL AS STRING) AS chunk_ids,
# MAGIC      CAST(NULL AS STRING) AS pipeline_run_id,
# MAGIC      CAST(NULL AS TIMESTAMP) AS created_at
# MAGIC       FROM `your-catalog-name`.`your_schema`.kb_live_table
# MAGIC  

# COMMAND ----------

KB_TABLE="`your-catalog-name`.`your_schema`.kb_live_table"  # Replace with your live table
DRAFT_TABLE="`your-catalog-name`.`your_schema`.kb_draft_table"  # Replace with your draft table

for table in [KB_TABLE, DRAFT_TABLE]:
    cols = [c.name for c in spark.table(table).schema]
    if "row_hash" not in cols:
        spark.sql(f"""
            ALTER TABLE {table}
            ADD COLUMNS (row_hash STRING COMMENT 'MD5 hash for diff comparison')
        """)
        print(f"  ✅ Added row_hash column to {table}")
    else:
        print(f"  ℹ️  row_hash already exists in {table}")

# COMMAND ----------

for table in [KB_TABLE, DRAFT_TABLE]:
    result = spark.sql(f"""
        UPDATE {table}
        SET row_hash = md5(concat(
            coalesce(level, ''),
            '||',
            coalesce(chapter, ''),
            '||',
            coalesce(section, ''),
            '||',
            coalesce(content, '')
        ))
    """)
    count = spark.sql(f"SELECT COUNT(*) as cnt FROM {table}").collect()[0]["cnt"]
    print(f"  ✅ {table}: {count} rows hashed")