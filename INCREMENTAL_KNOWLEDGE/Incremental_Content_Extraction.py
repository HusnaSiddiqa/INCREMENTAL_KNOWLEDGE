# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,Configuration & Imports
# ============================================================
# INCREMENTAL CONTENT EXTRACTION
# ============================================================
# This notebook extracts ONLY new/changed content from:
#   1. OneNote → Power Automate triggers on every update, stores full content
#                with date. We diff latest capture vs previous capture.
#   2. Emails → Directly fetch new emails for the date range (last week).
#                Each email is new content — no diffing needed.
#
# Output: Clean delta content ready for Chunking → Vector Search → KB Update
# Schedule: Runs weekly (or as needed)
# ============================================================

import difflib
import hashlib
import re
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import *
from datetime import datetime, timedelta

# --- All config comes from %run ./config (Cell 4) ---
# Provides: DELTA_CSV_INPUT_PATH, DELTA_CSV_OUTPUT_PATH,
#           FROM_REFERENCE_DATE, TO_REFERENCE_DATE, KB_ID, etc.

print("Imports loaded. Run Cell 4 for production extraction.")

# COMMAND ----------

# DBTITLE 1,MODULE 1: OneNote Delta Extraction (Paragraph-Level Diff)
# ============================================================
# MODULE 1: ONENOTE DELTA EXTRACTION (SCALABLE)
# ============================================================
# Logic:
#   1. Get the LAST record from previous week (one per page) → baseline
#   2. Get ALL current week captures, ordered by date
#   3. Use LAG() window function to pair each row with its previous row
#   4. Apply paragraph-level diff on each pair → extract only delta
#
# Scalable: Uses Spark window functions, no per-page loops for data fetching
# ============================================================

from pyspark.sql.window import Window


# Number of surrounding paragraphs to include as context with each diff
CONTEXT_WINDOW = 2  # Adjust: 1-2 paragraphs before/after the change


def normalize_text(text: str) -> str:
    """
    Normalizes text to avoid false positives from whitespace/formatting differences.
    Steps:
        1. Normalize line endings (\r\n → \n)
        2. Split into paragraphs (by 2+ blank lines)
        3. Within each paragraph: collapse all whitespace (spaces, tabs, single \n) 
           into single spaces → treats internal line wrapping as irrelevant
        4. Rejoin paragraphs with double newline
    
    Result: Only ACTUAL content differences are detected, not formatting/spacing.
    """
    # Normalize line endings
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    
    # Split into paragraphs (2+ newlines = paragraph boundary)
    paragraphs = re.split(r'\n{2,}', text.strip())
    
    # Normalize each paragraph internally:
    # - Collapse all whitespace (newlines, tabs, multiple spaces) into single space
    # - Strip leading/trailing whitespace
    normalized_paragraphs = []
    for para in paragraphs:
        # Replace any whitespace sequence (including single \n) with single space
        cleaned = re.sub(r'\s+', ' ', para).strip()
        if cleaned:  # Skip empty paragraphs
            normalized_paragraphs.append(cleaned)
    
    # Rejoin with double newline (paragraph separator)
    return '\n\n'.join(normalized_paragraphs)


def extract_onenote_delta(previous_content: str, current_content: str, source_id: str = None, context_window: int = CONTEXT_WINDOW) -> list:
    """
    Compares previous OneNote capture with current capture.
    Returns ONLY the new or modified paragraphs WITH surrounding context.
    
    The context_window parameter controls how many paragraphs before/after
    the diff are included — so downstream pipeline knows WHAT the change is about.
    
    Example output:
        diff: "Cap: 25% for premium tier"
        context_before: ["Business Rule: Volume Discount"]  ← tells you what this belongs to
        context_after: ["Approval: Manager sign-off for discounts > 15%"]
    """
    if not previous_content or previous_content.strip() == "":
        # No baseline — everything is new
        return [{
            "change_type": "NEW",
            "new_text": current_content,
            "old_text": None,
            "context_before": [],
            "context_after": [],
            "source_id": source_id,
            "extracted_at": datetime.now().isoformat()
        }]
    
    # NORMALIZE both texts before comparing (removes whitespace noise)
    prev_normalized = normalize_text(previous_content)
    curr_normalized = normalize_text(current_content)
    
    # Split into paragraphs (by blank lines — 2+ consecutive newlines)
    # Each block between blank lines = one logical paragraph/section
    prev_paragraphs = [p.strip() for p in re.split(r'\n{2,}', prev_normalized) if p.strip()]
    curr_paragraphs = [p.strip() for p in re.split(r'\n{2,}', curr_normalized) if p.strip()]
    
    # Use SequenceMatcher for paragraph-level comparison
    matcher = difflib.SequenceMatcher(None, prev_paragraphs, curr_paragraphs)
    
    delta_chunks = []
    
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            continue  # SKIP unchanged content
        
        # Grab N paragraphs BEFORE the change (from current content for context)
        ctx_start = max(0, j1 - context_window)
        context_before = curr_paragraphs[ctx_start:j1]
        
        # Grab N paragraphs AFTER the change
        ctx_end = min(len(curr_paragraphs), j2 + context_window)
        context_after = curr_paragraphs[j2:ctx_end]
        
        if tag == 'replace':
            delta_chunks.append({
                "change_type": "MODIFIED",
                "new_text": "\n".join(curr_paragraphs[j1:j2]),
                "old_text": "\n".join(prev_paragraphs[i1:i2]),
                "context_before": context_before,
                "context_after": context_after,
                "source_id": source_id,
                "extracted_at": datetime.now().isoformat()
            })
        
        elif tag == 'insert':
            delta_chunks.append({
                "change_type": "NEW",
                "new_text": "\n".join(curr_paragraphs[j1:j2]),
                "old_text": None,
                "context_before": context_before,
                "context_after": context_after,
                "source_id": source_id,
                "extracted_at": datetime.now().isoformat()
            })
        
        elif tag == 'delete':
            # For deletes, use prev_paragraphs for context
            del_ctx_start = max(0, i1 - context_window)
            del_ctx_after = min(len(prev_paragraphs), i2 + context_window)
            delta_chunks.append({
                "change_type": "DELETED",
                "new_text": None,
                "old_text": "\n".join(prev_paragraphs[i1:i2]),
                "context_before": prev_paragraphs[del_ctx_start:i1],
                "context_after": prev_paragraphs[i2:del_ctx_after],
                "source_id": source_id,
                "extracted_at": datetime.now().isoformat()
            })
    
    return delta_chunks


def process_onenote_captures(captures_table: str, start_date: str, end_date: str) -> list:
    """
    Scalable sequential cumulative diff using Spark window functions.
    
    Steps:
        1. Filter by date range and group by SOURCE
        2. For each source, get the LAST record from previous week (baseline)
        3. Union baseline with current week's captures
        4. Use LAG() to pair each row with its previous row (within same source)
        5. Apply paragraph-level diff on each pair
    
    Expected table schema (CSV/Excel from SharePoint):
        - source (STRING): Which OneNote page/section/topic this came from
        - capture_date (DATE/STRING): When Power Automate captured this
        - content (STRING): Full page content at time of capture
    """
    captures_df = spark.read.table(captures_table)
    
    # --- Step 1: Get last record per SOURCE from previous week (baseline) ---
    prev_week_window = Window.partitionBy("source").orderBy(F.col("capture_date").desc())
    
    baseline_df = (
        captures_df
        .filter(F.col("capture_date") < start_date)
        .withColumn("rn", F.row_number().over(prev_week_window))
        .filter("rn = 1")
        .drop("rn")
        .withColumn("is_baseline", F.lit(True))
    )
    
    # --- Step 2: Get current week captures — LAST record per date per source ---
    # Multiple captures per day? Take only the last one (final state for that day)
    daily_window = Window.partitionBy("source", "capture_date").orderBy(F.col("capture_date").desc())
    
    current_week_df = (
        captures_df
        .filter(
            (F.col("capture_date") >= start_date) & 
            (F.col("capture_date") <= end_date)
        )
        .withColumn("daily_rn", F.row_number().over(daily_window))
        .filter("daily_rn = 1")  # Keep only last record per date
        .drop("daily_rn")
        .withColumn("is_baseline", F.lit(False))
    )
    
    # --- Step 3: Union and apply LAG() within each source ---
    combined_df = baseline_df.unionByName(current_week_df)
    
    # Sequential window: partition by SOURCE, order by date
    seq_window = Window.partitionBy("source").orderBy("capture_date")
    
    paired_df = (
        combined_df
        .withColumn("prev_content", F.lag("content").over(seq_window))
        .withColumn("prev_date", F.lag("capture_date").over(seq_window))
        .filter(F.col("is_baseline") == False)  # Only process current week rows
    )
    
    # --- Step 4: Collect paired rows and apply diff ---
    paired_rows = paired_df.select(
        "source", "capture_date", "content", "prev_content", "prev_date"
    ).collect()
    
    all_deltas = []
    comparisons = 0
    
    for row in paired_rows:
        source = row["source"]
        current_content = row["content"]
        previous_content = row["prev_content"]  # None if first ever capture
        current_date = str(row["capture_date"])
        prev_date = str(row["prev_date"]) if row["prev_date"] else "none (first time)"
        
        # Apply paragraph-level diff
        deltas = extract_onenote_delta(
            previous_content=previous_content or "",
            current_content=current_content,
            source_id=f"onenote_{source}"
        )
        
        # Tag with comparison metadata
        for d in deltas:
            d["diff_pair"] = f"{prev_date} → {current_date}"
            d["source"] = source
        
        all_deltas.extend(deltas)
        comparisons += 1
    
    print(f"OneNote Delta Extraction Complete:")
    print(f"  Sources with activity: {paired_df.select('source').distinct().count()}")
    print(f"  Sequential comparisons: {comparisons}")
    print(f"  Delta chunks extracted: {len(all_deltas)}")
    print(f"    NEW:      {sum(1 for d in all_deltas if d['change_type'] == 'NEW')}")
    print(f"    MODIFIED: {sum(1 for d in all_deltas if d['change_type'] == 'MODIFIED')}")
    print(f"    DELETED:  {sum(1 for d in all_deltas if d['change_type'] == 'DELETED')}")
    
    return all_deltas


print("Module 1 loaded (Scalable Sequential Diff — partitioned by source + date).")

# COMMAND ----------

# DBTITLE 1,MODULE 2: Email Hash-Based Deduplication
# ============================================================
# MODULE 2: EMAIL - DIRECT FETCH FOR DATE RANGE
# ============================================================
# How it works:
#   - Power Automate captures emails and writes to SharePoint/Delta
#   - We directly fetch emails for the last week (date range)
#   - Each email IS new content — no diffing needed
#   - Just clean the noise (signatures, greetings) and pass through
#   - Hashing as safety net to avoid reprocessing if job reruns
# ============================================================

def generate_email_hash(sender: str, subject: str, body: str, timestamp: str) -> str:
    """
    Generates a unique hash for an email.
    Used as safety net to avoid reprocessing on job reruns.
    """
    content = f"{sender}|{subject}|{body}|{timestamp}"
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def strip_email_noise(email_body: str) -> str:
    """
    Removes noise from email body:
    - Signatures
    - Greetings (Hi/Hello/Dear)
    - Disclaimers
    - Forwarded/quoted content markers
    """
    lines = email_body.split('\n')
    clean_lines = []
    
    # Common patterns to skip
    skip_patterns = [
        'sent from my',
        'confidentiality notice',
        'this email and any attachments',
        '---original message---',
        '---------- forwarded message',
        'from:', 'to:', 'cc:', 'subject:',  # quoted headers in replies
    ]
    
    greeting_patterns = ['hi ', 'hello ', 'dear ', 'hey ']
    signature_patterns = ['regards,', 'thanks,', 'best,', 'cheers,', 'sincerely,']
    
    hit_signature = False
    
    for line in lines:
        line_lower = line.strip().lower()
        
        # Skip if we've hit the signature block
        if any(line_lower.startswith(sig) for sig in signature_patterns):
            hit_signature = True
            continue
        
        if hit_signature:
            continue
        
        # Skip greeting line
        if any(line_lower.startswith(g) for g in greeting_patterns):
            continue
        
        # Skip noise patterns
        if any(pattern in line_lower for pattern in skip_patterns):
            continue
        
        # Keep the line
        if line.strip():
            clean_lines.append(line.strip())
    
    return '\n'.join(clean_lines)


def process_emails_for_date_range(emails_table: str, start_date: str, end_date: str) -> list:
    """
    Fetches emails for the given date range and cleans them.
    Each email in the date range is treated as NEW content.
    
    Expected table schema:
        - sender (STRING): Email sender
        - subject (STRING): Email subject
        - body (STRING): Email body content
        - received_date (DATE/STRING): When the email was received
    
    Parameters:
        emails_table: Delta table with captured emails
        start_date: Start of date range (YYYY-MM-DD)
        end_date: End of date range (YYYY-MM-DD)
    
    Returns:
        List of cleaned email content chunks
    """
    # Fetch emails for the date range
    emails_df = spark.read.table(emails_table).filter(
        (F.col("received_date") >= start_date) & (F.col("received_date") <= end_date)
    ).toPandas()
    
    if emails_df.empty:
        print(f"No emails found for {start_date} to {end_date}")
        return []
    
    # Process each email
    email_chunks = []
    
    for _, row in emails_df.iterrows():
        # Clean the email body
        clean_body = strip_email_noise(str(row.get('body', '')))
        
        if not clean_body.strip():
            continue  # Skip if nothing useful after cleaning
        
        # Generate hash (safety net for reruns)
        email_hash = generate_email_hash(
            sender=str(row.get('sender', '')),
            subject=str(row.get('subject', '')),
            body=str(row.get('body', '')),
            timestamp=str(row.get('received_date', ''))
        )
        
        email_chunks.append({
            "change_type": "NEW",
            "new_text": clean_body,
            "old_text": None,
            "source_id": f"email_{email_hash[:12]}",
            "email_hash": email_hash,
            "source_metadata": {
                "sender": str(row.get('sender', '')),
                "subject": str(row.get('subject', '')),
                "received_date": str(row.get('received_date', ''))
            },
            "extracted_at": datetime.now().isoformat()
        })
    
    print(f"Email Processing Complete:")
    print(f"  Emails fetched for {start_date} to {end_date}: {len(emails_df)}")
    print(f"  Emails with useful content: {len(email_chunks)}")
    print(f"  Emails skipped (empty after cleaning): {len(emails_df) - len(email_chunks)}")
    
    return email_chunks


print("Module 2 (Email Direct Fetch) loaded.")

# COMMAND ----------

# DBTITLE 1,PRODUCTION RUN: Execute Incremental Extraction
# ============================================================
# PRODUCTION: Read CSV → Process → Write Output CSV
# ============================================================
# For each page:
#   - Baseline = last captured record as of FROM_REFERENCE_DATE
#   - Current  = last captured record as of TO_REFERENCE_DATE
#   - Diff those two snapshots → extract changes
#
# Grouped by: source + page
# ============================================================

import pandas as pd
import re
import difflib
import hashlib
from datetime import datetime

# --- Load shared config (paths from kb_registry.json) ---
%run ./config

# --- INPUT / OUTPUT PATHS (from registry) ---
INPUT_CSV = DELTA_CSV_INPUT_PATH    # Raw Power Automate captures (Inputs volume)
OUTPUT_CSV = DELTA_CSV_OUTPUT_PATH   # Diffed delta output (Output volume)

# --- Read input CSV ---
df = pd.read_csv(INPUT_CSV)
print(f"Input CSV loaded: {len(df)} rows")
print(f"Columns: {list(df.columns)}")
print(f"Sources: {df['source'].unique().tolist()}")
print()

# --- Parse dates ---
df['captured_date'] = pd.to_datetime(df['CapturedOn'], format='mixed', dayfirst=False)

from_date = pd.to_datetime(FROM_REFERENCE_DATE)
to_date = pd.to_datetime(TO_REFERENCE_DATE)

print(f"Comparing: {FROM_REFERENCE_DATE} → {TO_REFERENCE_DATE}")
print()

# --- Determine source type ---
if 'page' not in df.columns:
    print("⚠️  No 'page' column found. Using 'source' column as page identifier.")
    df['page'] = df['source']
    df['source_type'] = df['source'].apply(
        lambda x: 'email' if str(x).lower().startswith('email_') else 'onenote'
    )
else:
    df['source_type'] = df['source'].str.lower()

# Split by source type
onenote_df = df[df['source_type'] == 'onenote'].copy()
email_df = df[df['source_type'] == 'email'].copy()

all_deltas = []

# ============================================================
# ONENOTE: Diff per page between from_date and to_date
# ============================================================
if not onenote_df.empty:
    pages = onenote_df['page'].unique()
    print("=" * 60)
    print(f"PROCESSING ONENOTE — {len(pages)} pages")
    print("=" * 60)
    
    for page_name in pages:
        page_df = onenote_df[onenote_df['page'] == page_name].sort_values('captured_date')
        
        # Last record ON from_reference_date
        from_records = page_df[page_df['captured_date'].dt.date == from_date.date()]
        # Last record ON to_reference_date
        to_records = page_df[page_df['captured_date'].dt.date == to_date.date()]
        
        if from_records.empty and to_records.empty:
            print(f"\n  Page: {page_name} | No records on either date — skipping")
            continue
        
        if to_records.empty:
            print(f"\n  Page: {page_name} | No record on {TO_REFERENCE_DATE} — skipping")
            continue
        
        current_row = to_records.iloc[-1]
        curr_content = str(current_row['Content'])
        
        if from_records.empty:
            # No record on from_date — treat all content as NEW
            prev_content = ""
            print(f"\n  Page: {page_name} | No record on {FROM_REFERENCE_DATE} — all content treated as NEW")
        else:
            baseline_row = from_records.iloc[-1]
            prev_content = str(baseline_row['Content'])
            print(f"\n  Page: {page_name} | {FROM_REFERENCE_DATE} → {TO_REFERENCE_DATE}")
        
        # Skip if content is identical
        if prev_content == curr_content:
            print(f"    ✓ no changes")
            continue
        
        # Extract paragraph-level diff
        deltas = extract_onenote_delta(
            previous_content=prev_content,
            current_content=curr_content,
            source_id=page_name,
            context_window=CONTEXT_WINDOW
        )
        
        if deltas:
            print(f"    {len(deltas)} changes detected")
            for d in deltas:
                d['source'] = 'onenote'
                d['page'] = page_name
                d['source_type'] = 'onenote'
                d['diff_pair'] = f"{FROM_REFERENCE_DATE} → {TO_REFERENCE_DATE}"
                d['date'] = TO_REFERENCE_DATE
            all_deltas.extend(deltas)
        else:
            print(f"    ✓ no changes")

# ============================================================
# EMAIL: Each email between from/to dates is new content
# ============================================================
if not email_df.empty:
    email_in_range = email_df[
        (email_df['captured_date'] >= from_date) & 
        (email_df['captured_date'] <= to_date)
    ]
    print(f"\n{'=' * 60}")
    print(f"PROCESSING EMAILS — {len(email_in_range)} in range")
    print("=" * 60)
    
    for _, row in email_in_range.iterrows():
        clean_body = strip_email_noise(str(row.get('Content', '')))
        if clean_body.strip():
            email_hash = generate_email_hash(
                sender=str(row.get('source', '')),
                subject=str(row.get('Title', '')),
                body=str(row.get('Content', '')),
                timestamp=str(row.get('CapturedOn', ''))
            )
            all_deltas.append({
                'change_type': 'NEW',
                'new_text': clean_body,
                'old_text': None,
                'context_before': [],
                'context_after': [],
                'source': str(row.get('source', '')),
                'page': str(row.get('page', '')),
                'source_type': 'email',
                'source_id': f"email_{email_hash[:12]}",
                'diff_pair': f"new email on {row.get('CapturedOn', '')}",
                'date': str(row.get('CapturedOn', '')),
                'extracted_at': datetime.now().isoformat()
            })
    print(f"  Processed: {len(email_in_range)} emails")

# ============================================================
# OUTPUT
# ============================================================
print(f"\n{'=' * 60}")
print("OUTPUT SUMMARY")
print("=" * 60)
print(f"Total delta chunks: {len(all_deltas)}")
print(f"  NEW:      {sum(1 for d in all_deltas if d['change_type'] == 'NEW')}")
print(f"  MODIFIED: {sum(1 for d in all_deltas if d['change_type'] == 'MODIFIED')}")
print(f"  DELETED:  {sum(1 for d in all_deltas if d['change_type'] == 'DELETED')}")

if all_deltas:
    output_records = []
    for d in all_deltas:
        output_records.append({
            'change_type': d['change_type'],
            'new_text': d.get('new_text', ''),
            'old_text': d.get('old_text', ''),
            'context_before': ' | '.join(d.get('context_before', [])) if d.get('context_before') else '',
            'context_after': ' | '.join(d.get('context_after', [])) if d.get('context_after') else '',
            'source': d.get('source', ''),
            'page': d.get('page', ''),
            'source_type': d.get('source_type', ''),
            'diff_pair': d.get('diff_pair', ''),
            'date': d.get('date', ''),
            'extracted_at': d.get('extracted_at', datetime.now().isoformat())
        })
    
    output_df = pd.DataFrame(output_records)
    output_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✓ Output written to: {OUTPUT_CSV}")
    print(f"  Rows: {len(output_df)}")
    display(output_df)
else:
    print("\nNo changes detected — no output file written.")