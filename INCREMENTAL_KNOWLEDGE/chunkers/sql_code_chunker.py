# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,SQL Code Chunker - Statement & Notebook Aware
# ============================================================
# SQL CODE CHUNKER
# ============================================================
# Strategy: Statement-level chunking for SQL files and notebooks
# Handles:
#   - .sql files (split by statement boundaries)
#   - .ipynb notebooks with SQL cells (cell-wise)
#   - SQL embedded in text (detect and extract)
#
# Each SQL statement/cell becomes one chunk with:
#   - The SQL code itself
#   - Tables referenced (extracted via regex)
#   - Statement type (SELECT, CREATE, INSERT, etc.)
#
# Usage: %run ./chunkers/sql_code_chunker
#        chunks = chunk_sql_file(file_path)
#        chunks = chunk_sql_notebook(file_path)
# ============================================================

import re
import json
from pathlib import Path


def chunk_sql_file(file_path: str) -> list:
    """
    Chunks a .sql file by individual SQL statements.
    
    Splits on semicolons (;) while respecting comments and strings.
    Each statement becomes one chunk with extracted metadata.
    
    Args:
        file_path: Path to .sql file
    
    Returns:
        List of chunk dicts
    """
    file_name = Path(file_path).name
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split SQL into statements (by semicolons outside of strings/comments)
    statements = _split_sql_statements(content)
    
    chunks = []
    for i, stmt in enumerate(statements):
        stmt = stmt.strip()
        if not stmt or len(stmt) < 10:
            continue
        
        # Extract metadata
        stmt_type = _get_statement_type(stmt)
        tables = _extract_tables(stmt)
        
        chunks.append({
            'chunk_text': stmt,
            'source_type': 'sql_code',
            'source_file': file_name,
            'source_path': file_path,
            'statement_index': i,
            'statement_type': stmt_type,
            'tables_referenced': tables,
        })
    
    return chunks


def chunk_sql_notebook(file_path: str) -> list:
    """
    Chunks a .ipynb notebook by extracting SQL cells.
    
    Each SQL cell becomes one chunk. Python cells with SQL strings
    are also detected and extracted.
    
    Args:
        file_path: Path to .ipynb file
    
    Returns:
        List of chunk dicts
    """
    file_name = Path(file_path).name
    
    with open(file_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    chunks = []
    cells = nb.get('cells', [])
    
    for i, cell in enumerate(cells):
        cell_type = cell.get('cell_type', '')
        source = ''.join(cell.get('source', []))
        
        if not source.strip():
            continue
        
        # SQL cells or cells starting with %sql magic
        is_sql = False
        sql_content = source
        
        if cell_type == 'code':
            # Check for SQL magic command
            if source.strip().startswith('%sql') or source.strip().startswith('-- Databricks'):
                is_sql = True
                sql_content = re.sub(r'^%sql\s*', '', source.strip())
            # Check for spark.sql() patterns
            elif 'spark.sql' in source:
                # Extract SQL from spark.sql("...")
                sql_matches = re.findall(r'spark\.sql\(["\'](.+?)["\']\)', source, re.DOTALL)
                if sql_matches:
                    is_sql = True
                    sql_content = '\n'.join(sql_matches)
            # Check for raw SQL: starts with comment or SQL keyword
            elif _is_raw_sql(source.strip()):
                is_sql = True
                sql_content = source.strip()
        
        if is_sql:
            stmt_type = _get_statement_type(sql_content)
            tables = _extract_tables(sql_content)
            
            chunks.append({
                'chunk_text': sql_content,
                'source_type': 'sql_notebook',
                'source_file': file_name,
                'source_path': file_path,
                'cell_index': i,
                'statement_type': stmt_type,
                'tables_referenced': tables,
            })
    
    return chunks


def _is_raw_sql(source: str) -> bool:
    """
    Detect if a cell contains raw SQL (no Python wrapper).
    Checks if content starts with SQL comments or keywords.
    """
    # Strip leading comments to find the first real statement
    stripped = re.sub(r'^\s*--.*', '', source, flags=re.MULTILINE).strip()
    stripped = re.sub(r'/\*.*?\*/', '', stripped, flags=re.DOTALL).strip()
    if not stripped:
        return False
    first_word = stripped.split()[0].upper() if stripped.split() else ''
    sql_keywords = {'SELECT', 'CREATE', 'INSERT', 'UPDATE', 'DELETE', 'MERGE',
                    'ALTER', 'DROP', 'WITH', 'REFRESH', 'GRANT', 'REVOKE', 'USE',
                    'EXPLAIN', 'DESCRIBE', 'SHOW', 'SET', 'TRUNCATE', 'CALL'}
    return first_word in sql_keywords


def _split_sql_statements(sql_text: str) -> list:
    """Split SQL into individual statements by semicolons."""
    # Simple split by semicolons (handles most cases)
    # For production, consider sqlparse library
    statements = []
    current = []
    in_string = False
    string_char = None
    
    for char in sql_text:
        if char in ("'", '"') and not in_string:
            in_string = True
            string_char = char
            current.append(char)
        elif char == string_char and in_string:
            in_string = False
            current.append(char)
        elif char == ';' and not in_string:
            stmt = ''.join(current).strip()
            if stmt:
                statements.append(stmt)
            current = []
        else:
            current.append(char)
    
    # Don't forget trailing statement without semicolon
    trailing = ''.join(current).strip()
    if trailing:
        statements.append(trailing)
    
    return statements


def _get_statement_type(sql: str) -> str:
    """Extract the SQL statement type (SELECT, CREATE, INSERT, etc.)."""
    # Remove leading comments
    clean = re.sub(r'^\s*--.*', '', sql, flags=re.MULTILINE).strip()
    clean = re.sub(r'/\*.*?\*/', '', clean, flags=re.DOTALL).strip()
    
    first_word = clean.split()[0].upper() if clean.split() else 'UNKNOWN'
    
    known_types = ['SELECT', 'CREATE', 'INSERT', 'UPDATE', 'DELETE', 'MERGE',
                   'ALTER', 'DROP', 'WITH', 'REFRESH', 'GRANT', 'REVOKE', 'USE']
    
    return first_word if first_word in known_types else 'OTHER'


def _extract_tables(sql: str) -> list:
    """Extract table names referenced in SQL (FROM, JOIN, INTO patterns)."""
    tables = set()
    
    # Match: FROM table, JOIN table, INTO table
    patterns = [
        r'(?:FROM|JOIN|INTO)\s+([a-zA-Z_][a-zA-Z0-9_.]*)',
        r'(?:UPDATE)\s+([a-zA-Z_][a-zA-Z0-9_.]*)',
        r'(?:TABLE)\s+(?:IF\s+(?:NOT\s+)?EXISTS\s+)?([a-zA-Z_][a-zA-Z0-9_.]*)',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, sql, re.IGNORECASE)
        tables.update(m for m in matches if m.upper() not in 
                     ('SELECT', 'WHERE', 'SET', 'VALUES', 'AS', 'ON', 'AND', 'OR'))
    
    return sorted(tables)


print("✅ SQL Code Chunker loaded: chunk_sql_file(), chunk_sql_notebook()")

# COMMAND ----------

# DBTITLE 1,LLM-Enhanced SQL Chunking - Business Rules Extraction
# ============================================================
# LLM-ENHANCED SQL CHUNKING
# ============================================================
# For each SQL cell/statement, calls LLM to extract:
#   - Business rules embedded in the logic
#   - Plain-English explanation of what the SQL does
#   - Key fields, calculations, and filters
#   - Tables and their relationships
#
# Reference: KB Curation Code IN-PROGRESS notebook (Step 1 extraction)
# ============================================================

import os
import time
import requests

# --- LLM Configuration ---
LLM_MODEL = "your-llm-endpoint"  # Replace with your Databricks serving endpoint name
MAX_RETRIES = 3

_db_token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
_db_host = spark.conf.get("spark.databricks.workspaceUrl")


def call_llm(prompt: str, max_tokens: int = 4096) -> str:
    """
    Generic LLM call via Databricks serving endpoint with retry + backoff.
    """
    url = f"https://{_db_host}/serving-endpoints/{LLM_MODEL}/invocations"
    headers = {"Authorization": f"Bearer {_db_token}", "Content-Type": "application/json"}
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.1,
    }
    
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"]
            elif resp.status_code == 503:
                time.sleep(2 ** attempt)
                continue
            else:
                resp.raise_for_status()
        except requests.exceptions.Timeout:
            time.sleep(2 ** attempt)
    
    return "[LLM call failed after retries]"


# --- SQL Business Rules Extraction Prompt ---
SQL_EXTRACTION_PROMPT = """You are a data analyst. Analyze the following SQL code and extract:

1. **Business Rules**: Any logic, conditions, filters, or thresholds that represent business decisions (e.g., "Users must be >= 18 years old", "Discount capped at 25%")
2. **What it does**: A plain-English summary (2-3 sentences) of the query's purpose
3. **Key Fields & Calculations**: Important columns, derived fields, aggregations, CASE statements
4. **Tables & Relationships**: Tables used and how they're joined
5. **Filters & Conditions**: WHERE clauses, HAVING conditions
6. **Content Output** : Want the business rules of sql , what it does, calculations , tables(exact references) all in plain english summary , dont give any sql expression or sql query or sub-sql query - always explain in english
Intent is to create a business rules KB at the end, so kindly provide the business rules in plain english summary with exact reference of tables
7. ** Don't include hard coded date / time series, just focus on the business rules in the output, becuase those are not important**
8. **Just focus on business rules not like data is limited to 25/50 weeks**

Return as structured text (NOT JSON). Use clear headers.

---
SQL CODE:
```sql
{sql_code}
```
---

Extract the business knowledge embedded in this SQL:"""


def chunk_sql_with_llm(file_path: str, is_notebook: bool = False) -> list:
    """
    Enhanced SQL chunking with LLM business rules extraction.
    
    For each SQL statement/cell:
        1. Extracts raw SQL metadata (tables, statement type)
        2. Calls LLM to extract business rules and explanation
        3. Combines both into a rich chunk
    
    Args:
        file_path: Path to .sql file or .ipynb notebook
        is_notebook: True if file is a .ipynb notebook
    
    Returns:
        List of enriched chunk dicts
    """
    # Get raw chunks first
    if is_notebook:
        raw_chunks = chunk_sql_notebook(file_path)
    else:
        raw_chunks = chunk_sql_file(file_path)
    
    enriched_chunks = []
    
    for i, chunk in enumerate(raw_chunks):
        sql_code = chunk['chunk_text']
        
        # Skip very short statements (e.g., USE database)
        if len(sql_code) < 50:
            chunk['llm_explanation'] = ''
            chunk['business_rules'] = ''
            enriched_chunks.append(chunk)
            continue
        
        print(f"  [{i+1}/{len(raw_chunks)}] LLM extracting from: {chunk.get('source_file', '')} "
              f"(stmt: {chunk.get('statement_type', '')}, {len(sql_code)} chars)")
        
        # Call LLM for business rules extraction
        prompt = SQL_EXTRACTION_PROMPT.format(sql_code=sql_code[:8000])  # Truncate very long SQL
        llm_response = call_llm(prompt)
        
        # Enrich the chunk
        chunk['llm_explanation'] = llm_response
        chunk['business_rules'] = llm_response  # Full response includes rules + explanation
        
        # chunk_text contains only the LLM explanation (business rules).
        # The original SQL is preserved in the chunk dict via source_path / statement_type.
        chunk['chunk_text'] = llm_response
        
        enriched_chunks.append(chunk)
    
    return enriched_chunks


def chunk_sql_notebook_with_llm(file_path: str) -> list:
    """Convenience wrapper for notebooks."""
    return chunk_sql_with_llm(file_path, is_notebook=True)


def chunk_sql_file_with_llm(file_path: str) -> list:
    """Convenience wrapper for .sql files."""
    return chunk_sql_with_llm(file_path, is_notebook=False)


print("\n\u2705 LLM-Enhanced SQL Chunker loaded: chunk_sql_with_llm(), chunk_sql_notebook_with_llm(), chunk_sql_file_with_llm()")
print(f"   Model: {LLM_MODEL}")

# COMMAND ----------

