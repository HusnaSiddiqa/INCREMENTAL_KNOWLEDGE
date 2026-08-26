# Databricks notebook source
# DBTITLE 1,Excel Chunker - Row-wise with Context
# ============================================================
# EXCEL CHUNKER
# ============================================================
# Strategy: Row-wise chunking with column headers as context
# Each row becomes one chunk with schema context prepended
#
# Input: Excel file path
# Output: List of chunk dicts with metadata
#
# Usage: %run ./chunkers/excel_chunker
#        chunks = chunk_excel(file_path)
# ============================================================

import pandas as pd
from pathlib import Path


def chunk_excel(file_path: str, sheet_name=None, min_row_length: int = 10) -> list:
    """
    Chunks an Excel or CSV file row-by-row with column context.
    
    Each row becomes one chunk formatted as:
        "Column1: value1 | Column2: value2 | Column3: value3"
    
    Args:
        file_path: Path to .xlsx, .xls, or .csv file
        sheet_name: Specific sheet or None for all sheets (Excel only)
        min_row_length: Min chars in row to include (skip near-empty rows)
    
    Returns:
        List of chunk dicts
    """
    chunks = []
    file_name = Path(file_path).name
    ext = Path(file_path).suffix.lower()
    
    # Read based on file type
    if ext == '.csv':
        sheets = {'Sheet1': pd.read_csv(file_path)}
    elif sheet_name:
        sheets = {sheet_name: pd.read_excel(file_path, sheet_name=sheet_name)}
    else:
        sheets = pd.read_excel(file_path, sheet_name=None)
    
    for sname, df in sheets.items():
        df.columns = [str(col).strip() for col in df.columns]
        headers = df.columns.tolist()
        
        for idx, row in df.iterrows():
            # Build row text as "key: value" pairs
            parts = []
            for col in headers:
                val = row[col]
                if pd.notna(val) and str(val).strip():
                    parts.append(f"{col}: {str(val).strip()}")
            
            row_text = " | ".join(parts)
            
            if len(row_text) < min_row_length:
                continue
            
            chunks.append({
                'chunk_text': row_text,
                'source_type': 'excel',
                'source_file': file_name,
                'source_path': file_path,
                'sheet_name': sname,
                'row_index': int(idx),
                'column_headers': headers,
            })
    
    return chunks


def chunk_excel_grouped(file_path: str, group_by_column: str = None, sheet_name=None) -> list:
    """
    Groups rows by a column and chunks them together.
    Useful when related rows share a key (e.g., Rule_ID, Category).
    
    If group_by_column is None, falls back to row-wise chunking.
    """
    if group_by_column is None:
        return chunk_excel(file_path, sheet_name)
    
    chunks = []
    file_name = Path(file_path).name
    
    if sheet_name:
        sheets = {sheet_name: pd.read_excel(file_path, sheet_name=sheet_name)}
    else:
        sheets = pd.read_excel(file_path, sheet_name=None)
    
    for sname, df in sheets.items():
        df.columns = [str(col).strip() for col in df.columns]
        
        if group_by_column not in df.columns:
            chunks.extend(chunk_excel(file_path, sheet_name=sname))
            continue
        
        for group_val, group_df in df.groupby(group_by_column):
            rows_text = []
            for _, row in group_df.iterrows():
                parts = [f"{col}: {str(row[col]).strip()}" for col in df.columns 
                         if pd.notna(row[col]) and str(row[col]).strip()]
                rows_text.append(" | ".join(parts))
            
            combined_text = "\n".join(rows_text)
            
            chunks.append({
                'chunk_text': combined_text,
                'source_type': 'excel',
                'source_file': file_name,
                'source_path': file_path,
                'sheet_name': sname,
                'group_key': group_by_column,
                'group_value': str(group_val),
                'row_count': len(group_df),
                'column_headers': df.columns.tolist(),
            })
    
    return chunks


print("✅ Excel Chunker loaded: chunk_excel(), chunk_excel_grouped()")