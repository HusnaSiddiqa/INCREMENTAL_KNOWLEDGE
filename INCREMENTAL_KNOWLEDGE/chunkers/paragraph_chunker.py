# Databricks notebook source
# DBTITLE 1,Paragraph Chunker - Text/OneNote/Instructions
# ============================================================
# PARAGRAPH CHUNKER
# ============================================================
# Strategy: Paragraph-level chunking for text-based content
# Handles: OneNote delta output, text instructions, .txt files
#
# Two modes:
#   1. chunk_paragraphs() - splits any text into paragraph chunks
#   2. chunk_delta_output() - reads the incremental delta CSV output
#      and produces chunks from new/modified content
#
# Usage: %run ./chunkers/paragraph_chunker
#        chunks = chunk_paragraphs(text, source_info)
#        chunks = chunk_delta_output(delta_csv_path)
# ============================================================

import re
import pandas as pd
from pathlib import Path


def chunk_paragraphs(text: str, source_file: str = "", source_type: str = "text",
                     min_chunk_length: int = 20, max_chunk_length: int = 2000) -> list:
    """
    Splits text into paragraph-level chunks.
    
    Logic:
        1. Split on 2+ newlines (paragraph boundaries)
        2. Each paragraph becomes one chunk
        3. Short consecutive paragraphs are merged (up to max_chunk_length)
    
    Args:
        text: Raw text content
        source_file: Source file name for metadata
        source_type: 'onenote', 'text', 'instructions'
        min_chunk_length: Skip paragraphs shorter than this
        max_chunk_length: Merge paragraphs up to this limit
    
    Returns:
        List of chunk dicts
    """
    if not text or not text.strip():
        return []
    
    # Normalize line endings
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    
    # Split into paragraphs
    paragraphs = re.split(r'\n{2,}', text.strip())
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    
    # Merge short paragraphs into logical chunks
    chunks = []
    current_chunk = ""
    
    for para in paragraphs:
        if len(current_chunk) + len(para) + 2 <= max_chunk_length:
            current_chunk = f"{current_chunk}\n\n{para}".strip()
        else:
            if current_chunk and len(current_chunk) >= min_chunk_length:
                chunks.append({
                    'chunk_text': current_chunk,
                    'source_type': source_type,
                    'source_file': source_file,
                })
            current_chunk = para
    
    # Don't forget the last chunk
    if current_chunk and len(current_chunk) >= min_chunk_length:
        chunks.append({
            'chunk_text': current_chunk,
            'source_type': source_type,
            'source_file': source_file,
        })
    
    return chunks


def chunk_delta_output(delta_csv_path: str) -> list:
    """
    Reads the incremental delta output CSV (from Notebook 1) and produces chunks.
    
    Uses:
        - new_text as chunk content
        - context_before/after as metadata for downstream placement
        - change_type to tag the chunk
    
    Args:
        delta_csv_path: Path to incremental_delta_output.csv
    
    Returns:
        List of chunk dicts with context metadata
    """
    df = pd.read_csv(delta_csv_path)
    chunks = []
    
    for _, row in df.iterrows():
        text = str(row.get('new_text', ''))
        if not text or text == 'nan' or not text.strip():
            continue
        
        # For DELETED changes, we track them but don't create content chunks
        change_type = str(row.get('change_type', 'NEW'))
        
        chunk = {
            'chunk_text': text,
            'source_type': f"{row.get('source_type', 'onenote')}_delta",
            'source_file': str(row.get('page', '')),
            'change_type': change_type,
            'context_before': str(row.get('context_before', '')),
            'context_after': str(row.get('context_after', '')),
            'source': str(row.get('source', '')),
            'page': str(row.get('page', '')),
            'diff_pair': str(row.get('diff_pair', '')),
            'date': str(row.get('date', '')),
        }
        
        # For paragraphs, split further if the delta is large
        if len(text) > 2000:
            sub_chunks = chunk_paragraphs(text, source_file=chunk['source_file'], 
                                          source_type=chunk['source_type'])
            for sc in sub_chunks:
                sc.update({
                    'change_type': change_type,
                    'context_before': chunk['context_before'],
                    'context_after': chunk['context_after'],
                    'page': chunk['page'],
                    'diff_pair': chunk['diff_pair'],
                })
            chunks.extend(sub_chunks)
        else:
            chunks.append(chunk)
    
    return chunks


def chunk_text_file(file_path: str) -> list:
    """
    Chunks a plain text file (.txt) using paragraph splitting.
    """
    file_name = Path(file_path).name
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    return chunk_paragraphs(content, source_file=file_name, source_type='text_instructions')


print("✅ Paragraph Chunker loaded: chunk_paragraphs(), chunk_delta_output(), chunk_text_file()")