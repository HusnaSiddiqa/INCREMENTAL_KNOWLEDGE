# Databricks notebook source
# DBTITLE 1,Install python-docx
# MAGIC %pip install python-docx --quiet

# COMMAND ----------

# DBTITLE 1,DOCX Chunker - Heading-based Hierarchy Parser
# ============================================================
# DOCX CHUNKER
# ============================================================
# Strategy: Heading-based hierarchical chunking for .docx files
# Handles: Knowledge Base documents with structured headings
#
# Heading 1 = Chapter
# Heading 2 = Section
# Normal/H3+ = Content under current section
# Tables    = Converted to markdown format
#
# Usage: %run ./chunkers/docx_chunker
#        chunks = chunk_docx(docx_path)
# ============================================================

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph
from pathlib import Path
import re


def _table_to_markdown(table) -> str:
    """Convert a python-docx Table object to markdown table format."""
    rows = []
    for row in table.rows:
        cells = [cell.text.strip().replace('\n', ' ') for cell in row.cells]
        rows.append(cells)
    if not rows:
        return ''
    lines = []
    lines.append('| ' + ' | '.join(rows[0]) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(rows[0])) + ' |')
    for row in rows[1:]:
        padded = row + [''] * (len(rows[0]) - len(row))
        lines.append('| ' + ' | '.join(padded[:len(rows[0])]) + ' |')
    return '\n'.join(lines)


def chunk_docx(docx_path: str, min_content_length: int = 20) -> list:
    """
    Parses a .docx file using heading-based hierarchy and returns chunks.

    Hierarchy:
        Heading 1 → Chapter
        Heading 2 → Section
        Heading 3 → Sub-heading (included in content)
        Normal paragraphs + tables → Content body

    Each section becomes one chunk with chapter/section context.

    Args:
        docx_path: Path to the .docx file
        min_content_length: Skip sections with content shorter than this

    Returns:
        List of chunk dicts with keys:
            chunk_text, source_type, source_file, chapter, section
    """
    file_name = Path(docx_path).name
    doc = Document(docx_path)

    sections = []
    current_chapter = None
    current_section = None
    current_content = []

    def flush_section():
        """Save accumulated content as a section chunk."""
        nonlocal current_chapter, current_section, current_content
        if current_content:
            content_text = "\n\n".join(current_content)
            if len(content_text.strip()) >= min_content_length:
                chapter = current_chapter or 'Introduction'
                section = current_section or chapter
                sections.append({
                    'chunk_text': f"{chapter} > {section}\n\n{content_text}",
                    'source_type': 'docx',
                    'source_file': file_name,
                    'source_path': docx_path,
                    'chapter': chapter,
                    'section': section,
                })
        current_content = []

    # Iterate through document body elements (paragraphs + tables in order)
    for element in doc.element.body:
        if element.tag == qn('w:p'):  # Paragraph
            para = Paragraph(element, doc)
            style_name = para.style.name.lower() if para.style else ''
            text = para.text.strip()

            if not text:
                continue

            if 'heading 1' in style_name:
                flush_section()
                current_chapter = text
                current_section = None
            elif 'heading 2' in style_name:
                flush_section()
                current_section = text
            elif 'heading 3' in style_name:
                current_content.append(f"### {text}")
            else:
                current_content.append(text)

        elif element.tag == qn('w:tbl'):  # Table
            table = DocxTable(element, doc)
            table_md = _table_to_markdown(table)
            if table_md:
                current_content.append(table_md)

    # Flush last section
    flush_section()

    print(f"  Parsed {file_name}: {len(sections)} sections from {len(set(s['chapter'] for s in sections))} chapters")
    return sections


def chunk_docx_flat(docx_path: str, max_chunk_length: int = 2000) -> list:
    """
    Alternative: Flat paragraph-level chunking for unstructured .docx files
    (no heading hierarchy). Merges short paragraphs up to max_chunk_length.

    Use this for documents without clear H1/H2 structure.
    """
    file_name = Path(docx_path).name
    doc = Document(docx_path)
    chunks = []
    current_chunk = ""

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        if len(current_chunk) + len(text) + 2 <= max_chunk_length:
            current_chunk = f"{current_chunk}\n\n{text}".strip()
        else:
            if current_chunk:
                chunks.append({
                    'chunk_text': current_chunk,
                    'source_type': 'docx_flat',
                    'source_file': file_name,
                    'source_path': docx_path,
                })
            current_chunk = text

    if current_chunk:
        chunks.append({
            'chunk_text': current_chunk,
            'source_type': 'docx_flat',
            'source_file': file_name,
            'source_path': docx_path,
        })

    print(f"  Parsed {file_name} (flat): {len(chunks)} chunks")
    return chunks


print("✅ DOCX Chunker loaded: chunk_docx(), chunk_docx_flat()")