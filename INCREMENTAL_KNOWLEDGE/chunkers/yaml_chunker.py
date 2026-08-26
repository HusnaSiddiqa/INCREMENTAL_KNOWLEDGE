# Databricks notebook source
# DBTITLE 1,YAML/Metric View Chunker
# ============================================================
# YAML / METRIC VIEW CHUNKER
# ============================================================
# Strategy: Per-metric chunking from YAML metric view definitions
# Each metric definition (with its dimensions, filters, expressions)
# becomes one chunk.
#
# Handles:
#   - Standard YAML metric view files
#   - Nested metric definitions with measures, dimensions, filters
#
# Usage: %run ./chunkers/yaml_chunker
#        chunks = chunk_yaml(file_path)
# ============================================================

import yaml
from pathlib import Path


def chunk_yaml(file_path: str) -> list:
    """
    Chunks a YAML file by top-level keys or metric definitions.
    
    For metric views: each metric becomes one chunk with its full definition.
    For generic YAML: each top-level key becomes one chunk.
    
    Args:
        file_path: Path to .yaml or .yml file
    
    Returns:
        List of chunk dicts
    """
    chunks = []
    file_name = Path(file_path).name
    
    with open(file_path, 'r') as f:
        content = f.read()
    
    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError as e:
        # If YAML is malformed, chunk the whole file as-is
        return [{
            'chunk_text': content,
            'source_type': 'yaml',
            'source_file': file_name,
            'source_path': file_path,
            'parse_error': str(e),
        }]
    
    if data is None:
        return []
    
    # --- Handle metric view YAML structure ---
    # Common patterns: {metrics: [...]} or {measures: [...]} or list of metric defs
    if isinstance(data, dict):
        # Check for metric view patterns
        if 'metrics' in data:
            chunks.extend(_chunk_metric_list(data['metrics'], file_path, file_name))
        elif 'measures' in data:
            chunks.extend(_chunk_metric_list(data['measures'], file_path, file_name))
        elif 'metric_views' in data:
            for mv in data['metric_views']:
                chunks.extend(_chunk_metric_view(mv, file_path, file_name))
        else:
            # Generic YAML — chunk by top-level key
            chunks.extend(_chunk_by_top_keys(data, file_path, file_name))
    elif isinstance(data, list):
        # List of metric defs
        chunks.extend(_chunk_metric_list(data, file_path, file_name))
    
    return chunks


def _chunk_metric_list(metrics: list, file_path: str, file_name: str) -> list:
    """Chunk a list of metric definitions."""
    chunks = []
    for i, metric in enumerate(metrics):
        if isinstance(metric, dict):
            metric_name = metric.get('name', metric.get('metric_name', f'metric_{i}'))
            # Convert metric dict back to readable YAML text
            metric_text = yaml.dump(metric, default_flow_style=False, sort_keys=False)
            
            # Build human-readable summary
            summary_parts = [f"Metric: {metric_name}"]
            if 'description' in metric:
                summary_parts.append(f"Description: {metric['description']}")
            if 'expression' in metric:
                summary_parts.append(f"Expression: {metric['expression']}")
            if 'sql' in metric:
                summary_parts.append(f"SQL: {metric['sql']}")
            if 'dimensions' in metric:
                dims = metric['dimensions'] if isinstance(metric['dimensions'], list) else [metric['dimensions']]
                summary_parts.append(f"Dimensions: {', '.join(str(d) for d in dims)}")
            if 'filters' in metric:
                summary_parts.append(f"Filters: {metric['filters']}")
            
            chunk_text = "\n".join(summary_parts) + "\n\n--- Full Definition ---\n" + metric_text
            
            chunks.append({
                'chunk_text': chunk_text,
                'source_type': 'yaml_metric',
                'source_file': file_name,
                'source_path': file_path,
                'metric_name': metric_name,
                'metric_index': i,
            })
        else:
            chunks.append({
                'chunk_text': str(metric),
                'source_type': 'yaml',
                'source_file': file_name,
                'source_path': file_path,
            })
    return chunks


def _chunk_metric_view(mv: dict, file_path: str, file_name: str) -> list:
    """Chunk a metric view (may contain multiple measures)."""
    chunks = []
    mv_name = mv.get('name', 'unnamed_view')
    
    if 'measures' in mv:
        for measure in mv['measures']:
            measure_name = measure.get('name', 'unnamed')
            measure_text = yaml.dump(measure, default_flow_style=False, sort_keys=False)
            chunks.append({
                'chunk_text': f"Metric View: {mv_name}\nMeasure: {measure_name}\n\n{measure_text}",
                'source_type': 'yaml_metric',
                'source_file': file_name,
                'source_path': file_path,
                'metric_view_name': mv_name,
                'metric_name': measure_name,
            })
    else:
        # Chunk the whole metric view as one
        mv_text = yaml.dump(mv, default_flow_style=False, sort_keys=False)
        chunks.append({
            'chunk_text': f"Metric View: {mv_name}\n\n{mv_text}",
            'source_type': 'yaml_metric',
            'source_file': file_name,
            'source_path': file_path,
            'metric_view_name': mv_name,
        })
    return chunks


def _chunk_by_top_keys(data: dict, file_path: str, file_name: str) -> list:
    """Fallback: chunk generic YAML by top-level keys."""
    chunks = []
    for key, value in data.items():
        value_text = yaml.dump({key: value}, default_flow_style=False, sort_keys=False)
        chunks.append({
            'chunk_text': value_text,
            'source_type': 'yaml',
            'source_file': file_name,
            'source_path': file_path,
            'yaml_key': key,
        })
    return chunks


print("✅ YAML/Metric View Chunker loaded: chunk_yaml()")