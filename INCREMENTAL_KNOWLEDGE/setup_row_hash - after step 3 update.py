# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,Load Config & Add row_hash to Live Table
# ============================================================
# ROW HASH GENERATOR
# ============================================================
# Run AFTER Step 3 (or anytime) to compute row_hash for both:
#   - kb_sections (live)
#   - kb_sections_draft (draft)
#
# Hash formula: md5(level || chapter || section || content)
# The App compares hashes to detect changes between versions.
# ============================================================

%run ./config

# COMMAND ----------

# DBTITLE 1,Add row_hash Column & Compute Hashes
# Add row_hash column to both tables (idempotent — skips if already exists)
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

# DBTITLE 1,Compute row_hash for Existing Rows
# Compute row_hash for ALL rows in both tables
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

# COMMAND ----------

# DBTITLE 1,Verify row_hash
# Compare hashes between live and draft to show what changed
df_diff = spark.sql(f"""
    SELECT 
        COALESCE(d.action_type, 'UNCHANGED') AS status,
        d.level, d.chapter, d.section,
        l.row_hash AS live_hash,
        d.row_hash AS draft_hash,
        CASE WHEN l.row_hash != d.row_hash THEN 'CHANGED'
             WHEN l.row_hash IS NULL THEN 'NEW'
             ELSE 'SAME' END AS diff
    FROM {DRAFT_TABLE} d
    LEFT JOIN {KB_TABLE} l
        ON d.chapter = l.chapter 
        AND COALESCE(d.section, '') = COALESCE(l.section, '')
        AND d.level = l.level
    ORDER BY d.chapter_index, d.section_index
""")

print(f"\n{'='*60}")
print("HASH COMPARISON: Live vs Draft")
print(f"{'='*60}")
changed = df_diff.filter("diff = 'CHANGED'").count()
new_rows = df_diff.filter("diff = 'NEW'").count()
same = df_diff.filter("diff = 'SAME'").count()
print(f"  SAME:    {same} rows (no changes)")
print(f"  CHANGED: {changed} rows (content modified)")
print(f"  NEW:     {new_rows} rows (added)")
print(f"{'='*60}")

display(df_diff)