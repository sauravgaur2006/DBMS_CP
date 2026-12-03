"""
Automatic Index Recommendation — Universal SQL Database Analyzer & Recommender
===============================================================================
Supports recommending indexes and running empirical benchmarks for ANY SQL database:
  1. Uploaded SQLite database (.db, .sqlite, .sqlite3)
  2. Uploaded SQL file (.sql schema + data + optional SELECT workload)
  3. Live MySQL database (any host / port / user / password / database)

Produces:
  - Schema inspection & existing index inventory
  - Workload analysis (via analyzer.analyze)
  - Rule-based + Random Forest ML recommendations
  - Empirical Before/After latency & storage benchmarks
  - Complete downloadable JSON, Markdown, and SQL index script reports
"""

from __future__ import annotations

import csv
from decimal import Decimal
import io
import json
import os
import random
import re
import sqlite3
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import sqlglot
from sqlglot import exp

from analyzer.analyze import compute_workload_summary, parse_query
from benchmark import generate_index_name, run_benchmark_live, run_benchmark_simulated
from recommendation.candidate_generator import generate_and_score_candidates
from recommendation.ml_recommender import extract_features, generate_ml_recommendations


# ---------------------------------------------------------------------------
# Workload Parsing Helpers
# ---------------------------------------------------------------------------

def parse_workload_csv_bytes(csv_bytes: bytes) -> List[Dict[str, Any]]:
    """Parse a CSV file containing SQL queries (and optional query_id/frequency)."""
    text = csv_bytes.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("Uploaded CSV has no header row.")

    header_map = {h.strip().lower(): h for h in reader.fieldnames if h}
    query_col = header_map.get("query") or header_map.get("sql")
    if not query_col:
        raise ValueError(
            f"CSV must contain a 'query' (or 'sql') column. Found: {reader.fieldnames}"
        )

    qid_col = header_map.get("query_id") or header_map.get("id")
    freq_col = header_map.get("frequency") or header_map.get("freq")

    workload: List[Dict[str, Any]] = []
    for idx, row in enumerate(reader, start=1):
        sql = (row.get(query_col) or "").strip()
        if not sql:
            continue
        try:
            qid = int((row.get(qid_col) or "").strip()) if qid_col else idx
        except (ValueError, TypeError):
            qid = idx
        try:
            freq = int((row.get(freq_col) or "").strip()) if freq_col else 50
            if freq <= 0:
                freq = 1
        except (ValueError, TypeError):
            freq = 50
        workload.append({"query_id": qid, "query": sql, "frequency": freq})

    return workload


def parse_workload_sql_text(sql_text: str, default_freq: int = 50) -> List[Dict[str, Any]]:
    """Extract SELECT statements from raw SQL text into workload entries."""
    if not sql_text or not sql_text.strip():
        return []

    queries: List[Dict[str, Any]] = []
    try:
        stmts = sqlglot.parse(sql_text, read="mysql")
    except Exception:
        stmts = []

    if stmts:
        qid = 1
        for stmt in stmts:
            if stmt is None:
                continue
            if isinstance(stmt, exp.Select) or stmt.find(exp.Select) and not isinstance(
                stmt, (exp.Create, exp.Insert, exp.Drop, exp.Alter)
            ):
                sql_str = stmt.sql(dialect="mysql").strip()
                if not sql_str.endswith(";"):
                    sql_str += ";"
                queries.append({"query_id": qid, "query": sql_str, "frequency": default_freq})
                qid += 1
        if queries:
            return queries

    # Fallback semicolon split
    qid = 1
    for chunk in sql_text.split(";"):
        cleaned = "\n".join(
            line for line in chunk.splitlines() if not line.strip().startswith("--")
        ).strip()
        if cleaned and cleaned.upper().startswith("SELECT"):
            queries.append({"query_id": qid, "query": cleaned + ";", "frequency": default_freq})
            qid += 1
    return queries


# ---------------------------------------------------------------------------
# SQLite Schema Inspection, Transpilation & Synthetic Data Fallback
# ---------------------------------------------------------------------------

def _sanitize_mysql_ddl_for_sqlite(stmt_sql: str) -> Tuple[str, List[str]]:
    """
    Clean MySQL-specific DDL/table attributes that SQLite rejects, and extract
    inline KEY/INDEX definitions into separate CREATE INDEX statements.
    """
    extra_indexes: List[str] = []
    cleaned = re.sub(r"\s+ON\s+UPDATE\s+CURRENT_TIMESTAMP(?:\(\))?", "", stmt_sql, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+UNSIGNED\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+ZEROFILL\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+AUTO_INCREMENT\s*=\s*\d+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+COMMENT\s+'[^']*'", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+CHARACTER\s+SET\s+[a-zA-Z0-9_]+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+COLLATE\s+[a-zA-Z0-9_]+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bENUM\s*\([^)]+\)", "TEXT", cleaned, flags=re.IGNORECASE)

    # Extract table name if CREATE TABLE
    tbl_match = re.match(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"\[]?([a-zA-Z0-9_]+)[`\"\]]?", cleaned, re.IGNORECASE)
    table_name = tbl_match.group(1) if tbl_match else None

    if table_name:
        # Remove inline MySQL KEY / INDEX / FULLTEXT KEY lines inside CREATE TABLE
        # and convert them to standalone CREATE INDEX statements
        def _extract_inline_key(m):
            is_unique = bool(m.group(1))
            idx_name = m.group(2) or f"idx_{table_name}_{re.sub(r'[^a-zA-Z0-9_]', '_', m.group(3))}"
            cols = m.group(3)
            uniq_kw = "UNIQUE " if is_unique else ""
            extra_indexes.append(f'CREATE {uniq_kw}INDEX IF NOT EXISTS "{idx_name}" ON "{table_name}" ({cols});')
            return ""

        cleaned = re.sub(
            r",\s*(?:(UNIQUE)\s+|FULLTEXT\s+|SPATIAL\s+)?(?:KEY|INDEX)\s+(?:[`\"\[]?([a-zA-Z0-9_]+)[`\"\]]?\s*)?\(([^)]+)\)",
            _extract_inline_key,
            cleaned,
            flags=re.IGNORECASE,
        )

    # SQLite only allows AUTOINCREMENT on inline INTEGER PRIMARY KEY, not with table-level PRIMARY KEY (...)
    if re.search(r"\bPRIMARY\s+KEY\s*\(", cleaned, re.IGNORECASE):
        cleaned = re.sub(r"\bAUTOINCREMENT\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bAUTO_INCREMENT\b", "", cleaned, flags=re.IGNORECASE)

    return cleaned, extra_indexes


def _split_sql_statements(sql_text: str) -> List[str]:
    """Split SQL text on semicolons outside single/double quotes."""
    stmts: List[str] = []
    buf: List[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(sql_text)
    while i < n:
        ch = sql_text[i]
        if ch == "'" and not in_double:
            if in_single and i + 1 < n and sql_text[i + 1] == "'":
                buf.append("''")
                i += 2
                continue
            if i > 0 and sql_text[i - 1] == "\\":
                buf.append(ch)
                i += 1
                continue
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif ch == ";" and not in_single and not in_double:
            s = "".join(buf).strip()
            if s:
                stmts.append(s)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def load_sql_file_into_sqlite(
    sql_text: str,
    db_path: str,
    dialect: str = "mysql",
    auto_populate_rows: int = 2000,
) -> Tuple[List[Dict[str, Any]], List[str], int]:
    """
    Load a .sql file (DDL + DML + optional SELECT workload) into a SQLite database.

    Returns:
      (extracted_select_queries, warnings, synthetic_rows_inserted)
    """
    warnings: List[str] = []
    extracted_queries: List[Dict[str, Any]] = []

    # Strip MySQL dump conditional comments like /*!40101 ... */;
    clean_text = re.sub(r"/\*![0-9]*.*?\*/;?", "", sql_text, flags=re.DOTALL)

    # Parse statement-by-statement so one unsupported MySQL dump command never aborts the file
    raw_chunks = _split_sql_statements(clean_text)
    statements: List[Tuple[Optional[exp.Expression], str]] = []
    for chunk in raw_chunks:
        # Strip leading comment-only lines
        stripped_lines = [ln for ln in chunk.splitlines() if not ln.strip().startswith("--")]
        body = "\n".join(stripped_lines).strip()
        if not body:
            continue
        parsed_stmt = None
        for d in (dialect, "sqlite"):
            try:
                parsed_stmt = sqlglot.parse_one(body, read=d)
                break
            except Exception:
                continue
        statements.append((parsed_stmt, body))

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA foreign_keys = OFF;")

    qid = 1
    deferred_indexes: List[str] = []
    for stmt, raw_body in statements:
        raw_upper = raw_body.lstrip("/* \t\r\n").upper()

        # Skip database/session-level commands not applicable to SQLite
        if any(
            raw_upper.startswith(prefix)
            for prefix in (
                "CREATE DATABASE",
                "DROP DATABASE",
                "USE ",
                "SET ",
                "LOCK TABLES",
                "UNLOCK TABLES",
                "START TRANSACTION",
                "BEGIN",
                "COMMIT",
                "DELIMITER",
                "SHOW ",
            )
        ):
            continue

        # Capture SELECT queries as workload (preserve backtick/MySQL style for sqlglot analyzer)
        if (stmt is not None and (
            isinstance(stmt, exp.Select)
            or (isinstance(stmt, exp.Union) and not isinstance(stmt, (exp.Create, exp.Insert)))
        )) or (stmt is None and raw_upper.startswith("SELECT ")):
            sql_q = raw_body.strip()
            if not sql_q.endswith(";"):
                sql_q += ";"
            extracted_queries.append({"query_id": qid, "query": sql_q, "frequency": 90})
            qid += 1
            continue

        if stmt is not None and isinstance(stmt, (exp.Create, exp.Drop, exp.Insert, exp.Update, exp.Delete)):
            # Skip DROP DATABASE even if parsed as exp.Drop
            if isinstance(stmt, exp.Drop) and str(stmt.args.get("kind", "")).upper() in ("DATABASE", "SCHEMA"):
                continue
            try:
                sqlite_sql = stmt.sql(dialect="sqlite")
                sqlite_sql, extra_idxs = _sanitize_mysql_ddl_for_sqlite(sqlite_sql)
                cur.execute(sqlite_sql)
                deferred_indexes.extend(extra_idxs)
            except Exception as e:
                # Fallback: try raw_body sanitized directly
                try:
                    fallback_sql, extra_idxs = _sanitize_mysql_ddl_for_sqlite(raw_body)
                    cur.execute(fallback_sql)
                    deferred_indexes.extend(extra_idxs)
                except Exception:
                    warnings.append(f"Skipped statement ({str(e)[:80]}): {raw_body[:80]}...")
        elif raw_upper.startswith(("CREATE TABLE", "CREATE INDEX", "CREATE UNIQUE INDEX", "DROP TABLE", "INSERT ")):
            try:
                fallback_sql, extra_idxs = _sanitize_mysql_ddl_for_sqlite(raw_body)
                cur.execute(fallback_sql)
                deferred_indexes.extend(extra_idxs)
            except Exception as e:
                warnings.append(f"Skipped statement ({str(e)[:80]}): {raw_body[:80]}...")

    for idx_sql in deferred_indexes:
        try:
            cur.execute(idx_sql)
        except Exception:
            pass

    conn.commit()
    conn.close()

    schema = inspect_sqlite_schema(db_path)
    if not schema:
        raise ValueError("No tables could be created from the uploaded SQL file.")

    total_rows = sum(info["row_count"] for info in schema.values())
    synthetic_rows = 0
    if total_rows == 0 and auto_populate_rows > 0:
        synthetic_rows = populate_synthetic_sqlite_data(db_path, schema, rows_per_table=auto_populate_rows)

    return extracted_queries, warnings, synthetic_rows


def inspect_sqlite_schema(db_path: str) -> Dict[str, Dict[str, Any]]:
    """Inspect tables, columns, primary keys, foreign keys, row counts, and indexes in SQLite."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
    )
    tables = [row[0] for row in cur.fetchall()]

    schema: Dict[str, Dict[str, Any]] = {}
    for tbl in tables:
        cur.execute(f'PRAGMA table_info("{tbl}");')
        cols = []
        pks = []
        for cid, name, col_type, notnull, dflt, pk in cur.fetchall():
            cols.append({
                "name": name,
                "type": (col_type or "TEXT").upper(),
                "pk": bool(pk),
                "notnull": bool(notnull),
            })
            if pk:
                pks.append(name.lower())

        cur.execute(f'PRAGMA foreign_key_list("{tbl}");')
        fks = [
            {
                "from_col": row[3],
                "to_table": row[2],
                "to_col": row[4],
            }
            for row in cur.fetchall()
        ]

        cur.execute(f'PRAGMA index_list("{tbl}");')
        existing_indexes: Dict[Tuple[str, ...], str] = {}
        for idx_row in cur.fetchall():
            idx_name = idx_row[1]
            cur.execute(f'PRAGMA index_info("{idx_name}");')
            idx_cols = tuple(
                r[2].lower() for r in sorted(cur.fetchall(), key=lambda x: x[0]) if r[2]
            )
            if idx_cols:
                existing_indexes[idx_cols] = idx_name
        if pks:
            existing_indexes.setdefault(tuple(pks), "PRIMARY")

        cur.execute(f'SELECT COUNT(*) FROM "{tbl}";')
        row_count = int(cur.fetchone()[0])

        schema[tbl] = {
            "columns": cols,
            "row_count": row_count,
            "foreign_keys": fks,
            "existing_indexes": existing_indexes,
        }

    conn.close()
    return schema


def inspect_mysql_schema(conn, db_name: str) -> Dict[str, Dict[str, Any]]:
    """Inspect tables, columns, foreign keys, row counts, and indexes in a live MySQL database."""
    cur = conn.cursor()
    cur.execute("SHOW TABLES;")
    tables = [row[0] for row in cur.fetchall()]

    schema: Dict[str, Dict[str, Any]] = {}
    for tbl in tables:
        cur.execute(f"SHOW COLUMNS FROM `{tbl}`;")
        cols = []
        for field, col_type, null_flag, key_flag, default, extra in cur.fetchall():
            cols.append({
                "name": field,
                "type": str(col_type).upper(),
                "pk": key_flag == "PRI",
                "notnull": null_flag == "NO",
            })

        cur.execute(
            """
            SELECT COLUMN_NAME, REFERENCED_TABLE_NAME, REFERENCED_COLUMN_NAME
            FROM information_schema.KEY_COLUMN_USAGE
            WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s AND REFERENCED_TABLE_NAME IS NOT NULL;
            """,
            (db_name, tbl),
        )
        fks = [
            {"from_col": r[0], "to_table": r[1], "to_col": r[2]}
            for r in cur.fetchall()
        ]

        cur.execute(f"SHOW INDEX FROM `{tbl}`;")
        idx_map: Dict[str, List[Tuple[int, str]]] = {}
        for row in cur.fetchall():
            idx_name = row[2]
            seq = int(row[3])
            col_name = row[4].lower() if row[4] else ""
            if col_name:
                idx_map.setdefault(idx_name, []).append((seq, col_name))
        existing_indexes = {
            tuple(c[1] for c in sorted(v, key=lambda x: x[0])): k
            for k, v in idx_map.items()
        }

        cur.execute(f"SELECT COUNT(*) FROM `{tbl}`;")
        row_count = int(cur.fetchone()[0])

        schema[tbl] = {
            "columns": cols,
            "row_count": row_count,
            "foreign_keys": fks,
            "existing_indexes": existing_indexes,
        }

    cur.close()
    return schema


def populate_synthetic_sqlite_data(
    db_path: str, schema: Dict[str, Dict[str, Any]], rows_per_table: int = 2000
) -> int:
    """
    Populate empty tables in a schema-only SQLite database with synthetic rows
    so real query execution latency and index speedups can be benchmarked.
    """
    rng = random.Random(42)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA foreign_keys = OFF;")

    # Order tables so parent tables (fewer FKs) are populated first
    ordered_tables = sorted(schema.keys(), key=lambda t: len(schema[t]["foreign_keys"]))
    inserted_ids: Dict[str, List[int]] = {}
    total_inserted = 0

    categories = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]
    cities = ["Mumbai", "Pune", "Delhi", "Bangalore", "Chennai", "Hyderabad", "Kolkata", "Jaipur"]

    for tbl in ordered_tables:
        info = schema[tbl]
        cols = info["columns"]
        fk_map = {fk["from_col"].lower(): fk for fk in info["foreign_keys"]}

        # Determine insertable columns (skip single autoincrement integer PK)
        pk_cols = [c["name"] for c in cols if c["pk"]]
        insert_cols = [
            c for c in cols
            if not (c["pk"] and len(pk_cols) == 1 and "INT" in c["type"])
        ]
        if not insert_cols:
            insert_cols = cols

        n_rows = rows_per_table
        rows = []
        for i in range(1, n_rows + 1):
            row_vals = []
            for c in insert_cols:
                cname = c["name"].lower()
                ctype = c["type"]
                if cname in fk_map:
                    ref_tbl = fk_map[cname]["to_table"]
                    ref_ids = inserted_ids.get(ref_tbl)
                    row_vals.append(rng.choice(ref_ids) if ref_ids else rng.randint(1, n_rows))
                elif c["pk"]:
                    row_vals.append(i)
                elif "INT" in ctype:
                    row_vals.append(rng.randint(1, 100))
                elif any(t in ctype for t in ("REAL", "FLOAT", "DOUBLE", "DEC", "NUM")):
                    row_vals.append(round(rng.uniform(0.0, 100.0), 2))
                elif "DATE" in ctype or "TIME" in ctype:
                    row_vals.append(f"2025-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}")
                elif "CITY" in cname:
                    row_vals.append(rng.choice(cities))
                elif "NAME" in cname or "TITLE" in cname:
                    row_vals.append(f"{tbl}_{cname}_{rng.randint(1, 500)}")
                else:
                    row_vals.append(f"{rng.choice(categories)}_{rng.randint(1, 20)}")
            rows.append(tuple(row_vals))

        col_list = ", ".join(f'"{c["name"]}"' for c in insert_cols)
        placeholders = ", ".join("?" for _ in insert_cols)
        cur.executemany(f'INSERT INTO "{tbl}" ({col_list}) VALUES ({placeholders});', rows)
        inserted_ids[tbl] = list(range(1, n_rows + 1))
        total_inserted += len(rows)

    conn.commit()
    conn.close()
    return total_inserted


# ---------------------------------------------------------------------------
# Smart Auto-Workload Generator
# ---------------------------------------------------------------------------

def _fetch_sample_value(
    sample_fn: Optional[Callable[[str, str], Any]], table: str, col: str, col_type: str
) -> Any:
    if sample_fn:
        try:
            val = sample_fn(table, col)
            if val is not None:
                return val
        except Exception:
            pass
    if "INT" in col_type:
        return 10
    if any(t in col_type for t in ("REAL", "FLOAT", "DOUBLE", "DEC", "NUM")):
        return 50.0
    return "Alpha_1"


def _format_sql_literal(val: Any) -> str:
    if isinstance(val, (int, float, Decimal)) and not isinstance(val, bool):
        return str(val)
    escaped = str(val).replace("'", "''")
    return f"'{escaped}'"


def generate_auto_workload(
    schema: Dict[str, Dict[str, Any]],
    sample_fn: Optional[Callable[[str, str], Any]] = None,
    quote_char: str = "`",
) -> List[Dict[str, Any]]:
    """
    Generate a representative SQL workload (WHERE, JOIN, ORDER BY, GROUP BY)
    directly from any database's inspected schema.
    """
    rng = random.Random(42)
    workload: List[Dict[str, Any]] = []
    qid = 1

    for tbl, info in schema.items():
        cols = info["columns"]
        non_pk_cols = [c for c in cols if not c["pk"]]
        pk_cols = [c for c in cols if c["pk"]]

        # 1. Point / Filter WHERE queries on non-PK columns
        for c in non_pk_cols[:3]:
            val = _fetch_sample_value(sample_fn, tbl, c["name"], c["type"])
            lit = _format_sql_literal(val)
            op = ">" if any(t in c["type"] for t in ("REAL", "FLOAT", "DOUBLE", "DEC")) else "="
            q_sql = f"SELECT * FROM {quote_char}{tbl}{quote_char} WHERE {quote_char}{c['name']}{quote_char} {op} {lit};"
            workload.append({
                "query_id": qid,
                "query": q_sql,
                "frequency": rng.randint(70, 160),
            })
            qid += 1

        # 2. Composite WHERE if >= 2 non-PK columns
        if len(non_pk_cols) >= 2:
            c1, c2 = non_pk_cols[0], non_pk_cols[1]
            v1 = _format_sql_literal(_fetch_sample_value(sample_fn, tbl, c1["name"], c1["type"]))
            v2 = _format_sql_literal(_fetch_sample_value(sample_fn, tbl, c2["name"], c2["type"]))
            q_sql = (
                f"SELECT * FROM {quote_char}{tbl}{quote_char} "
                f"WHERE {quote_char}{c1['name']}{quote_char} = {v1} "
                f"AND {quote_char}{c2['name']}{quote_char} = {v2};"
            )
            workload.append({
                "query_id": qid,
                "query": q_sql,
                "frequency": rng.randint(50, 95),
            })
            qid += 1

        # 3. JOIN queries via Foreign Keys
        for fk in info["foreign_keys"][:2]:
            ref_tbl = fk["to_table"]
            if ref_tbl in schema:
                q_sql = (
                    f"SELECT a.*, b.* FROM {quote_char}{tbl}{quote_char} a "
                    f"JOIN {quote_char}{ref_tbl}{quote_char} b "
                    f"ON a.{quote_char}{fk['from_col']}{quote_char} = b.{quote_char}{fk['to_col']}{quote_char} "
                    f"LIMIT 100;"
                )
                workload.append({
                    "query_id": qid,
                    "query": q_sql,
                    "frequency": rng.randint(45, 90),
                })
                qid += 1

        # 4. ORDER BY & GROUP BY queries
        if non_pk_cols:
            sort_col = non_pk_cols[-1]
            q_order = (
                f"SELECT * FROM {quote_char}{tbl}{quote_char} "
                f"ORDER BY {quote_char}{sort_col['name']}{quote_char} DESC LIMIT 50;"
            )
            workload.append({
                "query_id": qid,
                "query": q_order,
                "frequency": rng.randint(25, 45),
            })
            qid += 1

            grp_col = non_pk_cols[0]
            q_grp = (
                f"SELECT {quote_char}{grp_col['name']}{quote_char}, COUNT(*) AS cnt "
                f"FROM {quote_char}{tbl}{quote_char} "
                f"GROUP BY {quote_char}{grp_col['name']}{quote_char};"
            )
            workload.append({
                "query_id": qid,
                "query": q_grp,
                "frequency": rng.randint(20, 40),
            })
            qid += 1
        elif pk_cols:
            pk = pk_cols[0]
            val = _format_sql_literal(_fetch_sample_value(sample_fn, tbl, pk["name"], pk["type"]))
            workload.append({
                "query_id": qid,
                "query": f"SELECT * FROM {quote_char}{tbl}{quote_char} WHERE {quote_char}{pk['name']}{quote_char} = {val};",
                "frequency": rng.randint(80, 150),
            })
            qid += 1

    return workload


# ---------------------------------------------------------------------------
# Universal Analysis, Recommendation & Deduplication
# ---------------------------------------------------------------------------

def _resolve_canonical_table(raw_table: str, schema: Dict[str, Dict[str, Any]]) -> str:
    if not raw_table or raw_table == "UNKNOWN":
        return raw_table
    lower_map = {t.lower(): t for t in schema.keys()}
    return lower_map.get(raw_table.lower(), raw_table)


def _find_table_for_column(
    primary_table: str, col_name: str, schema: Dict[str, Dict[str, Any]]
) -> str:
    """Resolve which table in the schema owns a column, prioritizing primary_table."""
    col_l = col_name.lower()
    if primary_table in schema:
        tbl_cols = {c["name"].lower() for c in schema[primary_table]["columns"]}
        if col_l in tbl_cols:
            return primary_table
    for tbl, info in schema.items():
        if col_l in {c["name"].lower() for c in info["columns"]}:
            return tbl
    return primary_table


def _find_tables_for_rec(
    rec: Dict[str, Any], schema: Dict[str, Dict[str, Any]]
) -> List[str]:
    """
    Resolve all target tables in a query that own the recommended column(s).
    For multi-table JOINs (e.g., Customers c JOIN Orders o ON c.customer_id = o.customer_id),
    returns every participating table that owns the column so unindexed foreign keys
    (like Orders.customer_id) are never shadowed by an already-indexed primary key.
    """
    cols = rec.get("columns", [])
    if not cols:
        return [rec.get("table", "UNKNOWN")]

    col_l = cols[0].lower()
    primary_table = _resolve_canonical_table(rec.get("table", "UNKNOWN"), schema)
    sql = rec.get("query", "")

    query_tables: List[str] = []
    alias_to_table: Dict[str, str] = {}
    qualified_owners: List[str] = []

    if sql:
        tree = None
        for dialect in ("mysql", "sqlite"):
            try:
                tree = sqlglot.parse_one(sql, read=dialect)
                break
            except Exception:
                continue
        if tree is not None:
            for tbl_node in tree.find_all(exp.Table):
                if tbl_node.name:
                    canon = _resolve_canonical_table(tbl_node.name, schema)
                    if canon in schema and canon not in query_tables:
                        query_tables.append(canon)
                    alias_name = tbl_node.alias_or_name
                    if alias_name and canon in schema:
                        alias_to_table[alias_name.lower()] = canon

            for col_node in tree.find_all(exp.Column):
                if col_node.name and col_node.name.lower() == col_l and col_node.table:
                    owner = alias_to_table.get(col_node.table.lower()) or _resolve_canonical_table(
                        col_node.table, schema
                    )
                    if owner in schema and owner not in qualified_owners:
                        tbl_cols = {c["name"].lower() for c in schema[owner]["columns"]}
                        if col_l in tbl_cols:
                            qualified_owners.append(owner)

    if qualified_owners:
        return qualified_owners

    # Unqualified column: check all tables in the query that have this column
    owners_in_query = [
        t for t in query_tables
        if col_l in {c["name"].lower() for c in schema[t]["columns"]}
    ]
    if owners_in_query:
        return owners_in_query

    return [_find_table_for_column(primary_table, cols[0], schema)]


def analyze_and_recommend(
    workload_rows: List[Dict[str, Any]],
    schema: Dict[str, Dict[str, Any]],
    model_path: str = "models/rf_model.pkl",
) -> Dict[str, Any]:
    """
    Run Person 2 SQL AST parsing + Person 3 Rule-Based & ML recommenders
    across any database schema.
    """
    analyzed_queries: List[Dict[str, Any]] = []
    query_by_id: Dict[int, Dict[str, Any]] = {}
    for row in workload_rows:
        q_text = row["query"]
        qid = int(row.get("query_id", 1))
        freq = int(row.get("frequency", 50))
        parsed = parse_query(q_text, query_id=qid, frequency=freq)
        if parsed["table"] == "UNKNOWN":
            try:
                mysql_q = sqlglot.transpile(q_text, read="sqlite", write="mysql")[0]
                parsed = parse_query(mysql_q, query_id=qid, frequency=freq)
            except Exception:
                pass
        parsed["table"] = _resolve_canonical_table(parsed["table"], schema)
        analyzed_queries.append(parsed)
        query_by_id[qid] = parsed

    workload_summary = compute_workload_summary(analyzed_queries)
    rule_recs = generate_and_score_candidates(analyzed_queries)
    ml_recs = generate_ml_recommendations(analyzed_queries, model_path)

    # Load model once so we can compute exact ML probability even when < 60%
    rf_model = None
    try:
        import joblib
        import pandas as pd
        if os.path.exists(model_path):
            rf_model = joblib.load(model_path)
    except Exception:
        rf_model = None

    # Index ML confidence lookup by (query_id, column)
    ml_lookup = {
        (r["query_id"], tuple(c.lower() for c in r["columns"])): r["confidence_score"]
        for r in ml_recs
    }
    rule_lookup = {
        (r["query_id"], tuple(c.lower() for c in r["columns"])): r["score"]
        for r in rule_recs
    }

    def annotate_rec(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
        cols = rec["columns"]
        target_tables = _find_tables_for_rec(rec, schema)
        out_list: List[Dict[str, Any]] = []
        for tbl in target_tables:
            idx_name = generate_index_name(tbl, cols)
            cols_tuple = tuple(c.lower() for c in cols)
            existing = schema.get(tbl, {}).get("existing_indexes", {})
            existing_name = existing.get(cols_tuple)
            col_sql = ", ".join(f"`{c}`" for c in cols)
            out_list.append({
                **rec,
                "table": tbl,
                "index_name": idx_name,
                "create_index_sql": f"CREATE INDEX `{idx_name}` ON `{tbl}` ({col_sql});",
                "already_indexed": existing_name is not None,
                "existing_index_name": existing_name,
            })
        return out_list

    annotated_rules = [item for r in rule_recs for item in annotate_rec(r)]
    annotated_ml = [item for r in ml_recs for item in annotate_rec(r)]

    # Build deduplicated benchmark candidates (prefer ML+rule overlap, keep best query)
    combined_map: Dict[Tuple[str, Tuple[str, ...]], Dict[str, Any]] = {}
    for rec in annotated_rules + annotated_ml:
        tbl = rec["table"]
        if tbl not in schema:
            continue
        col_key = tuple(c.lower() for c in rec["columns"])
        # Verify column exists on target table
        valid_cols = {c["name"].lower() for c in schema[tbl]["columns"]}
        if not set(col_key).issubset(valid_cols):
            continue

        key = (tbl, col_key)
        q_id = rec["query_id"]
        r_score = rule_lookup.get((q_id, col_key), rec.get("score", 0.0))
        m_conf = ml_lookup.get((q_id, col_key), rec.get("confidence_score", 0.0))
        if m_conf == 0.0 and rf_model is not None and q_id in query_by_id and rec["columns"]:
            try:
                feats = extract_features(query_by_id[q_id], rec["columns"][0])
                m_conf = round(float(rf_model.predict_proba(pd.DataFrame([feats]))[0][1]) * 100.0, 2)
            except Exception:
                pass

        if key not in combined_map:
            combined_map[key] = {
                "query_id": q_id,
                "query": rec["query"],
                "table": tbl,
                "columns": rec["columns"],
                "index_name": rec["index_name"],
                "create_index_sql": rec["create_index_sql"],
                "already_indexed": rec["already_indexed"],
                "existing_index_name": rec["existing_index_name"],
                "rule_score": round(float(r_score), 2),
                "ml_confidence": round(float(m_conf), 2),
                "affected_query_ids": [q_id],
            }
        else:
            entry = combined_map[key]
            if q_id not in entry["affected_query_ids"]:
                entry["affected_query_ids"].append(q_id)
            if r_score > entry["rule_score"]:
                entry["rule_score"] = round(float(r_score), 2)
                entry["query_id"] = q_id
                entry["query"] = rec["query"]
            if m_conf > entry["ml_confidence"]:
                entry["ml_confidence"] = round(float(m_conf), 2)

    candidates = sorted(
        combined_map.values(),
        key=lambda x: (-x["ml_confidence"], -x["rule_score"], x["table"]),
    )

    return {
        "analyzed_queries": analyzed_queries,
        "workload_summary": workload_summary,
        "rule_recommendations": annotated_rules,
        "ml_recommendations": annotated_ml,
        "benchmark_candidates": candidates,
    }


# ---------------------------------------------------------------------------
# Empirical Benchmarking (SQLite & Live MySQL)
# ---------------------------------------------------------------------------

def _measure_sqlite_latency(
    cur: sqlite3.Cursor, sql_query: str, warmup_runs: int = 1, benchmark_runs: int = 3
) -> float:
    for _ in range(warmup_runs):
        cur.execute(sql_query)
        cur.fetchall()

    latencies = []
    for _ in range(benchmark_runs):
        t0 = time.perf_counter()
        cur.execute(sql_query)
        cur.fetchall()
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
    return sum(latencies) / len(latencies)


def _explain_sqlite(cur: sqlite3.Cursor, sql_query: str) -> str:
    try:
        cur.execute(f"EXPLAIN QUERY PLAN {sql_query}")
        rows = cur.fetchall()
        return " | ".join(str(r[-1]) for r in rows) if rows else "N/A"
    except Exception:
        return "N/A"


def _sqlite_size_bytes(conn: sqlite3.Connection, db_path: str) -> int:
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA page_count;")
        pages = cur.fetchone()[0]
        cur.execute("PRAGMA page_size;")
        page_size = cur.fetchone()[0]
        return int(pages) * int(page_size)
    except Exception:
        return os.path.getsize(db_path) if os.path.exists(db_path) else 0


def benchmark_sqlite(
    db_path: str,
    candidates: List[Dict[str, Any]],
    warmup_runs: int = 1,
    benchmark_runs: int = 3,
    progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Benchmark candidate indexes against a SQLite database with real query execution,
    EXPLAIN QUERY PLAN inspection, storage delta tracking, and DROP INDEX isolation.
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    results: List[Dict[str, Any]] = []
    total = len(candidates)

    try:
        for idx, item in enumerate(candidates, start=1):
            table = item["table"]
            columns = item["columns"]
            index_name = item.get("index_name") or generate_index_name(table, columns)
            query_sql = item.get("query") or f'SELECT * FROM "{table}" WHERE "{columns[0]}" IS NOT NULL;'

            # Translate MySQL-flavored query to SQLite if needed
            try:
                sqlite_query = sqlglot.transpile(query_sql, read="mysql", write="sqlite")[0]
            except Exception:
                sqlite_query = query_sql

            if progress_callback:
                progress_callback(idx, total, {"status": "running", "table": table, "columns": columns})

            # Verify query is runnable before benchmarking
            try:
                cur.execute(sqlite_query)
                cur.fetchall()
            except Exception:
                col_conds = " AND ".join(f'"{c}" IS NOT NULL' for c in columns)
                sqlite_query = f'SELECT * FROM "{table}" WHERE {col_conds};'

            # If already indexed (e.g., PK), measure directly without duplicate CREATE INDEX
            if item.get("already_indexed"):
                before_ms = _measure_sqlite_latency(cur, sqlite_query, warmup_runs, benchmark_runs)
                plan = _explain_sqlite(cur, sqlite_query)
                results.append({
                    "query_id": item["query_id"],
                    "table": table,
                    "columns": columns,
                    "index_name": item.get("existing_index_name") or index_name,
                    "query": query_sql,
                    "before_ms": round(before_ms, 3),
                    "after_ms": round(before_ms, 3),
                    "improvement_percent": 0.0,
                    "storage_overhead_mb": 0.0,
                    "already_indexed": True,
                    "rule_score": item.get("rule_score", 0.0),
                    "ml_confidence": item.get("ml_confidence", 0.0),
                    "plan_before": plan,
                    "plan_after": plan,
                    "timestamp": datetime.now().isoformat(),
                })
                continue

            plan_before = _explain_sqlite(cur, sqlite_query)
            before_ms = _measure_sqlite_latency(cur, sqlite_query, warmup_runs, benchmark_runs)
            size_before = _sqlite_size_bytes(conn, db_path)

            col_list = ", ".join(f'"{c}"' for c in columns)
            cur.execute(f'CREATE INDEX IF NOT EXISTS "{index_name}" ON "{table}" ({col_list});')
            conn.commit()

            plan_after = _explain_sqlite(cur, sqlite_query)
            after_ms = _measure_sqlite_latency(cur, sqlite_query, warmup_runs, benchmark_runs)
            size_after = _sqlite_size_bytes(conn, db_path)

            overhead_mb = round(max(0, size_after - size_before) / (1024.0 * 1024.0), 4)
            imp_pct = ((before_ms - after_ms) / before_ms) * 100.0 if before_ms > 0 else 0.0

            cur.execute(f'DROP INDEX IF EXISTS "{index_name}";')
            conn.commit()

            rec_out = {
                "query_id": item["query_id"],
                "table": table,
                "columns": columns,
                "index_name": index_name,
                "query": query_sql,
                "before_ms": round(before_ms, 3),
                "after_ms": round(after_ms, 3),
                "improvement_percent": round(imp_pct, 2),
                "storage_overhead_mb": overhead_mb,
                "already_indexed": False,
                "rule_score": item.get("rule_score", 0.0),
                "ml_confidence": item.get("ml_confidence", 0.0),
                "plan_before": plan_before,
                "plan_after": plan_after,
                "timestamp": datetime.now().isoformat(),
            }
            results.append(rec_out)
            if progress_callback:
                progress_callback(idx, total, {"status": "done", **rec_out})
    finally:
        conn.close()

    return results


def benchmark_mysql_universal(
    config: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Run live MySQL benchmarking on arbitrary database candidates via benchmark.run_benchmark_live,
    preserving rule_score, ml_confidence, and already_indexed metadata.
    """
    meta_map = {
        (c["table"], tuple(col.lower() for col in c["columns"])): c
        for c in candidates
    }
    raw_results = run_benchmark_live(config, candidates, progress_callback=progress_callback)
    enriched: List[Dict[str, Any]] = []
    for r in raw_results:
        key = (r["table"], tuple(col.lower() for col in r.get("columns", [])))
        meta = meta_map.get(key, {})
        enriched.append({
            **r,
            "already_indexed": meta.get("already_indexed", False),
            "rule_score": meta.get("rule_score", 0.0),
            "ml_confidence": meta.get("ml_confidence", 0.0),
        })
    return enriched


# ---------------------------------------------------------------------------
# Complete Multi-Format Report Builder
# ---------------------------------------------------------------------------

def build_complete_reports(
    db_name: str,
    engine: str,
    schema: Dict[str, Dict[str, Any]],
    analysis_out: Dict[str, Any],
    benchmark_results: List[Dict[str, Any]],
    warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Assemble the complete downloadable report bundle:
      - complete_json_str: Full JSON with schema, recommendations, and benchmarks
      - benchmark_json_str: Dashboard-compatible benchmark_results.json
      - markdown_report: Complete human-readable report (.md)
      - sql_script: Executable CREATE INDEX DDL script (.sql)
    """
    new_candidates = [c for c in analysis_out["benchmark_candidates"] if not c["already_indexed"]]
    beneficial_benchmarks = [
        r for r in benchmark_results
        if not r.get("already_indexed") and r.get("improvement_percent", 0) > 0
    ]

    avg_before = (
        sum(r["before_ms"] for r in benchmark_results) / len(benchmark_results)
        if benchmark_results else 0.0
    )
    avg_after = (
        sum(r["after_ms"] for r in benchmark_results) / len(benchmark_results)
        if benchmark_results else 0.0
    )
    avg_imp = (
        sum(r["improvement_percent"] for r in benchmark_results) / len(benchmark_results)
        if benchmark_results else 0.0
    )
    total_storage = sum(r.get("storage_overhead_mb", 0.0) for r in benchmark_results)

    sql_lines = [
        f"-- Automatic Index Recommendations for `{db_name}` ({engine})",
        f"-- Generated at: {datetime.now().isoformat()}",
        "",
    ]
    seen_ddl = set()
    for c in new_candidates:
        ddl = c["create_index_sql"]
        if ddl not in seen_ddl:
            seen_ddl.add(ddl)
            sql_lines.append(
                f"-- Table: {c['table']} | Rule Score: {c['rule_score']} | ML Confidence: {c['ml_confidence']}%"
            )
            sql_lines.append(ddl)
            sql_lines.append("")
    sql_script = "\n".join(sql_lines)

    # Serializable schema (convert tuple keys in existing_indexes to strings)
    serializable_schema = {}
    for tbl, info in schema.items():
        serializable_schema[tbl] = {
            "row_count": info["row_count"],
            "columns": info["columns"],
            "foreign_keys": info["foreign_keys"],
            "existing_indexes": {
                ", ".join(cols): idx_name
                for cols, idx_name in info["existing_indexes"].items()
            },
        }

    overall_summary = {
        "database_name": db_name,
        "engine": engine,
        "generated_at": datetime.now().isoformat(),
        "total_tables": len(schema),
        "total_rows": sum(info["row_count"] for info in schema.values()),
        "total_queries_analyzed": len(analysis_out["analyzed_queries"]),
        "rule_based_recommendations_count": len(analysis_out["rule_recommendations"]),
        "ml_recommendations_count": len(analysis_out["ml_recommendations"]),
        "unique_new_indexes_recommended": len(new_candidates),
        "benchmarked_indexes_count": len(benchmark_results),
        "beneficial_indexes_count": len(beneficial_benchmarks),
        "avg_before_ms": round(avg_before, 3),
        "avg_after_ms": round(avg_after, 3),
        "avg_improvement_percent": round(avg_imp, 2),
        "total_storage_overhead_mb": round(total_storage, 4),
    }

    # Map benchmark metrics by (table, columns) for enriched recommendation file
    bench_map: Dict[Tuple[str, Tuple[str, ...]], Dict[str, Any]] = {}
    for r in benchmark_results:
        cols_t = tuple(c.lower() for c in r.get("columns", []))
        bench_map[(r["table"], cols_t)] = r

    # Build actionable "What You Need to Know" insights
    key_insights: List[str] = []
    sorted_gains = sorted(
        beneficial_benchmarks,
        key=lambda x: (-x.get("improvement_percent", 0.0), -(x.get("before_ms", 0.0) - x.get("after_ms", 0.0))),
    )
    if sorted_gains:
        top = sorted_gains[0]
        top_cols = ", ".join(top["columns"])
        key_insights.append(
            f"Top Impact Index: `{top['index_name']}` on `{top['table']}({top_cols})` reduced query latency from "
            f"{top['before_ms']:.2f} ms to {top['after_ms']:.2f} ms ({top['improvement_percent']:.1f}% faster)."
        )
    else:
        key_insights.append(
            "No new index produced a measurable positive speedup on this dataset (tables may already be small or indexed)."
        )

    already_idx_cands = [c for c in analysis_out["benchmark_candidates"] if c["already_indexed"]]
    if already_idx_cands:
        covered_list = ", ".join(f"`{c['table']}({', '.join(c['columns'])})`" for c in already_idx_cands[:5])
        key_insights.append(
            f"Already Covered ({len(already_idx_cands)}): {covered_list} already have an index/PK — skip recreating them to avoid duplicate storage."
        )

    low_gain = [
        r for r in benchmark_results
        if not r.get("already_indexed") and r.get("improvement_percent", 0.0) <= 5.0
    ]
    if low_gain:
        low_list = ", ".join(f"`{r['table']}({', '.join(r['columns'])})`" for r in low_gain[:5])
        key_insights.append(
            f"Low-Benefit Candidates ({len(low_gain)}): {low_list} showed <=5% speedup (small table or low column selectivity); consider skipping in production."
        )

    key_insights.append(
        f"Storage vs. Speed Trade-Off: Applying the tested indexes averages {avg_imp:.1f}% faster reads "
        f"at a total footprint of {total_storage:.4f} MB. Note that secondary indexes speed up SELECT/JOIN/ORDER BY queries "
        f"while adding small overhead to INSERT/UPDATE/DELETE writes."
    )
    key_insights.append(
        "Scoring Guide: Rule Score = Sum(frequency x clause_weight) where WHERE=1.0, JOIN=1.5, ORDER BY=0.5 (threshold > 20). "
        "ML Confidence (%) is the Random Forest probability that indexing the column is beneficial."
    )

    recommendations_payload = []
    for c in analysis_out["benchmark_candidates"]:
        cols_t = tuple(col.lower() for col in c["columns"])
        b = bench_map.get((c["table"], cols_t), {})
        imp = b.get("improvement_percent")
        if c["already_indexed"]:
            action = f"Skip (already covered by {c['existing_index_name']})"
        elif imp is not None and imp <= 0:
            action = "Optional / Skip (no latency gain observed)"
        else:
            action = "Apply CREATE INDEX"

        recommendations_payload.append({
            "table": c["table"],
            "columns": c["columns"],
            "index_name": c["index_name"],
            "create_index_sql": c["create_index_sql"],
            "recommended_action": action,
            "already_indexed": c["already_indexed"],
            "existing_index_name": c["existing_index_name"],
            "rule_score": c["rule_score"],
            "ml_confidence": c["ml_confidence"],
            "affected_query_ids": c["affected_query_ids"],
            "representative_query": c["query"],
            "before_ms": b.get("before_ms"),
            "after_ms": b.get("after_ms"),
            "improvement_percent": imp,
            "storage_overhead_mb": b.get("storage_overhead_mb"),
        })

    analysis_payload = {
        "metadata": overall_summary,
        "key_insights": key_insights,
        "warnings": warnings or [],
        "database_schema": serializable_schema,
        "workload_summary": analysis_out["workload_summary"],
        "analyzed_workload": analysis_out["analyzed_queries"],
    }

    complete_bundle = {
        "metadata": overall_summary,
        "key_insights": key_insights,
        "warnings": warnings or [],
        "database_schema": serializable_schema,
        "workload_summary": analysis_out["workload_summary"],
        "analyzed_workload": analysis_out["analyzed_queries"],
        "rule_based_recommendations": analysis_out["rule_recommendations"],
        "ml_recommendations": analysis_out["ml_recommendations"],
        "deduplicated_index_candidates": recommendations_payload,
        "benchmark_results": benchmark_results,
        "recommended_create_index_script": sql_script,
    }

    # Build Markdown Executive Report
    md = [
        f"# Automatic Index Recommendation & Benchmark Report — `{db_name}`",
        "",
        f"- **Engine:** {engine}",
        f"- **Generated At:** {overall_summary['generated_at']}",
        f"- **Tables Inspected:** {overall_summary['total_tables']} ({overall_summary['total_rows']:,} total rows)",
        f"- **Queries Analyzed:** {overall_summary['total_queries_analyzed']}",
        f"- **Unique New Indexes Recommended:** {overall_summary['unique_new_indexes_recommended']}",
        f"- **Average Before / After Latency:** {overall_summary['avg_before_ms']:.2f} ms → {overall_summary['avg_after_ms']:.2f} ms (**{overall_summary['avg_improvement_percent']:.2f}%** avg speedup)",
        f"- **Total Index Storage Overhead:** {overall_summary['total_storage_overhead_mb']:.4f} MB",
        "",
        "## 1. Database Schema Overview",
        "",
        "| Table | Rows | Columns | Existing Indexes |",
        "|---|---:|---|---|",
    ]
    for tbl, s_info in serializable_schema.items():
        col_names = ", ".join(c["name"] for c in s_info["columns"])
        idx_names = ", ".join(f"`{v}` ({k})" for k, v in s_info["existing_indexes"].items()) or "None"
        md.append(f"| `{tbl}` | {s_info['row_count']:,} | {col_names} | {idx_names} |")

    md.extend([
        "",
        "## 2. Recommended `CREATE INDEX` Statements",
        "",
        "```sql",
        sql_script.strip(),
        "```",
        "",
        "## 3. Empirical Benchmark Results",
        "",
        "| Query ID | Table | Column(s) | Index Name | Rule Score | ML Conf (%) | Before (ms) | After (ms) | Speedup (%) | Storage (MB) |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in benchmark_results:
        cols_s = ", ".join(r["columns"]) if isinstance(r.get("columns"), list) else str(r.get("columns", ""))
        md.append(
            f"| {r['query_id']} | `{r['table']}` | `{cols_s}` | `{r['index_name']}` | "
            f"{r.get('rule_score', 0):.1f} | {r.get('ml_confidence', 0):.1f}% | "
            f"{r['before_ms']:.3f} | {r['after_ms']:.3f} | {r['improvement_percent']:.2f}% | "
            f"{r.get('storage_overhead_mb', 0):.4f} |"
        )

    md.extend([
        "",
        "## 4. What You Need to Know (Key Takeaways & DBA Guidance)",
        "",
    ])
    for ins in key_insights:
        md.append(f"- {ins}")

    return {
        "overall_summary": overall_summary,
        "key_insights": key_insights,
        "complete_bundle": complete_bundle,
        "recommendations_json_str": json.dumps(recommendations_payload, indent=2),
        "analysis_json_str": json.dumps(analysis_payload, indent=2),
        "complete_json_str": json.dumps(complete_bundle, indent=2),
        "benchmark_json_str": json.dumps(benchmark_results, indent=2),
        "markdown_report": "\n".join(md),
        "sql_script": sql_script,
    }
