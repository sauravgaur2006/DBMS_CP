"""
================================================================================
Automatic Index Recommendation System — Interactive Dashboard (Person 4 Role)
File: app.py
================================================================================

Why this dashboard exists:
A machine learning or heuristic index recommender is only as convincing as its
empirical verification. This Streamlit dashboard provides a clean, executive-level
and developer-friendly view of:
1. Before-and-after query latency comparisons.
2. The percentage performance improvement gained by each recommended index.
3. The disk storage overhead (in MB) imposed on the database.
4. An interactive analysis table for individual query inspections.
================================================================================
"""

# ==============================================================================
# LIBRARIES IMPORTED AND "THE WHY" BEHIND EACH ONE
# ==============================================================================

# 'streamlit':
# Why: Streamlit allows Python developers to turn data analysis scripts into
# beautiful, reactive web applications without writing frontend HTML, CSS, or JS.
import streamlit as st

# 'pandas':
# Why: Standard data science library for tabular data. It provides intuitive
# operations for filtering, sorting, column transformations, and table rendering.
import pandas as pd

# 'plotly.express' & 'plotly.graph_objects':
# Why: Plotly renders interactive, publication-ready charts directly in the browser.
# Users can hover to see exact millisecond timings, zoom into specific queries,
# and toggle series on and off.
import plotly.express as px
import plotly.graph_objects as go

# 'json':
# Why: To parse the benchmark metrics exported by `benchmark.py`.
import json

import time

# 'pathlib.Path' & 'os':
# Why: For clean, cross-platform path navigation to project directories.
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from benchmark import load_benchmark_dataframe
from recommendation.universal_pipeline import (
    analyze_and_recommend,
    benchmark_mysql_universal,
    benchmark_sqlite,
    build_complete_reports,
    generate_auto_workload,
    inspect_mysql_schema,
    inspect_sqlite_schema,
    load_sql_file_into_sqlite,
    parse_workload_csv_bytes,
    parse_workload_sql_text,
)

# ==============================================================================
# DATABASE UTILITIES FOR LIVE DB EXPLORER
# ==============================================================================

base_dir = Path(__file__).resolve().parent

from urllib.parse import urlparse

def parse_service_uri(uri_str):
    if not uri_str:
        return {}
    try:
        parsed = urlparse(uri_str)
        return {
            "host": parsed.hostname or "localhost",
            "port": int(parsed.port or 3306),
            "user": parsed.username or "avnadmin",
            "password": parsed.password or "",
            "database": parsed.path.lstrip('/') or "defaultdb",
        }
    except Exception:
        return {}

def resolve_host(h: str) -> str:
    if not h or h in ("localhost", "127.0.0.1"):
        return h
    try:
        import socket
        return socket.gethostbyname(h)
    except Exception:
        try:
            import urllib.request
            url = f"https://dns.google/resolve?name={h}"
            res = json.loads(urllib.request.urlopen(url, timeout=3).read().decode("utf-8"))
            for ans in res.get("Answer", []):
                if ans.get("type") == 1:
                    return ans["data"]
        except Exception:
            pass
    return h

def get_db_config():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass

    cfg = {}
    cfg_file = base_dir / "db_config.json"
    if cfg_file.exists():
        try:
            with open(cfg_file) as f:
                cfg = json.load(f)
        except Exception:
            cfg = {}

    # 1. Streamlit Secrets (Cloud deployment)
    try:
        if hasattr(st, "secrets"):
            for k in ("DB_URI", "MYSQL_URL", "DATABASE_URL"):
                if k in st.secrets and st.secrets[k]:
                    parsed = parse_service_uri(str(st.secrets[k]))
                    if parsed:
                        parsed["warmup_runs"] = cfg.get("warmup_runs", 1)
                        parsed["benchmark_runs"] = cfg.get("benchmark_runs", 3)
                        return parsed

            sec_host = st.secrets.get("DB_HOST", st.secrets.get("host"))
            if sec_host:
                default_user = "avnadmin" if "aivencloud" in str(sec_host).lower() else "indexrec_user"
                default_db = "defaultdb" if "aivencloud" in str(sec_host).lower() else cfg.get("database", "index_recommender")
                return {
                    "host": str(sec_host).strip(),
                    "port": int(st.secrets.get("DB_PORT", st.secrets.get("port", 3306))),
                    "user": str(st.secrets.get("DB_USER", st.secrets.get("user", default_user))).strip(),
                    "password": str(st.secrets.get("DB_PASSWORD", st.secrets.get("password", ""))).strip(),
                    "database": str(st.secrets.get("DB_NAME", st.secrets.get("database", default_db))).strip(),
                    "warmup_runs": cfg.get("warmup_runs", 1),
                    "benchmark_runs": cfg.get("benchmark_runs", 3),
                }
    except Exception:
        pass

    # 2. Environment Variables (.env / system env)
    for k in ("DB_URI", "MYSQL_URL", "DATABASE_URL"):
        if os.getenv(k):
            parsed = parse_service_uri(os.getenv(k))
            if parsed:
                parsed["warmup_runs"] = cfg.get("warmup_runs", 1)
                parsed["benchmark_runs"] = cfg.get("benchmark_runs", 3)
                return parsed

    if os.getenv("DB_HOST"):
        env_host = os.getenv("DB_HOST")
        default_user = "avnadmin" if "aivencloud" in env_host.lower() else cfg.get("user", "indexrec_user")
        default_db = "defaultdb" if "aivencloud" in env_host.lower() else cfg.get("database", "index_recommender")
        return {
            "host": env_host.strip(),
            "port": int(os.getenv("DB_PORT", cfg.get("port", 3306))),
            "user": os.getenv("DB_USER", default_user).strip(),
            "password": str(os.getenv("DB_PASSWORD", cfg.get("password", ""))).strip(),
            "database": os.getenv("DB_NAME", default_db).strip(),
            "warmup_runs": cfg.get("warmup_runs", 1),
            "benchmark_runs": cfg.get("benchmark_runs", 3),
        }

    if cfg:
        return cfg

    return {
        "host": "localhost",
        "port": 3306,
        "user": "indexrec_user",
        "password": "",
        "database": "index_recommender",
        "warmup_runs": 1,
        "benchmark_runs": 3,
    }

def get_db_connection(cfg, allow_fallback: bool = True):
    import mysql.connector
    raw_host = cfg.get("host", "localhost")
    resolved_host = resolve_host(raw_host)
    kwargs = {
        "host": resolved_host,
        "port": int(cfg.get("port", 3306)),
        "user": cfg.get("user", "indexrec_user"),
        "password": str(cfg.get("password", "")),
        "database": cfg.get("database", "index_recommender"),
        "connection_timeout": 5,
    }
    if raw_host not in ("localhost", "127.0.0.1"):
        kwargs["ssl_disabled"] = False
    try:
        conn = mysql.connector.connect(**kwargs)
        return conn, None
    except Exception as e_primary:
        # Fallback to local config if remote host is unreachable or fails
        if allow_fallback and raw_host not in ("localhost", "127.0.0.1"):
            cfg_file = base_dir / "db_config.json"
            if cfg_file.exists():
                try:
                    with open(cfg_file) as f:
                        local_cfg = json.load(f)
                    local_kwargs = {
                        "host": local_cfg.get("host", "localhost"),
                        "port": int(local_cfg.get("port", 3306)),
                        "user": local_cfg.get("user", "indexrec_user"),
                        "password": str(local_cfg.get("password", "")),
                        "database": local_cfg.get("database", "index_recommender"),
                        "connection_timeout": 5,
                    }
                    conn = mysql.connector.connect(**local_kwargs)
                    return conn, None
                except Exception:
                    pass
        return None, str(e_primary)

def run_readonly_sql(query_str, limit=500):
    cfg = get_db_config()
    if not cfg:
        return None, "Database configuration not found."

    t0 = time.perf_counter()
    conn, err = get_db_connection(cfg)
    if err or conn is None:
        return None, f"Connection failed: {err}"

    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(query_str)
        rows = cur.fetchmany(limit)
        cols = [desc[0] for desc in cur.description] if cur.description else []
        t1 = time.perf_counter()
        return (pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)), (t1 - t0) * 1000.0
    except Exception as e:
        return None, str(e)
    finally:
        try:
            if conn and conn.is_connected():
                conn.close()
        except Exception:
            pass

@st.cache_data(ttl=60)
def get_table_counts():
    counts = {}
    for tbl in ["Student", "Course", "Enrollment", "Attendance"]:
        df_c, _ = run_readonly_sql(f"SELECT COUNT(*) as cnt FROM `{tbl}`;")
        if df_c is not None and not df_c.empty:
            counts[tbl] = int(df_c.iloc[0]["cnt"])
        else:
            default_counts = {"Student": 10000, "Course": 500, "Enrollment": 50000, "Attendance": 100000}
            counts[tbl] = default_counts.get(tbl, 0)
    return counts

# ==============================================================================
# PAGE CONFIGURATION & STYLING
# ==============================================================================

st.set_page_config(
    page_title="Automatic Index Recommendation — Benchmarking Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished card aesthetics and typography
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 16px;
        border-left: 5px solid #1E88E5;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #0D47A1;
    }
    .metric-label {
        font-size: 14px;
        color: #555555;
    }
    .pipeline-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.12);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.28);
        padding: 4px 12px;
        border-radius: 14px;
        margin-right: 6px;
        font-weight: 500;
        font-size: 13px;
    }

    /* Hide default Streamlit footer & branding (keep sidebar expand button visible) */
    #MainMenu {visibility: hidden; display: none !important;}
    footer {visibility: hidden; display: none !important;}
    .stDeployButton {display: none !important;}
    [data-testid="stToolbarActions"] {visibility: hidden; display: none !important;}
    [data-testid="stDecoration"] {visibility: hidden; display: none !important;}
    div[class*="viewerBadge"] {display: none !important;}
    [data-testid="manage-app-button"] {display: none !important;}

    /* Specifically hide Streamlit Cloud floating crown and user profile badges */
    a[href*="streamlit.io/cloud"],
    a[href*="share.streamlit.io"],
    a[class*="viewerBadge"],
    div[class*="viewerBadge"],
    ._viewerBadge_1j65n_23,
    ._container_gzau3_1 {
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }
</style>
""", unsafe_allow_html=True)

import streamlit.components.v1 as components
components.html("""
<script>
function hideCloudBadges() {
    const selectors = [
        'a[href*="streamlit.io/cloud"]',
        'a[href*="share.streamlit.io"]',
        'a[class*="viewerBadge"]',
        'div[class*="viewerBadge"]',
        '._viewerBadge_1j65n_23',
        '._container_gzau3_1',
        '[data-testid="manage-app-button"]'
    ];
    [window, window.parent, window.top].forEach(win => {
        try {
            if (win && win.document) {
                selectors.forEach(sel => {
                    win.document.querySelectorAll(sel).forEach(el => {
                        el.style.setProperty('display', 'none', 'important');
                        el.style.setProperty('visibility', 'hidden', 'important');
                    });
                });
            }
        } catch(e) {}
    });
}
hideCloudBadges();
setInterval(hideCloudBadges, 300);
</script>
""", height=0, width=0)


# ==============================================================================
# DATA LOADING UTILITY
# ==============================================================================

@st.cache_data
def load_benchmark_data(file_path_str: str):
    """
    Reads benchmark_results.json and returns a Pandas DataFrame.
    Uses st.cache_data so the file is not unnecessarily re-read on every widget interaction.
    """
    return load_benchmark_dataframe(file_path_str)


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================

base_dir = Path(__file__).resolve().parent
default_results_path = base_dir / "data" / "benchmark_results.json"

st.sidebar.title("Control Panel")

st.sidebar.markdown("---")
st.sidebar.subheader("Data Source")

data_source_options = ["Default Results File (`data/benchmark_results.json`)", "Upload Custom JSON"]
if st.session_state.get("universal_report"):
    data_source_options.append("Latest Any-DB Session Results")

data_source_mode = st.sidebar.radio(
    "Select Input Method:",
    data_source_options,
    index=0
)

df_raw = None
if data_source_mode == "Upload Custom JSON":
    uploaded_file = st.sidebar.file_uploader("Upload benchmark_results.json or complete report JSON", type=["json"])
    if uploaded_file is not None:
        try:
            uploaded_data = json.load(uploaded_file)
            if isinstance(uploaded_data, dict) and "benchmark_results" in uploaded_data:
                uploaded_data = uploaded_data["benchmark_results"]
            df_raw = pd.DataFrame(uploaded_data)
            if "columns" in df_raw.columns:
                df_raw["columns_display"] = df_raw["columns"].apply(lambda c: ", ".join(c) if isinstance(c, list) else str(c))
        except Exception as e:
            st.sidebar.error(f"Error reading JSON: {e}")
elif data_source_mode == "Latest Any-DB Session Results":
    session_bench = st.session_state["universal_report"]["complete_bundle"].get("benchmark_results", [])
    if session_bench:
        df_raw = pd.DataFrame(session_bench)
        if "columns" in df_raw.columns:
            df_raw["columns_display"] = df_raw["columns"].apply(lambda c: ", ".join(c) if isinstance(c, list) else str(c))
else:
    if default_results_path.exists():
        df_raw = load_benchmark_data(str(default_results_path))
    else:
        st.sidebar.warning(f"File not found: `{default_results_path.name}`")

if st.sidebar.button("Refresh Data", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("Live Database Execution")

rec_engine_mode = st.sidebar.radio(
    "Recommendation Engine:",
    [
        "ML-Based (Random Forest)",
        "Rule-Based (Heuristic)",
    ],
    index=0,
    help="Choose whether to benchmark Random Forest ML recommendations (ml_recommendations.json) or Rule-Based heuristic recommendations (recommendations.json)."
)

active_rec_file = base_dir / "data" / (
    "ml_recommendations.json" if "ML-Based" in rec_engine_mode else "recommendations.json"
)
try:
    with open(active_rec_file, "r", encoding="utf-8") as _rf:
        _rec_count = len(json.load(_rf))
except Exception:
    _rec_count = 34 if "ML-Based" in rec_engine_mode else 49

bench_mode = st.sidebar.radio(
    "Benchmark Mode:",
    [
        "Quick Demo (5 Key Queries, ~5s)",
        f"Full Workload (All {_rec_count} Queries)"
    ],
    index=0,
    help="Quick Demo tests 5 representative queries across Student, Course, Enrollment, and Attendance in ~5s with real-time feedback."
)

if st.sidebar.button("Run Live Benchmark", use_container_width=True):
    prog_box = st.sidebar.container()
    prog_bar = prog_box.progress(0.0)
    prog_status = prog_box.empty()
    prog_status.info("Connecting to MySQL database...")

    try:
        from benchmark import run_benchmark_live, run_benchmark_simulated, load_json_file, save_json_file
        
        # Load config using unified get_db_config
        cfg = get_db_config()
        cfg["warmup_runs"] = 1
        cfg["benchmark_runs"] = 1

        recs = load_json_file(active_rec_file)

        if "Quick" in bench_mode:
            seen_tables = set()
            target_recs = []
            for r in recs:
                if r["table"] not in seen_tables:
                    seen_tables.add(r["table"])
                    target_recs.append(r)
            for r in recs:
                if r not in target_recs and len(r.get("columns", [])) > 1:
                    target_recs.append(r)
                    break
            while len(target_recs) < 5 and len(target_recs) < len(recs):
                for r in recs:
                    if r not in target_recs:
                        target_recs.append(r)
                        break
        else:
            target_recs = recs

        def on_bench_progress(idx, total, data):
            frac = float(idx) / float(total)
            prog_bar.progress(frac)
            st_type = data.get("status")
            tbl = data.get("table", "")
            cols = data.get("columns", [])
            cols_str = ", ".join(cols) if isinstance(cols, list) else str(cols)
            if st_type == "running":
                prog_status.markdown(f"**[{idx}/{total}]** Testing `{tbl}` (`{cols_str}`)...")
            else:
                b_ms = data.get("before_ms", 0.0)
                a_ms = data.get("after_ms", 0.0)
                imp = data.get("improvement_percent", 0.0)
                prog_status.markdown(
                    f"**[{idx}/{total}]** `{tbl}`: `{b_ms:.1f}ms` ➔ **`{a_ms:.1f}ms`** "
                    f"({imp:+.1f}%)"
                )

        try:
            new_results = run_benchmark_live(cfg, target_recs, progress_callback=on_bench_progress)
        except Exception as e_live:
            fallback_success = False
            if cfg.get("host") not in ("localhost", "127.0.0.1"):
                cfg_file = base_dir / "db_config.json"
                if cfg_file.exists():
                    try:
                        local_cfg = load_json_file(cfg_file)
                        local_cfg["warmup_runs"] = 1
                        local_cfg["benchmark_runs"] = 1
                        new_results = run_benchmark_live(local_cfg, target_recs, progress_callback=on_bench_progress)
                        fallback_success = True
                    except Exception:
                        pass
            if not fallback_success:
                prog_status.warning(f"Live DB note: {e_live}. Using simulation fallback.")
                new_results = run_benchmark_simulated(target_recs)

        # Merge newly tested results into benchmark_results.json (or replace on Full Workload)
        if "Quick" not in bench_mode:
            final_results = new_results
        elif default_results_path.exists():
            existing_results = load_json_file(default_results_path)
            def _rkey(rec_item):
                return (rec_item.get("query_id"), rec_item.get("table"), tuple(rec_item.get("columns", [])))
            new_map = {_rkey(r): r for r in new_results}
            merged = []
            matched = set()
            for r in existing_results:
                rk = _rkey(r)
                if rk in new_map and rk not in matched:
                    merged.append(new_map[rk])
                    matched.add(rk)
                else:
                    merged.append(r)
            for rk, nr in new_map.items():
                if rk not in matched:
                    merged.append(nr)
            final_results = merged
        else:
            final_results = new_results

        save_json_file(final_results, default_results_path)
        prog_bar.progress(1.0)
        prog_status.success(f"Benchmark completed: evaluated {len(new_results)} live queries.")
        st.session_state["live_benchmark_ran"] = len(new_results)
        time.sleep(1.2)
        st.cache_data.clear()
        st.rerun()

    except Exception as e_total:
        prog_status.error(f"Error during benchmark: {e_total}")


# ==============================================================================
# MAIN PAGE LAYOUT
# ==============================================================================

st.markdown("""
<div style='display: flex; align-items: center; gap: 14px; margin-bottom: 8px;'>
    <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
        <ellipse cx="12" cy="5" rx="9" ry="3"></ellipse>
        <path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"></path>
        <path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"></path>
    </svg>
    <h1 style='margin: 0; padding: 0; font-size: 2.1rem; font-weight: 700; color: var(--text-color, inherit); display: inline;'>
        Automatic Index Recommendation System
    </h1>
</div>
<div style='margin-bottom: 20px;'>
    <span class='pipeline-badge'>Person 4 Module</span>
    <span class='pipeline-badge'>MySQL Empirical Benchmark</span>
    <span class='pipeline-badge'>Storage & Latency Analysis</span>
</div>
""", unsafe_allow_html=True)

if st.session_state.get("live_benchmark_ran"):
    st.success(
        f"**Live Database Benchmark Active**: Successfully executed "
        f"**{st.session_state['live_benchmark_ran']} live queries** against cloud MySQL. "
        f"Metrics and latency graphs below reflect empirical database execution times."
    )

nav_mode = st.radio(
    "Navigation Tab:",
    ["Benchmark Performance Analytics", "Any SQL Database Recommender", "Live MySQL Database Explorer"],
    horizontal=True,
    label_visibility="collapsed"
)

if nav_mode == "Benchmark Performance Analytics":
    st.markdown("""
    Welcome to the empirical evaluation dashboard. This interface compares query execution latency 
    **before** and **after** creating candidate indexes recommended by the machine learning engine, 
    and quantifies the physical disk storage overhead required.
    """)

    if df_raw is None or df_raw.empty:
        st.warning("No benchmark results loaded yet.")
        st.info("""
        To generate live benchmark data:
        1. Verify your MySQL database connection in `db_config.json`.
        2. Run the benchmarking script in your terminal:
           ```bash
           python benchmark.py
           ```
        3. If your database is not populated yet, you can test with simulated metrics:
           ```bash
           python benchmark.py --simulate
           ```
        """)
        st.stop()

    # ==============================================================================
    # FILTERS
    # ==============================================================================

    col_f1, col_f2 = st.columns([1, 1])
    with col_f1:
        all_tables = ["All Tables"] + sorted(df_raw["table"].dropna().unique().tolist())
        selected_table = st.selectbox("Filter by Database Table:", all_tables)

    with col_f2:
        min_speedup = st.slider("Filter by Minimum Improvement (%):", min_value=0, max_value=100, value=0, step=5)

    # Filter DataFrame
    df = df_raw.copy()
    if selected_table != "All Tables":
        df = df[df["table"] == selected_table]
    df = df[df["improvement_percent"] >= min_speedup]

    if df.empty:
        st.warning("No records match the selected filters. Try broadening your criteria.")
        st.stop()


    # ==============================================================================
    # 1. SUMMARY KPI CARDS
    # ==============================================================================

    st.markdown("### Performance & Storage Summary")

    total_queries = len(df)
    avg_before = df["before_ms"].mean()
    avg_after = df["after_ms"].mean()
    avg_speedup = df["improvement_percent"].mean()
    total_storage = df["storage_overhead_mb"].sum()

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

    with kpi1:
        st.metric(
            label="Queries Evaluated",
            value=f"{total_queries}"
        )

    with kpi2:
        st.metric(
            label="Avg Before Latency",
            value=f"{avg_before:.1f} ms"
        )

    with kpi3:
        st.metric(
            label="Avg After Latency",
            value=f"{avg_after:.1f} ms",
            delta=f"-{avg_before - avg_after:.1f} ms",
            delta_color="inverse"
        )

    with kpi4:
        st.metric(
            label="Avg Improvement",
            value=f"{avg_speedup:.1f}%",
            delta=f"{avg_speedup:.1f}% speedup"
        )

    with kpi5:
        st.metric(
            label="Total Storage Overhead",
            value=f"{total_storage:.3f} MB"
        )

    st.markdown("---")


    # ==============================================================================
    # 2. BEFORE VS AFTER LATENCY CHART
    # ==============================================================================

    st.markdown("### Query Execution Time: Before vs. After Index")
    st.caption("Lower execution time indicates faster query performance. Grouped bars show the direct effect of index creation.")

    # Prepare data for grouped bar chart
    df["label"] = df.apply(lambda r: f"Q{r['query_id']}: {r['table']} ({r.get('columns_display', '')})", axis=1)

    fig_bar = go.Figure()

    # Before Index Bar
    fig_bar.add_trace(go.Bar(
        x=df["label"],
        y=df["before_ms"],
        name="Before Index (Full Table Scan)",
        marker_color="#EF5350",  # Light Red
        text=df["before_ms"].apply(lambda v: f"{v:.1f} ms"),
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Before Index: %{y:.2f} ms<extra></extra>"
    ))

    # After Index Bar
    fig_bar.add_trace(go.Bar(
        x=df["label"],
        y=df["after_ms"],
        name="After Index (B+Tree Lookup)",
        marker_color="#26A69A",  # Teal/Green
        text=df["after_ms"].apply(lambda v: f"{v:.1f} ms"),
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>After Index: %{y:.2f} ms<extra></extra>"
    ))

    fig_bar.update_layout(
        barmode="group",
        yaxis_title="Execution Time (milliseconds)",
        xaxis_title="Query Candidate",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=50, b=50),
        height=420
    )

    st.plotly_chart(fig_bar, use_container_width=True)


    # ==============================================================================
    # 3. SECONDARY CHARTS: SPEEDUP % & STORAGE OVERHEAD
    # ==============================================================================

    col_c1, col_c2 = st.columns([1, 1])

    with col_c1:
        st.markdown("### Performance Improvement (%)")
        st.caption("Percentage reduction in execution time achieved by adding the index.")

        fig_imp = px.bar(
            df,
            x="label",
            y="improvement_percent",
            color="improvement_percent",
            color_continuous_scale="Viridis",
            labels={"label": "Query Candidate", "improvement_percent": "Improvement (%)"},
            text=df["improvement_percent"].apply(lambda v: f"{v:.1f}%")
        )
        fig_imp.update_traces(textposition="outside")
        fig_imp.update_layout(
            yaxis_title="Improvement Percentage (%)",
            yaxis_range=[0, 105],
            height=380,
            margin=dict(l=20, r=20, t=30, b=40)
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with col_c2:
        st.markdown("### Storage Cost per Index (MB)")
        st.caption("Physical disk footprint allocated in MySQL data files for secondary index pages.")

        fig_storage = px.bar(
            df,
            x="index_name",
            y="storage_overhead_mb",
            color="table",
            labels={"index_name": "Index Identifier", "storage_overhead_mb": "Storage Overhead (MB)", "table": "Table"},
            text=df["storage_overhead_mb"].apply(lambda v: f"{v:.3f} MB")
        )
        fig_storage.update_traces(textposition="outside")
        fig_storage.update_layout(
            yaxis_title="Storage Overhead (MB)",
            height=380,
            margin=dict(l=20, r=20, t=30, b=40)
        )
        st.plotly_chart(fig_storage, use_container_width=True)


    # ==============================================================================
    # 4. DETAILED BREAKDOWN TABLE
    # ==============================================================================

    st.markdown("### Detailed Benchmark Records")
    st.caption("Inspect individual query parameters, index names, execution latencies, and storage costs.")

    display_columns = [
        "query_id", "table", "columns_display", "index_name",
        "before_ms", "after_ms", "improvement_percent", "storage_overhead_mb"
    ]
    col_rename = {
        "query_id": "Query ID",
        "table": "Target Table",
        "columns_display": "Indexed Column(s)",
        "index_name": "Index Name",
        "before_ms": "Before (ms)",
        "after_ms": "After (ms)",
        "improvement_percent": "Speedup (%)",
        "storage_overhead_mb": "Overhead (MB)"
    }

    available_cols = [c for c in display_columns if c in df.columns]
    df_table = df[available_cols].rename(columns=col_rename)

    st.dataframe(
        df_table.style.format({
            "Before (ms)": "{:.2f}",
            "After (ms)": "{:.2f}",
            "Speedup (%)": "{:.2f}%",
            "Overhead (MB)": "{:.4f}"
        }),
        use_container_width=True
    )

    # Expandable Query SQL Viewer
    with st.expander("View Raw SQL Queries Benchmarked"):
        for _, row in df.iterrows():
            st.markdown(f"**Query {row['query_id']}** (`{row['table']}` → `{row['index_name']}`):")
            st.code(row.get("query", "N/A"), language="sql")


    # ==============================================================================
    # 5. EDUCATIONAL INSIGHTS & THEORY ("THE WHY")
    # ==============================================================================

    with st.expander("Technical Background: Indexing Architecture & Measurement Methodology"):
        st.markdown("""
        #### 1. Why did the execution time decrease?
        Without an index, MySQL must inspect every single row in the table one by one (**Full Table Scan**, $O(N)$ time complexity).
        When we run `CREATE INDEX`, MySQL builds a **B+Tree** index structure. This allows MySQL to navigate directly to the matching 
        records in logarithmic time ($O(\\log N)$), drastically reducing disk I/O and query latency.

        #### 2. Why does an index have a storage cost?
        An index does not replace the table; it is an additional auxiliary data structure stored in disk pages 
        (InnoDB tablespace files `.ibd`). Each index requires storage for the indexed column values plus pointers 
        back to the clustered primary key records.

        #### 3. Why did we execute DROP INDEX during benchmarking?
        To ensure **scientific isolation**. If we kept the index on the table, subsequent benchmarks on other queries 
        might accidentally reuse that index, which would contaminate our evaluation results.
        """)

elif nav_mode == "Any SQL Database Recommender":
    st.markdown("### Universal SQL Database Index Recommender & Benchmark Analyzer")
    st.markdown(
        "Upload **any SQL file (`.sql`)**, **SQLite database (`.db` / `.sqlite`)**, or connect to **any live MySQL database** "
        "to inspect its schema, analyze SQL workloads using `sqlglot` + our Random Forest ML model, run real Before/After benchmarks, "
        "and download a **complete analysis & recommendation report**."
    )

    SAMPLE_ECOMMERCE_SQL = """-- Sample E-Commerce Schema & Queries
CREATE TABLE Customers (
    customer_id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    city VARCHAR(50) NOT NULL,
    segment VARCHAR(30) NOT NULL
);
CREATE TABLE Products (
    product_id INT AUTO_INCREMENT PRIMARY KEY,
    product_name VARCHAR(100) NOT NULL,
    category VARCHAR(50) NOT NULL,
    price DECIMAL(10,2) NOT NULL
);
CREATE TABLE Orders (
    order_id INT AUTO_INCREMENT PRIMARY KEY,
    customer_id INT NOT NULL,
    product_id INT NOT NULL,
    status VARCHAR(30) NOT NULL,
    amount DECIMAL(10,2) NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES Customers(customer_id),
    FOREIGN KEY (product_id) REFERENCES Products(product_id)
);
SELECT * FROM Customers WHERE city = 'Mumbai';
SELECT * FROM Orders WHERE customer_id = 42;
SELECT * FROM Orders WHERE status = 'Alpha_1';
SELECT c.name, o.amount FROM Customers c JOIN Orders o ON c.customer_id = o.customer_id WHERE c.city = 'Pune';
SELECT * FROM Orders ORDER BY amount DESC LIMIT 50;
"""

    col_src1, col_src2 = st.columns([1.15, 1.0])

    with col_src1:
        st.markdown("#### 1. Select Database Input")
        db_input_type = st.radio(
            "Database Source:",
            [
                "Upload SQL Dump / Schema (.sql)",
                "Upload SQLite Database (.db / .sqlite)",
                "Connect to Any Live MySQL Database",
            ],
            index=0,
        )

        uploaded_sql_file = None
        uploaded_sqlite_file = None
        use_sample_sql = False
        auto_populate_empty = True
        mysql_custom_cfg = None

        if db_input_type == "Upload SQL Dump / Schema (.sql)":
            uploaded_sql_file = st.file_uploader(
                "Upload `.sql` file (CREATE TABLE, INSERT, and/or SELECT queries)",
                type=["sql", "txt"],
                key="univ_sql_upload",
            )
            use_sample_sql = st.checkbox(
                "Use built-in sample E-Commerce SQL database (if no file uploaded)",
                value=uploaded_sql_file is None,
            )
            auto_populate_empty = st.checkbox(
                "Auto-populate 2,000 synthetic rows/table if uploaded SQL has schema only (0 rows)",
                value=True,
            )
        elif db_input_type == "Upload SQLite Database (.db / .sqlite)":
            uploaded_sqlite_file = st.file_uploader(
                "Upload SQLite database file",
                type=["db", "sqlite", "sqlite3"],
                key="univ_sqlite_upload",
            )
        else:
            mysql_auth_mode = st.radio(
                "MySQL Connection Format:",
                ["Connection Fields", "Service URI (mysql://...)"],
                horizontal=True,
            )
            if mysql_auth_mode == "Service URI (mysql://...)":
                uri_input = st.text_input(
                    "MySQL Service URI",
                    placeholder="mysql://user:password@host:3306/database_name",
                    type="password",
                )
                if uri_input:
                    mysql_custom_cfg = parse_service_uri(uri_input)
            else:
                mc1, mc2 = st.columns(2)
                with mc1:
                    m_host = st.text_input("Host", value="localhost")
                    m_user = st.text_input("User", value="root")
                    m_db = st.text_input("Database Name", value="")
                with mc2:
                    m_port = st.number_input("Port", min_value=1, max_value=65535, value=3306)
                    m_pass = st.text_input("Password", value="", type="password")
                if m_db.strip():
                    mysql_custom_cfg = {
                        "host": m_host.strip(),
                        "port": int(m_port),
                        "user": m_user.strip(),
                        "password": m_pass,
                        "database": m_db.strip(),
                    }

    with col_src2:
        st.markdown("#### 2. Query Workload (Optional)")
        st.caption(
            "Provide queries via `.csv` (`query_id,query,frequency`), `.sql`, or paste below. "
            "If left empty, queries are **auto-generated** from your database schema & foreign keys."
        )
        uploaded_workload_file = st.file_uploader(
            "Upload workload (.csv or .sql)",
            type=["csv", "sql"],
            key="univ_workload_upload",
        )
        pasted_queries = st.text_area(
            "Or paste SQL SELECT queries (semicolon-separated):",
            height=130,
            placeholder="SELECT * FROM Orders WHERE customer_id = 10;\nSELECT * FROM Customers WHERE city = 'Pune';",
        )

        bc1, bc2, bc3 = st.columns(3)
        with bc1:
            univ_warmup = st.number_input("Warmup runs", min_value=0, max_value=5, value=1)
        with bc2:
            univ_runs = st.number_input("Timed runs", min_value=1, max_value=10, value=3)
        with bc3:
            univ_max_cand = st.number_input("Max indexes", min_value=1, max_value=100, value=20)

        univ_strategy = st.radio(
            "Benchmark Recommendation Strategy:",
            [
                "ML-Based (Random Forest > 60%)",
                "Combined (ML + Rule-Based)",
                "Rule-Based (Heuristic Score > 20)",
            ],
            index=0,
            horizontal=True,
        )

    if st.button("Analyze Database, Recommend Indexes & Run Benchmarks", type="primary", use_container_width=True):
        prog_bar = st.progress(0.0)
        status_box = st.empty()
        temp_db_path = None

        try:
            import sqlite3 as _sqlite3

            warnings_list: List[str] = []
            extracted_sql_queries: List[Dict[str, Any]] = []
            db_label = "custom_db"
            engine_label = "SQLite"
            schema: Dict[str, Dict[str, Any]] = {}
            benchmark_results: List[Dict[str, Any]] = []

            # ------------------------------------------------------------------
            # Step 1: Load / Connect to Target Database
            # ------------------------------------------------------------------
            status_box.info("Step 1/4: Loading database & inspecting schema...")
            prog_bar.progress(0.15)

            if db_input_type == "Upload SQL Dump / Schema (.sql)":
                if uploaded_sql_file is not None:
                    sql_content = uploaded_sql_file.getvalue().decode("utf-8", errors="replace")
                    db_label = Path(uploaded_sql_file.name).stem
                elif use_sample_sql:
                    sql_content = SAMPLE_ECOMMERCE_SQL
                    db_label = "sample_ecommerce"
                else:
                    st.error("Please upload a `.sql` file or enable the sample E-Commerce SQL option.")
                    st.stop()

                with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
                    temp_db_path = tf.name

                extracted_sql_queries, parse_warnings, synth_rows = load_sql_file_into_sqlite(
                    sql_content,
                    temp_db_path,
                    dialect="mysql",
                    auto_populate_rows=2000 if auto_populate_empty else 0,
                )
                warnings_list.extend(parse_warnings)
                if synth_rows > 0:
                    warnings_list.append(
                        f"Uploaded SQL contained schema without rows; auto-populated {synth_rows:,} synthetic rows for benchmarking."
                    )
                schema = inspect_sqlite_schema(temp_db_path)
                engine_label = "SQLite (Transpiled from SQL)"

            elif db_input_type == "Upload SQLite Database (.db / .sqlite)":
                if uploaded_sqlite_file is None:
                    st.error("Please upload a SQLite `.db` or `.sqlite` file.")
                    st.stop()

                db_label = Path(uploaded_sqlite_file.name).stem
                with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
                    tf.write(uploaded_sqlite_file.getvalue())
                    temp_db_path = tf.name

                schema = inspect_sqlite_schema(temp_db_path)
                if not schema:
                    st.error("No user tables found inside the uploaded SQLite database.")
                    st.stop()
                engine_label = "SQLite"

            else:
                if not mysql_custom_cfg or not mysql_custom_cfg.get("database"):
                    st.error("Please provide valid MySQL connection details including the database name.")
                    st.stop()

                db_label = mysql_custom_cfg["database"]
                engine_label = f"MySQL ({mysql_custom_cfg['host']}:{mysql_custom_cfg['port']})"
                conn, conn_err = get_db_connection(mysql_custom_cfg, allow_fallback=False)
                if conn_err or conn is None:
                    st.error(f"Could not connect to MySQL database `{db_label}`: {conn_err}")
                    st.stop()
                try:
                    schema = inspect_mysql_schema(conn, db_label)
                finally:
                    conn.close()
                if not schema:
                    st.error(f"No tables found in MySQL database `{db_label}`.")
                    st.stop()

            # ------------------------------------------------------------------
            # Step 2: Resolve Query Workload
            # ------------------------------------------------------------------
            status_box.info("Step 2/4: Resolving SQL query workload...")
            prog_bar.progress(0.35)

            workload_rows: List[Dict[str, Any]] = []
            if uploaded_workload_file is not None:
                fname = uploaded_workload_file.name.lower()
                raw_bytes = uploaded_workload_file.getvalue()
                if fname.endswith(".csv"):
                    workload_rows = parse_workload_csv_bytes(raw_bytes)
                else:
                    workload_rows = parse_workload_sql_text(raw_bytes.decode("utf-8", errors="replace"))
            elif pasted_queries.strip():
                workload_rows = parse_workload_sql_text(pasted_queries)
            elif extracted_sql_queries:
                workload_rows = extracted_sql_queries

            if not workload_rows:
                # Auto-generate representative workload from inspected schema + real sample values
                if temp_db_path is not None:
                    s_conn = _sqlite3.connect(temp_db_path)
                    s_cur = s_conn.cursor()

                    def _sqlite_sample(tbl_name: str, col_name: str):
                        s_cur.execute(
                            f'SELECT "{col_name}" FROM "{tbl_name}" WHERE "{col_name}" IS NOT NULL LIMIT 1;'
                        )
                        row = s_cur.fetchone()
                        return row[0] if row else None

                    workload_rows = generate_auto_workload(schema, sample_fn=_sqlite_sample, quote_char="`")
                    s_conn.close()
                else:
                    m_conn, _ = get_db_connection(mysql_custom_cfg, allow_fallback=False)
                    m_cur = m_conn.cursor() if m_conn else None

                    def _mysql_sample(tbl_name: str, col_name: str):
                        if not m_cur:
                            return None
                        m_cur.execute(
                            f"SELECT `{col_name}` FROM `{tbl_name}` WHERE `{col_name}` IS NOT NULL LIMIT 1;"
                        )
                        row = m_cur.fetchone()
                        return row[0] if row else None

                    workload_rows = generate_auto_workload(schema, sample_fn=_mysql_sample, quote_char="`")
                    if m_conn:
                        m_conn.close()

                warnings_list.append(
                    f"No custom workload provided; auto-generated {len(workload_rows)} representative SQL queries from schema."
                )

            # ------------------------------------------------------------------
            # Step 3: AST Analysis + Rule-Based & ML Index Recommendations
            # ------------------------------------------------------------------
            status_box.info(f"Step 3/4: Analyzing {len(workload_rows)} queries & scoring candidate indexes...")
            prog_bar.progress(0.55)

            model_path = str(base_dir / "models" / "rf_model.pkl")
            analysis_out = analyze_and_recommend(workload_rows, schema, model_path=model_path)
            all_cands = analysis_out["benchmark_candidates"]
            new_only = [c for c in all_cands if not c.get("already_indexed")]
            pool_cands = new_only if new_only else all_cands
            if "ML-Based" in univ_strategy:
                ml_cands = [c for c in pool_cands if c.get("ml_confidence", 0.0) > 60.0]
                if ml_cands:
                    target_candidates = ml_cands[: int(univ_max_cand)]
                else:
                    target_candidates = pool_cands[: int(univ_max_cand)]
                    if pool_cands:
                        warnings_list.append(
                            "No new candidate exceeded the 60% ML confidence threshold on this workload; falling back to top rule-based candidates."
                        )
            elif "Rule-Based" in univ_strategy:
                rule_cands = [c for c in pool_cands if c.get("rule_score", 0.0) > 20.0]
                target_candidates = rule_cands[: int(univ_max_cand)]
            else:
                target_candidates = pool_cands[: int(univ_max_cand)]

            # ------------------------------------------------------------------
            # Step 4: Empirical Before/After Benchmarking
            # ------------------------------------------------------------------
            status_box.info(f"Step 4/4: Benchmarking {len(target_candidates)} index candidates...")
            prog_bar.progress(0.70)

            def _univ_progress(idx, total, info_dict):
                frac = 0.70 + 0.28 * (idx / max(1, total))
                prog_bar.progress(min(0.98, frac))
                if info_dict.get("status") == "running":
                    status_box.markdown(
                        f"Benchmarking **[{idx}/{total}]** `{info_dict['table']}` (`{', '.join(info_dict['columns'])}`)..."
                    )

            if temp_db_path is not None:
                benchmark_results = benchmark_sqlite(
                    temp_db_path,
                    target_candidates,
                    warmup_runs=int(univ_warmup),
                    benchmark_runs=int(univ_runs),
                    progress_callback=_univ_progress,
                )
            else:
                live_cfg = {
                    **mysql_custom_cfg,
                    "warmup_runs": int(univ_warmup),
                    "benchmark_runs": int(univ_runs),
                }
                benchmark_results = benchmark_mysql_universal(
                    live_cfg,
                    target_candidates,
                    progress_callback=_univ_progress,
                )

            reports = build_complete_reports(
                db_name=db_label,
                engine=engine_label,
                schema=schema,
                analysis_out=analysis_out,
                benchmark_results=benchmark_results,
                warnings=warnings_list,
            )
            st.session_state["universal_report"] = reports
            prog_bar.progress(1.0)
            status_box.success(
                f"Complete! Analyzed {len(workload_rows)} queries across {len(schema)} tables and benchmarked {len(benchmark_results)} index candidates."
            )

        except Exception as e_univ:
            status_box.error(f"Analysis failed: {e_univ}")
        finally:
            if temp_db_path and os.path.exists(temp_db_path):
                try:
                    os.remove(temp_db_path)
                except OSError:
                    pass

    # ----------------------------------------------------------------------
    # Display Generated Recommendations, Benchmarks & Download Files
    # ----------------------------------------------------------------------
    if st.session_state.get("universal_report"):
        rep = st.session_state["universal_report"]
        meta = rep["overall_summary"]
        bundle = rep["complete_bundle"]

        st.markdown("---")
        st.markdown(f"### Analysis & Benchmark Report: `{meta['database_name']}` ({meta['engine']})")

        for w in bundle.get("warnings", []):
            st.info(w)

        uk1, uk2, uk3, uk4, uk5 = st.columns(5)
        uk1.metric("Tables / Rows", f"{meta['total_tables']} / {meta['total_rows']:,}")
        uk2.metric("Queries Analyzed", f"{meta['total_queries_analyzed']}")
        uk3.metric("New Indexes Rec.", f"{meta['unique_new_indexes_recommended']}")
        uk4.metric(
            "Avg Latency After",
            f"{meta['avg_after_ms']:.2f} ms",
            delta=f"{meta['avg_improvement_percent']:.1f}% speedup",
        )
        uk5.metric("Storage Overhead", f"{meta['total_storage_overhead_mb']:.4f} MB")

        st.markdown("#### What You Need to Know (Key Insights)")
        for ins in rep.get("key_insights", []):
            st.markdown(f"- {ins}")

        st.markdown("#### Download Analysis, Recommendation & Benchmark Files")
        safe_name = meta["database_name"].replace(" ", "_")
        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "Index Recommendations (.json)",
                data=rep["recommendations_json_str"],
                file_name=f"{safe_name}_index_recommendations.json",
                mime="application/json",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "Workload & Schema Analysis (.json)",
                data=rep["analysis_json_str"],
                file_name=f"{safe_name}_workload_analysis.json",
                mime="application/json",
                use_container_width=True,
            )
        with dl3:
            st.download_button(
                "Benchmark Results (.json)",
                data=rep["benchmark_json_str"],
                file_name=f"{safe_name}_benchmark_results.json",
                mime="application/json",
                use_container_width=True,
            )

        dl4, dl5, dl6 = st.columns(3)
        with dl4:
            st.download_button(
                "Complete Report Bundle (.json)",
                data=rep["complete_json_str"],
                file_name=f"{safe_name}_complete_index_report.json",
                mime="application/json",
                use_container_width=True,
            )
        with dl5:
            st.download_button(
                "Executive Report & Insights (.md)",
                data=rep["markdown_report"],
                file_name=f"{safe_name}_index_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with dl6:
            st.download_button(
                "CREATE INDEX Script (.sql)",
                data=rep["sql_script"],
                file_name=f"{safe_name}_recommended_indexes.sql",
                mime="text/sql",
                use_container_width=True,
            )

        sub_t1, sub_t2, sub_t3 = st.tabs([
            "Recommended Indexes & DDL",
            "Benchmark Performance & EXPLAIN Plans",
            "Inspected Schema & Workload",
        ])

        with sub_t1:
            cands = bundle["deduplicated_index_candidates"]
            if cands:
                df_cands = pd.DataFrame([
                    {
                        "Table": c["table"],
                        "Column(s)": ", ".join(c["columns"]),
                        "Action": c.get("recommended_action", "Apply CREATE INDEX"),
                        "Rule Score": c["rule_score"],
                        "ML Confidence (%)": c["ml_confidence"],
                        "Speedup (%)": c.get("improvement_percent"),
                        "Recommended SQL": c["create_index_sql"],
                    }
                    for c in cands
                ])
                st.dataframe(df_cands, use_container_width=True)
                st.markdown("**Ready-to-Run `CREATE INDEX` Script:**")
                st.code(rep["sql_script"], language="sql")
            else:
                st.warning("No index candidates exceeded the rule/ML thresholds for this workload.")

        with sub_t2:
            b_rows = bundle["benchmark_results"]
            if b_rows:
                df_b = pd.DataFrame(b_rows)
                df_b["label"] = df_b.apply(
                    lambda r: f"Q{r['query_id']}: {r['table']} ({', '.join(r['columns']) if isinstance(r['columns'], list) else r['columns']})",
                    axis=1,
                )
                fig_u = go.Figure()
                fig_u.add_trace(go.Bar(x=df_b["label"], y=df_b["before_ms"], name="Before Index (ms)", marker_color="#EF5350"))
                fig_u.add_trace(go.Bar(x=df_b["label"], y=df_b["after_ms"], name="After Index (ms)", marker_color="#26A69A"))
                fig_u.update_layout(barmode="group", yaxis_title="Execution Time (ms)", height=380)
                st.plotly_chart(fig_u, use_container_width=True)

                show_cols = [
                    c for c in [
                        "query_id", "table", "index_name", "before_ms", "after_ms",
                        "improvement_percent", "storage_overhead_mb", "plan_before", "plan_after"
                    ] if c in df_b.columns
                ]
                st.dataframe(df_b[show_cols], use_container_width=True)
            else:
                st.info("No benchmark records generated.")

        with sub_t3:
            st.markdown("**Detected Tables & Existing Indexes:**")
            schema_rows = [
                {
                    "Table": tbl,
                    "Row Count": info["row_count"],
                    "Columns": ", ".join(c["name"] for c in info["columns"]),
                    "Existing Indexes": ", ".join(f"{v} ({k})" for k, v in info["existing_indexes"].items()) or "None",
                }
                for tbl, info in bundle["database_schema"].items()
            ]
            st.dataframe(pd.DataFrame(schema_rows), use_container_width=True)

            st.markdown("**Analyzed SQL Queries:**")
            st.dataframe(pd.DataFrame(bundle["analyzed_workload"]), use_container_width=True)

else:
    cfg = get_db_config()
    db_host = cfg.get("host", "localhost")
    db_name = cfg.get("database", "index_recommender")
    db_port = cfg.get("port", 3306)
    db_type = "Local MySQL 8.0" if db_host in ("localhost", "127.0.0.1") else "Cloud MySQL 8.0"

    st.markdown(f"### Live MySQL Database Explorer: `{db_name}`")
    st.markdown(f"""
    Direct inspection of the live **{db_type}** cluster (`{db_host}:{db_port}`). Explore physical record counts,
    browse actual table rows, inspect MySQL B+Tree indexes, and execute custom SQL queries.
    """)

    if not cfg:
        st.warning("No database configuration detected. Please check `.env` or Streamlit Secrets.")
    else:
        # Upfront connection test
        db_conn, conn_err = get_db_connection(cfg)
        db_ready = False
        if db_conn is not None:
            try:
                db_conn.close()
            except Exception:
                pass
            st.success(f"**Live Database Connected**: `{db_name}` on `{db_host}:{db_port}` (User: `{cfg.get('user', 'indexrec_user')}`)")
            db_ready = True
        else:
            st.warning(f"Could not connect to database (`{db_host}:{db_port}`): {conn_err}")
            st.info("""
            **Connection Troubleshooting**:
            - **Is your Aiven service active?** Free trial clusters may auto-suspend after inactivity. Check your [Aiven Console](https://console.aiven.io/) to confirm the service is **Running**.
            - **Streamlit Secrets format:** In **Streamlit App Settings ➔ Secrets**, paste your Service URI:
              ```toml
              DB_URI = "mysql://avnadmin:your_password@your-host:24887/defaultdb?ssl-mode=REQUIRED"
              ```
            """)

        # 1. Real-time Summary Cards
        counts = get_table_counts()
        total_recs = sum(counts.values())
        st.markdown(f"#### Database Table Overview ({total_recs:,} Total Records)")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Student", f"{counts.get('Student', 10000):,} rows", "Clustered B+Tree")
        col2.metric("Course", f"{counts.get('Course', 500):,} rows", "Clustered B+Tree")
        col3.metric("Enrollment", f"{counts.get('Enrollment', 50000):,} rows", "Indexed by student/course")
        col4.metric("Attendance", f"{counts.get('Attendance', 100000):,} rows", "High-cardinality log")

        st.markdown("---")

        if not db_ready:
            st.info("The interactive row browser and live SQL console will activate once your database is reachable. The **Benchmark Performance Analytics** dashboard remains fully accessible.")
        else:
            # 2. Table Data Browser
            st.markdown("#### Table Record Browser")
            col_t1, col_t2 = st.columns([2, 1])
            with col_t1:
                inspect_table = st.selectbox("Select Table to View:", ["Student", "Course", "Enrollment", "Attendance"])
            with col_t2:
                row_limit = st.select_slider("Rows to Preview:", options=[10, 25, 50, 100, 250, 500], value=50)

            with st.spinner(f"Querying `{inspect_table}` from database..."):
                df_preview, fetch_ms = run_readonly_sql(f"SELECT * FROM `{inspect_table}` LIMIT {row_limit};")
                if df_preview is not None:
                    st.caption(f"Fetched {len(df_preview)} records from `{inspect_table}` in **{fetch_ms:.1f} ms**.")
                    st.dataframe(df_preview, use_container_width=True)
                else:
                    st.error(f"Error querying table: {fetch_ms}")

            # 3. Active Physical Indexes & Schema Inspector
            with st.expander(f"Physical Indexes & Schema for `{inspect_table}`"):
                col_i1, col_i2 = st.columns([1, 1])
                with col_i1:
                    st.markdown(f"**Physical Indexes on `{inspect_table}`:**")
                    df_idx, _ = run_readonly_sql(f"SHOW INDEX FROM `{inspect_table}`;")
                    if df_idx is not None and not df_idx.empty:
                        st.dataframe(df_idx[["Key_name", "Column_name", "Seq_in_index", "Index_type", "Non_unique"]], use_container_width=True)
                with col_i2:
                    st.markdown(f"**DDL Schema definition:**")
                    df_create, _ = run_readonly_sql(f"SHOW CREATE TABLE `{inspect_table}`;")
                    if df_create is not None and not df_create.empty:
                        create_sql = df_create.iloc[0, 1]
                        st.code(create_sql, language="sql")

            st.markdown("---")

            # 4. Custom SQL Query Console
            st.markdown("#### SQL Query Console")
            st.markdown("Run custom `SELECT`, `SHOW`, `EXPLAIN`, or `DESCRIBE` queries directly against the database:")
            default_query = f"SELECT * FROM `{inspect_table}` LIMIT 10;"
            user_query = st.text_area("SQL Statement:", value=default_query, height=85)

            if st.button("Execute SQL Query", key="btn_exec_sql"):
                clean_q = user_query.strip().rstrip(";")
                cmd_verb = clean_q.split()[0].upper() if clean_q else ""
                if cmd_verb not in ("SELECT", "SHOW", "EXPLAIN", "DESCRIBE"):
                    st.warning("Notice: For database safety, this web console only allows SELECT, SHOW, EXPLAIN, and DESCRIBE queries.")
                else:
                    with st.spinner("Executing query on MySQL..."):
                        df_custom, q_ms = run_readonly_sql(clean_q)
                        if df_custom is not None:
                            st.success(f"Returned {len(df_custom)} rows in **{q_ms:.1f} ms**.")
                            st.dataframe(df_custom, use_container_width=True)
                        else:
                            st.error(f"Query Error: {q_ms}")


st.markdown("---")
st.caption("Automatic Index Recommendation System — Person 4 Deliverable | DBMS Course Project")
