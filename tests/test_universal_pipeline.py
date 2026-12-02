"""
Unit and Integration Tests for Universal SQL Database Index Recommender
=======================================================================
Tests arbitrary SQLite databases, .sql file loading & transpilation,
auto-workload generation, dual rule/ML scoring, SQLite empirical benchmarking,
and complete report generation (JSON, Markdown, CREATE INDEX SQL script).
"""

import json
import os
import tempfile
import unittest

from recommendation.universal_pipeline import (
    analyze_and_recommend,
    benchmark_sqlite,
    build_complete_reports,
    generate_auto_workload,
    inspect_sqlite_schema,
    load_sql_file_into_sqlite,
    parse_workload_csv_bytes,
    parse_workload_sql_text,
)


class TestUniversalPipeline(unittest.TestCase):

    def test_01_parse_csv_and_sql_workloads(self):
        csv_data = b"query_id,query,frequency\n1,SELECT * FROM Orders WHERE customer_id = 5;,120\n2,SELECT * FROM Customers WHERE city = 'Pune';,80\n"
        parsed_csv = parse_workload_csv_bytes(csv_data)
        self.assertEqual(len(parsed_csv), 2)
        self.assertEqual(parsed_csv[0]["frequency"], 120)

        sql_text = "SELECT * FROM Products WHERE category = 'Books';\nSELECT * FROM Orders ORDER BY amount DESC LIMIT 10;"
        parsed_sql = parse_workload_sql_text(sql_text, default_freq=75)
        self.assertEqual(len(parsed_sql), 2)
        self.assertEqual(parsed_sql[1]["frequency"], 75)

    def test_02_sql_schema_transpile_autoseed_benchmark_and_reports(self):
        sample_sql = """
        CREATE TABLE Users (
            user_id INT AUTO_INCREMENT PRIMARY KEY,
            username VARCHAR(60) NOT NULL,
            city VARCHAR(50) NOT NULL
        ) ENGINE=InnoDB;
        CREATE TABLE Invoices (
            invoice_id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            status VARCHAR(20) NOT NULL,
            total DECIMAL(10,2) NOT NULL,
            FOREIGN KEY (user_id) REFERENCES Users(user_id)
        ) ENGINE=InnoDB;
        SELECT * FROM Users WHERE city = 'Mumbai';
        SELECT * FROM Invoices WHERE user_id = 10;
        """

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
            db_path = tf.name

        try:
            extracted_queries, warnings, synth_rows = load_sql_file_into_sqlite(
                sample_sql, db_path, dialect="mysql", auto_populate_rows=1000
            )
            self.assertEqual(len(extracted_queries), 2)
            self.assertEqual(synth_rows, 2000)

            schema = inspect_sqlite_schema(db_path)
            self.assertIn("Users", schema)
            self.assertIn("Invoices", schema)
            self.assertEqual(schema["Users"]["row_count"], 1000)
            self.assertEqual(schema["Invoices"]["row_count"], 1000)

            # Also verify auto-workload generation from arbitrary schema
            auto_wl = generate_auto_workload(schema)
            self.assertGreater(len(auto_wl), 2)

            analysis_out = analyze_and_recommend(
                extracted_queries + auto_wl,
                schema,
                model_path="models/rf_model.pkl",
            )
            candidates = analysis_out["benchmark_candidates"]
            self.assertGreater(len(candidates), 0)

            bench_results = benchmark_sqlite(
                db_path,
                candidates[:6],
                warmup_runs=1,
                benchmark_runs=2,
            )
            self.assertEqual(len(bench_results), len(candidates[:6]))
            for r in bench_results:
                self.assertGreater(r["before_ms"], 0)
                self.assertGreater(r["after_ms"], 0)
                self.assertIn("plan_before", r)
                self.assertIn("plan_after", r)

            reports = build_complete_reports(
                db_name="test_billing",
                engine="SQLite (Transpiled from SQL)",
                schema=schema,
                analysis_out=analysis_out,
                benchmark_results=bench_results,
                warnings=warnings,
            )
            parsed_bundle = json.loads(reports["complete_json_str"])
            self.assertEqual(parsed_bundle["metadata"]["database_name"], "test_billing")
            self.assertIn("CREATE INDEX", reports["sql_script"])
            self.assertIn("# Automatic Index Recommendation & Benchmark Report", reports["markdown_report"])
            self.assertEqual(len(json.loads(reports["benchmark_json_str"])), len(bench_results))
        finally:
            if os.path.exists(db_path):
                os.remove(db_path)


if __name__ == "__main__":
    unittest.main()
