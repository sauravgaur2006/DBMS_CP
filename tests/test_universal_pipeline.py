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
            self.assertIn("What You Need to Know", reports["markdown_report"])
            self.assertGreater(len(reports["key_insights"]), 0)
            self.assertGreater(len(json.loads(reports["recommendations_json_str"])), 0)
            self.assertIn("workload_summary", json.loads(reports["analysis_json_str"]))
            self.assertEqual(len(json.loads(reports["benchmark_json_str"])), len(bench_results))
        finally:
            if os.path.exists(db_path):
                os.remove(db_path)

    def test_03_mysqldump_and_auto_workload(self):
        mysqldump_sql = """
        /*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
        DROP TABLE IF EXISTS `emp`;
        CREATE TABLE `emp` (
          `emp_id` int NOT NULL AUTO_INCREMENT,
          `name` varchar(100) NOT NULL,
          `dept` varchar(50) NOT NULL,
          `salary` decimal(10,2) DEFAULT NULL,
          PRIMARY KEY (`emp_id`),
          KEY `idx_dept_existing` (`dept`)
        ) ENGINE=InnoDB AUTO_INCREMENT=10 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
        LOCK TABLES `emp` WRITE;
        INSERT INTO `emp` VALUES (1,'Alice','Eng',90000.00),(2,'Bob','Sales',70000.00);
        UNLOCK TABLES;
        """
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
            db_path = tf.name

        try:
            q, warnings, synth = load_sql_file_into_sqlite(mysqldump_sql, db_path, dialect="mysql", auto_populate_rows=100)
            self.assertEqual(q, [])
            self.assertEqual(synth, 0)  # already had 2 rows
            schema = inspect_sqlite_schema(db_path)
            self.assertIn("emp", schema)
            self.assertIn(("dept",), schema["emp"]["existing_indexes"])

            auto_wl = generate_auto_workload(schema, quote_char="`")
            ao = analyze_and_recommend(auto_wl, schema, model_path="models/rf_model.pkl")
            self.assertGreater(len(ao["benchmark_candidates"]), 0)
            dept_cand = next(c for c in ao["benchmark_candidates"] if c["columns"] == ["dept"])
            self.assertTrue(dept_cand["already_indexed"])
        finally:
            if os.path.exists(db_path):
                os.remove(db_path)


if __name__ == "__main__":
    unittest.main()
