import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from qdrant_client import models


SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from evals.qdrant_connectivity_benchmark import (
    benchmark_read_queries,
    exception_summary,
    run_disposable_probe,
    vector_configuration,
)


class QdrantConnectivityBenchmarkTests(unittest.TestCase):
    def test_reads_single_unnamed_vector_configuration(self):
        collection = SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=models.VectorParams(
                        size=3,
                        distance=models.Distance.COSINE,
                    )
                )
            )
        )

        self.assertEqual(
            vector_configuration(collection),
            (3, models.Distance.COSINE),
        )

    def test_disposable_probe_creates_upserts_queries_and_deletes(self):
        client = Mock()
        client.query_points.return_value = SimpleNamespace(
            points=[
                SimpleNamespace(payload={"probe_marker": "qdrant-connectivity"})
            ]
        )

        result = run_disposable_probe(
            client,
            3,
            models.Distance.COSINE,
            authorized=True,
        )

        self.assertEqual(
            result,
            {"create": True, "upsert": True, "query": True},
        )
        client.create_collection.assert_called_once()
        client.upsert.assert_called_once()
        client.query_points.assert_called_once()
        client.delete_collection.assert_called_once()

    def test_disposable_probe_requires_explicit_write_authorization(self):
        client = Mock()

        with self.assertRaises(PermissionError):
            run_disposable_probe(client, 3, models.Distance.COSINE)

        client.create_collection.assert_not_called()
        client.upsert.assert_not_called()

    def test_read_query_benchmark_reports_successes_and_percentiles(self):
        client = Mock()
        client.query_points.return_value = SimpleNamespace(points=[])

        result = benchmark_read_queries(
            client,
            "evaluation-collection",
            vector_size=3,
            warmups=1,
            iterations=3,
        )

        self.assertEqual(result["success_count"], 3)
        self.assertEqual(result["error_count"], 0)
        self.assertIsNotNone(result["latency_ms"]["p50"])
        self.assertEqual(client.query_points.call_count, 4)

    def test_exception_summary_does_not_expose_exception_text(self):
        result = exception_summary(RuntimeError("do-not-print-this"))

        self.assertEqual(result, {"type": "RuntimeError", "status_code": None})
        self.assertNotIn("do-not-print-this", str(result))


if __name__ == "__main__":
    unittest.main()
