import unittest

from ml_engine.predict_event import predict_event


class TestPredictionPipeline(unittest.TestCase):

    def test_low_risk_event(self):
        results = predict_event("login_success", 0, 1)

        self.assertEqual(len(results), 6)
        self.assertIn(results[0], ["NORMAL", "ANOMALY"])
        self.assertIn(results[2], ["NORMAL", "ANOMALY"])
        self.assertEqual(results[4], 10)
        self.assertEqual(results[5], "LOW")

    def test_borderline_normal_event(self):
        results = predict_event("file_access", 0, 4)

        self.assertEqual(results[4], 40)
        self.assertEqual(results[5], "LOW")

    def test_high_risk_event(self):
        results = predict_event(
            "multiple_login_failures", 12, 9
        )

        self.assertEqual(results[4], 100)
        self.assertEqual(results[5], "HIGH")


if __name__ == "__main__":
    unittest.main()
