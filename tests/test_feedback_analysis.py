import os
import sys
import unittest
from io import BytesIO, StringIO
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from utils.sentiment import _fallback_sentiment
import utils.sentiment as sentiment_module
import utils.summarizer as summarizer_module
from utils.summarizer import _concerns, _fallback_summary, _positive_observations
from utils.data_processor import (
    calculate_metrics,
    dataframe_to_csv_bytes,
    load_feedback_csv,
    process_feedback_dataframe,
)
from utils.advanced_analysis import advanced_insights, identify_concerns, prioritize_concerns


class FeedbackAnalysisTests(unittest.TestCase):
    def test_required_individual_feedback_cases(self):
        cases = [
            ("The management is supportive and the workplace is excellent.", "Positive"),
            ("The workload is excessive and employees are unhappy with salary.", "Negative"),
            ("The office has three meeting rooms and two conference rooms.", "Neutral"),
            ("The management is supportive, but the workload is excessive.", "Mixed"),
        ]
        for text, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(_fallback_sentiment(text), expected)

    def test_positive_feedback(self):
        self.assertEqual(
            _fallback_sentiment("The team is supportive and the environment is excellent."),
            "Positive",
        )

    def test_negative_feedback(self):
        self.assertEqual(
            _fallback_sentiment("The workload is awful and management is poor."),
            "Negative",
        )

    def test_neutral_feedback(self):
        self.assertEqual(_fallback_sentiment("Please send the policy document."), "Neutral")

    def test_mixed_feedback(self):
        feedback = (
            "The management is supportive and the working environment is excellent. "
            "However, the workload is too high, and employees need better work-life "
            "balance and salary improvements."
        )
        self.assertEqual(_fallback_sentiment(feedback), "Mixed")

    def test_mixed_sample_observations_and_concerns(self):
        feedback = (
            "The management is supportive and the working environment is excellent. "
            "However, the workload is too high, and employees need better work-life "
            "balance and salary improvements."
        )
        positives = " ".join(_positive_observations([feedback]))
        concerns = " ".join(_concerns([feedback]))

        self.assertIn("supportive", positives.lower())
        self.assertIn("excellent", positives.lower())
        self.assertIn("high workload", concerns.lower())
        self.assertIn("work-life balance", concerns.lower())
        self.assertIn("salary", concerns.lower())

        summary = _fallback_summary([feedback])
        self.assertNotIn("No major concerns", summary["concerns"])
        self.assertTrue(summary["concerns"])
        self.assertIn("both", summary["summary"].lower())

    def test_valid_csv_multiple_entries_and_sentiments(self):
        csv_file = StringIO(
            "feedback\n"
            "The team is supportive and excellent.\n"
            "The workload is awful and management is poor.\n"
            "Please send the policy document.\n"
        )
        raw_df = load_feedback_csv(csv_file)
        analyzed_df = process_feedback_dataframe(raw_df)

        self.assertEqual(len(analyzed_df), 3)
        self.assertIn("Positive", analyzed_df["sentiment"].tolist())
        self.assertIn("Negative", analyzed_df["sentiment"].tolist())
        self.assertIn("Neutral", analyzed_df["sentiment"].tolist())
        self.assertIn("positive_observations", analyzed_df.columns)
        self.assertIn("main_concerns", analyzed_df.columns)

    def test_duplicate_feedback_entries_are_preserved_and_counted(self):
        csv_file = StringIO(
            "feedback\n"
            "The team is supportive and excellent.\n"
            "The team is supportive and excellent.\n"
        )
        analyzed_df = process_feedback_dataframe(load_feedback_csv(csv_file))
        self.assertEqual(len(analyzed_df), 2)
        metrics = calculate_metrics(analyzed_df)
        self.assertEqual(metrics["total"], 2)
        self.assertEqual(metrics["positive_count"], 2)

    def test_bulk_metrics_match_analyzed_results(self):
        csv_file = StringIO(
            "feedback\n"
            "The management is supportive and the workplace is excellent.\n"
            "The workload is excessive and employees are unhappy with salary.\n"
            "The office has three meeting rooms and two conference rooms.\n"
            "\"The management is supportive, but the workload is excessive.\""
        )
        analyzed_df = process_feedback_dataframe(load_feedback_csv(csv_file))
        metrics = calculate_metrics(analyzed_df)
        counts = analyzed_df["sentiment"].value_counts().to_dict()
        self.assertEqual(metrics["total"], 4)
        self.assertEqual(metrics["positive_count"], counts.get("Positive", 0))
        self.assertEqual(metrics["negative_count"], counts.get("Negative", 0))
        self.assertEqual(metrics["neutral_count"], counts.get("Neutral", 0))
        self.assertEqual(metrics["mixed_count"], counts.get("Mixed", 0))

    def test_advanced_insights_use_analyzed_feedback(self):
        items = [
            "The management is supportive and the workplace is excellent.",
            "The workload is excessive and employees are unhappy with salary.",
            "The management is supportive, but the workload is excessive.",
        ]
        labels = ["Positive", "Negative", "Mixed"]
        insights = advanced_insights(items, labels)
        self.assertEqual(insights["total"], 3)
        self.assertTrue(insights["top_concerns"])
        self.assertTrue(insights["recommendations"])
        self.assertEqual(len(insights["mixed_observations"]), 1)

    def test_mixed_entry_in_csv(self):
        csv_file = StringIO(
            "feedback\n"
            "\"The management is supportive and excellent. However, the workload is too high.\""
        )
        analyzed_df = process_feedback_dataframe(load_feedback_csv(csv_file))
        self.assertEqual(analyzed_df.iloc[0]["sentiment"], "Mixed")

    def test_missing_feedback_column(self):
        with self.assertRaisesRegex(ValueError, "Missing feedback column"):
            load_feedback_csv(StringIO("comment\nSome feedback\n"))

    def test_empty_csv_file(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            load_feedback_csv(BytesIO(b""))

    def test_invalid_csv_file(self):
        with self.assertRaisesRegex(ValueError, "Invalid CSV"):
            load_feedback_csv(StringIO('feedback\n"unterminated\n'))

    def test_empty_feedback_rows(self):
        with self.assertRaisesRegex(ValueError, "No non-empty feedback"):
            load_feedback_csv(StringIO("feedback\n,\n"))

    def test_csv_report_download_columns(self):
        df = pd.DataFrame(
            {
                "feedback": ["Good team"],
                "sentiment": ["Positive"],
                "positive_observations": ["Supportive team"],
                "main_concerns": [""],
                "analysis_method": ["Fallback (Keyword-based)"],
            }
        )
        report = dataframe_to_csv_bytes(df).decode("utf-8")
        self.assertIn("feedback,sentiment,positive_observations,main_concerns", report)
        self.assertNotIn("analysis_method", report)
    
    def test_advanced_concern_detection_multiple_concerns(self):
        feedback = (
            "The workload is too high and salary is low. "
            "Management communication is unclear and career growth is limited."
        )
        concerns = identify_concerns(feedback)
        self.assertIn("High workload", concerns)
        self.assertIn("Salary dissatisfaction", concerns)
        self.assertIn("Management issues", concerns)
        self.assertIn("Communication problems", concerns)
        self.assertIn("Lack of career growth", concerns)

    def test_required_negative_case_concerns(self):
        concerns = identify_concerns(
            "The workload is excessive and employees are unhappy with salary."
        )
        self.assertIn("High workload", concerns)
        self.assertIn("Salary dissatisfaction", concerns)

    def test_required_mixed_case_concerns(self):
        concerns = identify_concerns(
            "The management is supportive, but the workload is excessive."
        )
        self.assertIn("High workload", concerns)
        self.assertNotIn("Management issues", concerns)

    def test_supportive_management_is_not_management_concern(self):
        concerns = identify_concerns("Management is supportive and communication is clear.")
        self.assertNotIn("Management issues", concerns)

    def test_priority_classification(self):
        rows = prioritize_concerns([
            "The workload is severe and unbearable.",
            "Workload is too high.",
            "Workload is heavy.",
        ])
        workload = next(row for row in rows if row["Concern"] == "High workload")
        self.assertEqual(workload["Priority"], "High")

    def test_fallback_summary_advanced_fields(self):
        summary = _fallback_summary(["The team is excellent."])
        self.assertIn("executive_summary", summary)
        self.assertIn("recommendations", summary)
        self.assertIn("overall_sentiment", summary)

    def test_mocked_openai_client_initialization_and_sentiment(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Mixed"))]
        )
        mock_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: response)
            )
        )
        with patch.object(sentiment_module, "_get_api_key", return_value="test-placeholder"), \
             patch.object(sentiment_module, "OpenAI", return_value=mock_client):
            result = sentiment_module.analyze_sentiment(
                "Management is supportive, but workload is too high."
            )
        self.assertEqual(result["sentiment"], "Mixed")
        self.assertEqual(result["method"], "AI (LLM)")

    def test_mocked_openai_summary(self):
        payload = (
            '{"summary":"Mixed workplace feedback.","concerns":["High workload"],'
            '"positives":["Supportive management"],'
            '"executive_summary":"Support exists alongside workload concerns.",'
            '"recommendations":["Review workload distribution."],'
            '"overall_sentiment":"Mixed"}'
        )
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=payload))]
        )
        mock_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: response)
            )
        )
        with patch.object(summarizer_module, "_get_api_key", return_value="test-placeholder"), \
             patch.object(summarizer_module, "OpenAI", return_value=mock_client):
            result = summarizer_module.summarize_feedback([
                "Management is supportive, but workload is too high."
            ])
        self.assertEqual(result["method"], "AI (LLM)")
        self.assertIn("High workload", result["concerns"])
        self.assertIn("Review workload distribution.", result["recommendations"])

    def test_missing_key_uses_fallback(self):
        with patch.object(sentiment_module, "_get_api_key", return_value=None):
            result = sentiment_module.analyze_sentiment("The team is supportive.")
        self.assertEqual(result["method"], "Fallback (Keyword-based)")
        self.assertIn("not configured", result["warning"])

    def test_mocked_api_error_uses_fallback(self):
        class MockOpenAI:
            def __init__(self, *args, **kwargs):
                raise ImportError("DLL load failed")

        with patch.object(sentiment_module, "_get_api_key", return_value="test-placeholder"), \
             patch.object(sentiment_module, "OpenAI", MockOpenAI):
            result = sentiment_module.analyze_sentiment("The team is supportive.")
        self.assertEqual(result["method"], "Fallback (Keyword-based)")
        self.assertIn("runtime dependency", result["warning"])


if __name__ == "__main__":
    unittest.main()
