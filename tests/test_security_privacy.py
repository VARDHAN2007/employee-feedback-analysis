"""Automated security, authentication, and privacy tests."""

import logging
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import utils.sentiment as sentiment_module
import utils.summarizer as summarizer_module
from utils.auth import (
    authenticate_user,
    clear_feedback_session_data,
    hash_password,
    init_auth_db,
    is_authenticated,
    logout_session,
    register_user,
    verify_password,
)
from utils.data_processor import (
    MAX_CSV_ROWS,
    MAX_FEEDBACK_LENGTH,
    dataframe_to_csv_bytes,
    load_feedback_csv,
)
from utils.privacy import log_safe_event, mask_sensitive_identifiers, redact_secrets


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_users.db"
        init_auth_db(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_registration_validation_rules(self):
        bad_user = register_user("ab", "user@example.com", "StrongPass1", self.db_path)
        self.assertFalse(bad_user["success"])
        self.assertIn("3 and 30", bad_user["error"])

        bad_email = register_user("validuser", "not-an-email", "StrongPass1", self.db_path)
        self.assertFalse(bad_email["success"])
        self.assertIn("valid email", bad_email["error"].lower())

        weak_len = register_user("validuser", "user@example.com", "Ab1", self.db_path)
        self.assertFalse(weak_len["success"])
        self.assertIn("8 characters", weak_len["error"])

        no_digit = register_user("validuser", "user@example.com", "NoDigitsHere", self.db_path)
        self.assertFalse(no_digit["success"])
        self.assertIn("number", no_digit["error"].lower())

        too_long = register_user("validuser", "user@example.com", "Aa1" + "x" * 75, self.db_path)
        self.assertFalse(too_long["success"])
        self.assertIn("72 bytes", too_long["error"])

    def test_sql_injection_attempts_fail_safely(self):
        register_user("legit_user", "legit@example.com", "StrongPass1", self.db_path)

        sqli_payloads = [
            "' OR '1'='1",
            "legit_user' --",
            "'; DROP TABLE users; --",
        ]
        for payload in sqli_payloads:
            res = authenticate_user(payload, "WrongPass1", self.db_path)
            self.assertFalse(res["success"])

            reg_res = register_user(payload, "sqli@example.com", "StrongPass1", self.db_path)
            self.assertFalse(reg_res["success"])

        # Verify users table is intact and legit user can still log in
        ok = authenticate_user("legit_user", "StrongPass1", self.db_path)
        self.assertTrue(ok["success"])

    def test_auth_bypass_requires_both_flag_and_user(self):
        self.assertFalse(is_authenticated({}))
        self.assertFalse(is_authenticated({"authenticated": True, "current_user": None}))
        self.assertFalse(is_authenticated({"authenticated": False, "current_user": {"username": "x"}}))

    def test_password_hashing_never_stores_plaintext(self):
        raw_pw = "SecurePass123"
        hashed = hash_password(raw_pw)
        self.assertNotEqual(hashed, raw_pw)
        self.assertTrue(hashed.startswith("$2"))
        self.assertTrue(verify_password(raw_pw, hashed))
        self.assertFalse(verify_password("WrongPass123", hashed))

        res = register_user("alice_hr", "Alice@Example.com", raw_pw, self.db_path)
        self.assertTrue(res["success"])

        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT username, email, password_hash FROM users WHERE username = ?",
                ("alice_hr",),
            ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row[1], "alice@example.com")
        self.assertNotEqual(row[2], raw_pw)
        self.assertTrue(verify_password(raw_pw, row[2]))

    def test_duplicate_registration_rejected(self):
        first = register_user("bob_hr", "bob@example.com", "StrongPass1", self.db_path)
        self.assertTrue(first["success"])

        dup_user = register_user("BOB_HR", "other@example.com", "StrongPass1", self.db_path)
        self.assertFalse(dup_user["success"])
        self.assertIn("already exists", dup_user["error"])

        dup_email = register_user("bob_two", "BOB@example.com", "StrongPass1", self.db_path)
        self.assertFalse(dup_email["success"])
        self.assertIn("already exists", dup_email["error"])

    def test_valid_and_invalid_login(self):
        register_user("carol_hr", "carol@example.com", "StrongPass1", self.db_path)

        ok_username = authenticate_user("carol_hr", "StrongPass1", self.db_path)
        self.assertTrue(ok_username["success"])
        self.assertEqual(ok_username["user"]["username"], "carol_hr")

        ok_email = authenticate_user("CAROL@example.com", "StrongPass1", self.db_path)
        self.assertTrue(ok_email["success"])

        bad_pw = authenticate_user("carol_hr", "WrongPass1", self.db_path)
        self.assertFalse(bad_pw["success"])
        self.assertIn("Invalid", bad_pw["error"])

        missing_user = authenticate_user("nobody", "StrongPass1", self.db_path)
        self.assertFalse(missing_user["success"])

        empty_inputs = authenticate_user("", "", self.db_path)
        self.assertFalse(empty_inputs["success"])

    def test_logout_and_session_isolation(self):
        session = {
            "authenticated": True,
            "current_user": {"username": "alice_hr", "email": "alice@example.com"},
            "session_owner": "alice_hr",
            "active_page": "Analysis Report",
            "feedback_df": pd.DataFrame([{"feedback": "Secret feedback", "sentiment": "Positive"}]),
            "csv_feedback_df": pd.DataFrame([{"feedback": "Secret csv", "sentiment": "Neutral"}]),
            "overall_summary": {"summary": "Secret summary"},
            "last_single_result": {"feedback": "Secret single"},
        }
        self.assertTrue(is_authenticated(session))

        logout_session(session)

        self.assertFalse(is_authenticated(session))
        self.assertFalse(session["authenticated"])
        self.assertIsNone(session["current_user"])
        self.assertIsNone(session["session_owner"])
        self.assertEqual(session["active_page"], "Dashboard")
        self.assertTrue(session["feedback_df"].empty)
        self.assertTrue(session["csv_feedback_df"].empty)
        self.assertIsNone(session["overall_summary"])
        self.assertIsNone(session["last_single_result"])

    def test_clear_feedback_session_data_isolates_users(self):
        session = {
            "feedback_df": pd.DataFrame([{"feedback": "User A data", "sentiment": "Positive"}]),
            "csv_feedback_df": pd.DataFrame([{"feedback": "User A csv"}]),
            "overall_summary": {"summary": "User A summary"},
            "last_single_result": {"feedback": "User A single"},
        }
        clear_feedback_session_data(session)
        self.assertTrue(session["feedback_df"].empty)
        self.assertTrue(session["csv_feedback_df"].empty)
        self.assertIsNone(session["overall_summary"])
        self.assertIsNone(session["last_single_result"])

    def test_unauthorized_dashboard_access_blocked_in_ui(self):
        at = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=15)
        at.run()
        self.assertFalse(at.exception)

        button_labels = [btn.label for btn in at.button]
        self.assertIn("Login", button_labels)
        self.assertIn("Create Account", button_labels)
        self.assertNotIn("Logout", button_labels)
        self.assertNotIn("CSV Upload", button_labels)
        self.assertNotIn("Analysis Report", button_labels)

    def test_authenticated_ui_login_dashboard_and_logout(self):
        register_user("ui_tester", "ui@example.com", "StrongPass1", self.db_path)

        with patch("utils.auth.DEFAULT_DB_PATH", self.db_path):
            at = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=15)
            at.run()
            self.assertFalse(at.exception)

            at.text_input[0].set_value("ui_tester")
            at.text_input[1].set_value("StrongPass1")
            at.button[2].click().run()  # Sign In form submit button
            self.assertFalse(at.exception)

            labels_logged_in = [btn.label for btn in at.button]
            self.assertIn("Logout", labels_logged_in)
            self.assertIn("Dashboard", labels_logged_in)
            self.assertIn("Feedback Input", labels_logged_in)
            self.assertIn("CSV Upload", labels_logged_in)
            self.assertIn("Analysis Report", labels_logged_in)

            # Logout and verify protected navigation is gone
            at.button(key="logout_button").click().run()
            self.assertFalse(at.exception)
            labels_logged_out = [btn.label for btn in at.button]
            self.assertNotIn("Logout", labels_logged_out)
            self.assertNotIn("CSV Upload", labels_logged_out)
            self.assertIn("Login", labels_logged_out)


class PrivacyAndAPIProtectionTests(unittest.TestCase):
    def test_env_protection_and_safe_example(self):
        gitignore_text = (PROJECT_DIR / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".env", gitignore_text)
        self.assertIn("data/", gitignore_text)

        env_example = (PROJECT_DIR / ".env.example").read_text(encoding="utf-8")
        self.assertIn("OPENAI_API_KEY=your_openai_api_key_here", env_example)
        self.assertNotRegex(env_example, r"sk-[A-Za-z0-9_-]{12,}")

    def test_mask_sensitive_identifiers(self):
        raw = (
            "Contact jane.doe@company.com or 555-123-4567; "
            "EMP-12345 reported SSN 123-45-6789 issue."
        )
        masked = mask_sensitive_identifiers(raw)
        self.assertNotIn("jane.doe@company.com", masked)
        self.assertNotIn("555-123-4567", masked)
        self.assertNotIn("EMP-12345", masked)
        self.assertNotIn("123-45-6789", masked)
        self.assertIn("[EMAIL]", masked)
        self.assertIn("[PHONE]", masked)
        self.assertIn("[EMPLOYEE_ID]", masked)
        self.assertIn("[ID]", masked)

    def test_csv_loader_drops_personal_columns(self):
        csv_data = StringIO(
            "employee_name,email,department,feedback\n"
            "Jane Doe,jane@example.com,Engineering,Great collaboration.\n"
        )
        df = load_feedback_csv(csv_data)
        self.assertEqual(list(df.columns), ["feedback"])
        self.assertEqual(len(df), 1)

    def test_mocked_api_receives_masked_feedback_only(self):
        captured_prompts = []

        def fake_create(**kwargs):
            captured_prompts.append(kwargs["messages"][1]["content"])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Positive"))]
            )

        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
        )

        with patch.object(sentiment_module, "_get_api_key", return_value="sk-testsecret123456"), \
             patch.object(sentiment_module, "OpenAI", return_value=mock_client):
            result = sentiment_module.analyze_sentiment(
                "Great team! Reach me at alice@corp.com or 555-987-6543, EMP-9001."
            )

        self.assertEqual(result["sentiment"], "Positive")
        self.assertEqual(len(captured_prompts), 1)
        self.assertNotIn("alice@corp.com", captured_prompts[0])
        self.assertNotIn("555-987-6543", captured_prompts[0])
        self.assertNotIn("EMP-9001", captured_prompts[0])
        self.assertIn("[EMAIL]", captured_prompts[0])

    def test_api_error_does_not_expose_key_or_feedback_and_uses_fallback(self):
        secret_key = "sk-secretkeyvalue9999"
        feedback_text = "Workload is awful and management is poor. Contact bob@corp.com."

        class FailingOpenAI:
            def __init__(self, *args, **kwargs):
                raise RuntimeError(f"Connection failed using {secret_key}")

        with self.assertLogs("employee_feedback_analysis", level=logging.INFO) as log_ctx:
            with patch.object(sentiment_module, "_get_api_key", return_value=secret_key), \
                 patch.object(sentiment_module, "OpenAI", FailingOpenAI):
                res = sentiment_module.analyze_sentiment(feedback_text)

            with patch.object(summarizer_module, "_get_api_key", return_value=secret_key), \
                 patch.object(summarizer_module, "OpenAI", FailingOpenAI):
                sum_res = summarizer_module.summarize_feedback([feedback_text])

        self.assertEqual(res["sentiment"], "Negative")
        self.assertIn("Fallback", res["method"])
        self.assertNotIn(secret_key, res["warning"])
        self.assertNotIn("bob@corp.com", res["warning"])

        self.assertIn("Fallback", sum_res["method"])
        self.assertNotIn(secret_key, sum_res["warning"])

        joined_logs = "\n".join(log_ctx.output)
        self.assertNotIn(secret_key, joined_logs)
        self.assertNotIn("bob@corp.com", joined_logs)
        self.assertNotIn("Workload is awful", joined_logs)

    def test_redact_secrets_and_safe_logging(self):
        msg = "Error with key sk-abc1234567890xyz"
        self.assertEqual(redact_secrets(msg), "Error with key [REDACTED_KEY]")

        with self.assertLogs("employee_feedback_analysis", level=logging.INFO) as log_ctx:
            log_safe_event(msg)
        self.assertNotIn("sk-abc1234567890xyz", "\n".join(log_ctx.output))
        self.assertIn("[REDACTED_KEY]", "\n".join(log_ctx.output))

    def test_csv_oversized_file_rejected(self):
        from io import BytesIO

        oversized = BytesIO(b"feedback\n" + b"a" * (5 * 1024 * 1024 + 100))
        with self.assertRaisesRegex(ValueError, "5 MB"):
            load_feedback_csv(oversized)

    def test_csv_row_limit_rejected(self):
        rows = "\n".join(["Good team."] * (MAX_CSV_ROWS + 1))
        csv_data = StringIO(f"feedback\n{rows}\n")
        with self.assertRaisesRegex(ValueError, str(MAX_CSV_ROWS)):
            load_feedback_csv(csv_data)

    def test_csv_long_feedback_entry_rejected(self):
        long_text = "a" * (MAX_FEEDBACK_LENGTH + 1)
        with self.assertRaisesRegex(ValueError, str(MAX_FEEDBACK_LENGTH)):
            load_feedback_csv(StringIO(f"feedback\n{long_text}\n"))

    def test_csv_malformed_encoding_rejected(self):
        from io import BytesIO

        bad_bytes = BytesIO(b"feedback\n\xff\xfe\xfd\n")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            load_feedback_csv(bad_bytes)

    def test_csv_export_neutralizes_formula_injection(self):
        df = pd.DataFrame(
            {
                "feedback": ["=CMD|'/C calc'!A0", "+1+1", "@SUM(1,2)", "-2+3", "Normal feedback"],
                "sentiment": ["Neutral"] * 5,
                "positive_observations": [""] * 5,
                "main_concerns": [""] * 5,
            }
        )
        exported = dataframe_to_csv_bytes(df).decode("utf-8")
        self.assertIn("'=CMD|'/C calc'!A0", exported)
        self.assertIn("'+1+1", exported)
        self.assertIn("'@SUM(1,2)", exported)
        self.assertIn("'-2+3", exported)
        self.assertIn("Normal feedback", exported)


if __name__ == "__main__":
    unittest.main()
