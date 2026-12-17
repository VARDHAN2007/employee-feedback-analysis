# Security Assessment Report: Employee Feedback Analysis Agent

**Project Directory:** `D:\task 4\employee_feedback_analysis`  
**Assessment Date:** December 17, 2026  

---

## 1. Project Overview

The **Employee Feedback Analysis Agent** is a Python and Streamlit web application for analyzing employee feedback via sentiment classification (`Positive`, `Negative`, `Neutral`, `Mixed`), feedback summarization, concern prioritization, and CSV batch processing. It uses SQLite with `bcrypt` for local user authentication, `pandas` and `plotly` for data handling and visualization, and the OpenAI API (with a built-in rule-based fallback) for AI analysis.

---

## 2. Assessment Scope

The assessment inspected the application source code, tests, configuration, local SQLite database schema, and installed dependencies:
- Application & UI: `app.py`
- Utilities: `utils/auth.py`, `utils/privacy.py`, `utils/data_processor.py`, `utils/sentiment.py`, `utils/summarizer.py`, `utils/advanced_analysis.py`
- Configuration & Data: `requirements.txt`, `.env` (metadata/exclusion only; contents not exposed), `.env.example`, `.gitignore`, `sample_feedback.csv`, `data/users.db` (schema only), `README.md`
- Tests: `tests/test_feedback_analysis.py`, `tests/test_security_privacy.py`

---

## 3. Authentication Security Findings

- **Registration Validation (`utils/auth.py`)**: Usernames (3–30 chars, strict character pattern), emails (format & length check), and passwords (≥ 8 chars, upper, lower, digit) are validated before storage. Duplicate usernames and emails are rejected case-insensitively.
- **Password Hashing (`utils/auth.py`)**: Uses `bcrypt.gensalt()` and `bcrypt.hashpw()`. Plaintext passwords are never stored or logged.
- **Login & Error Leakage (`utils/auth.py`)**: `authenticate_user` returns a generic `"Invalid username/email or password."` for both unknown users and wrong passwords, preventing account enumeration.
- **SQL Injection (`utils/auth.py`)**: All SQLite queries use `?` parameter bindings.
- **Finding Fixed — Unhandled >72-Byte Password Error (`Low`)**: In `bcrypt 5.0.0`, passwords exceeding 72 UTF-8 bytes raise an unhandled `ValueError`. `validate_password` now rejects passwords > 72 bytes cleanly. *(Severity: Low — causes an unhandled exception / denial of registration rather than unauthorized access.)*

---

## 4. Session Security Findings

- **Route & UI Protection (`app.py`)**: `main()` checks `is_authenticated(st.session_state)` before rendering `Dashboard`, `Feedback Input`, `CSV Upload`, or `Analysis Report`.
- **Logout & Account Switching (`app.py`, `utils/auth.py`)**: `logout_session` resets `authenticated`, `current_user`, `session_owner`, `active_page`, and wipes `feedback_df`, `csv_feedback_df`, `overall_summary`, and `last_single_result`. `main()` also checks `session_owner != current_username` and clears feedback state if they differ.
- **Shared Mutable Globals**: No feedback data is stored in module-level globals; all feedback resides in per-session `st.session_state`.
- **Remaining Limitation — Streamlit In-Memory Session Model (`Medium`)**: Streamlit `st.session_state` relies on the WebSocket session without cryptographic session tokens, idle timeouts, or brute-force login rate limiting. *(Severity: Medium — acceptable for a beginner/local tool, but insufficient for multi-tenant or internet-facing production without an external auth proxy and rate limiting.)*

---

## 5. CSV Upload Security Findings

- **Column Filtering (`utils/data_processor.py`)**: `load_feedback_csv` retains only the `feedback` column and discards personal columns (`name`, `email`, `department`, etc.). No uploaded feedback is written to disk.
- **Finding Fixed — Missing Upload Size, Row Count, and Entry Length Limits (`Medium`)**: `load_feedback_csv` previously allowed unbounded CSV sizes and row counts, risking memory exhaustion or excessive API calls. Added `MAX_CSV_SIZE_BYTES` (5 MB), `MAX_CSV_ROWS` (500 rows), and `MAX_FEEDBACK_LENGTH` (5,000 chars in CSV and `analyze_sentiment`). *(Severity: Medium — local/session resource exhaustion risk.)*
- **Finding Fixed — CSV Formula Injection on Export (`Low`)**: `dataframe_to_csv_bytes` exported raw strings starting with `=`, `+`, `-`, `@`, `\t`, or `\r`, which spreadsheet software can interpret as formulas. Exported cells starting with these prefixes are now prefixed with `'`. *(Severity: Low — affects users opening exported CSVs in Excel/Calc.)*
- **Finding Fixed — Raw Exception Echo in Error Messages (`Low`)**: Generic `except Exception as exc` blocks in `load_feedback_csv` and `app.py` previously interpolated `{exc}` into user-facing errors. Replaced with generic safe error messages. *(Severity: Low — reduces risk of leaking internal paths or unexpected error text.)*

---

## 6. External API Privacy Findings

- **Secret Protection**: `.env` is listed in `.gitignore`; `.env.example` contains only `OPENAI_API_KEY=your_openai_api_key_here`. No API keys are hardcoded or printed in source files.
- **PII Masking (`utils/privacy.py`, `utils/sentiment.py`, `utils/summarizer.py`)**: `mask_sensitive_identifiers` masks emails, phone numbers, SSNs, and numeric employee IDs before sending text to OpenAI.
- **Fallback & Logging**: API errors trigger the local rule-based fallback and log only sanitized reason strings via `log_safe_event` / `redact_secrets` (`sk-...` patterns redacted), never raw feedback or API keys.
- **Remaining Limitation — Regex-Only Masking (`Low`)**: Regex masking does not redact free-form person names or unstructured context; complete anonymization is not guaranteed. *(Severity: Low — mitigated by user-facing privacy notice.)*

---

## 7. Database Security Findings

- **SQLite Isolation & Schema (`data/users.db`)**: Stores only `id`, `username`, `email`, `password_hash`, and `created_at` in `data/users.db`, separate from uploaded feedback.
- **Parameterized Queries & Connection Handling**: All queries use `?` placeholders and `contextlib.closing` ensures connections close promptly after each operation.
- **No Default Admin Credentials**: Zero hardcoded credentials exist in source code.
- **Repository Exclusion**: `data/` and `*.db` are excluded in `.gitignore`.

---

## 8. Dependency Audit Findings

Installed key versions verified in the active Python 3.12.3 environment:
- `streamlit` 1.67.0
- `pandas` 3.1.1
- `plotly` 7.2.0
- `openai` 3.58.0
- `python-dotenv` 1.2.4
- `bcrypt` 5.0.0
- `pytest` 9.2.0

**Audit Status — Incomplete (`Informational`)**: `python -m pip_audit -r requirements.txt` and `python -m pip_audit --local --skip-editable` failed because external vulnerability databases (`pypi.org`) are unreachable in the offline sandboxed environment (`socket.gaierror: [Errno 11001] getaddrinfo failed`). *(Severity: Informational — dependency vulnerability status could not be verified offline; run `pip-audit` in an online environment before deployment.)*

---

## 9. Repository Security Findings

- **Secret Scan**: Automated scan of all project `.py` files found no hardcoded `sk-...` API keys (excluding test fixtures in `tests/test_security_privacy.py`).
- **Files That Must Never Be Uploaded to GitHub**:
  - `.env` (contains `OPENAI_API_KEY` if configured)
  - `data/users.db` and any `*.db` files (contains user accounts and password hashes)
  - Any user-uploaded or exported feedback CSV files (e.g., `analyzed_employee_feedback.csv`)
  - `.venv312/`, `__pycache__/`, `.pytest_cache/`

---

## 10. Vulnerabilities Discovered (Summary)

| ID | Finding | Severity | Reason | Status |
|----|---------|----------|--------|--------|
| V1 | Unbounded CSV upload size, row count, and feedback length | **Medium** | Could exhaust memory or trigger excessive API calls | **Fixed** |
| V2 | Streamlit in-memory session model lacks rate limiting, idle timeout, and cryptographic tokens | **Medium** | Allows unlimited login attempts and relies on WebSocket session state | **Remaining** |
| V3 | Unhandled `ValueError` in `bcrypt` for passwords > 72 bytes | **Low** | Causes unhandled exception during registration | **Fixed** |
| V4 | CSV formula injection (`=`, `+`, `-`, `@`, `\t`, `\r`) on report download | **Low** | Spreadsheet apps may execute formulas when opening exported CSV | **Fixed** |
| V5 | Raw exception details echoed in UI/CSV error messages | **Low** | Could expose internal exception text | **Fixed** |
| V6 | Regex-based PII masking cannot detect unstructured names/details | **Low** | Complete anonymization before external API calls is not guaranteed | **Remaining (Mitigated by notice)** |
| V7 | Offline dependency audit could not query PyPI/OSV | **Informational** | External vulnerability DBs unreachable in offline sandbox | **Incomplete** |

---

## 11. Fixes Implemented

1. **`utils/auth.py`**: Added 72-byte UTF-8 maximum password length validation in `validate_password`.
2. **`utils/data_processor.py`**: Added `MAX_CSV_SIZE_BYTES` (5 MB), `MAX_CSV_ROWS` (500), `MAX_FEEDBACK_LENGTH` (5,000), safe generic CSV read error message, and `_sanitize_csv_cell` formula-injection neutralization in `dataframe_to_csv_bytes`.
3. **`utils/sentiment.py`**: Added 5,000-character maximum length validation in `analyze_sentiment`.
4. **`app.py`**: Replaced raw `{exc}` interpolation in UI error handlers with generic safe messages.

---

## 12. Tests Performed and Actual Results

- **Pytest (`python -m pytest -v`)**: **47 passed, 4 subtests passed** (0 failed) across `tests/test_feedback_analysis.py` and `tests/test_security_privacy.py` (all OpenAI API calls mocked; no live API requests).
- **Compilation (`python -m compileall -q -x .venv312 .`)**: Exited with code `0`.
- **Import Check (`python -c "import app; print('IMPORT_APP_OK')"`)**: Printed `IMPORT_APP_OK`.
- **Streamlit Startup & Health Check**: `streamlit run app.py --server.headless true --server.port 8599 --browser.gatherUsageStats false` started cleanly and `http://localhost:8599/_stcore/health` returned `200 ok`.

---

## 13. Remaining Limitations

- **Live OpenAI API Environment Limitation**: Live OpenAI API access has an environment-specific DLL / Application Control limitation in this local environment and was not tested against the live endpoint; the rule-based fallback remains operational.
- No login rate limiting / brute-force lockout.
- No session idle timeout or persistent cryptographic auth tokens.
- Regex-only PII masking does not guarantee full anonymization of free-form text.
- Local HTTP only unless deployed behind HTTPS/TLS.
- Dependency vulnerability audit (`pip-audit`) requires online access to complete.

---

## 14. Overall Security Assessment

For a **local, beginner-friendly HR feedback analysis tool**, the core security controls—parameterized SQLite queries, `bcrypt` password hashing, authentication gating, session isolation, CSV size/row/formula safeguards, `.env` exclusion, and PII masking with safe fallback logging—are cleanly implemented and verified by 47 automated tests. However, because of the remaining limitations (no brute-force throttling, Streamlit's in-memory session model, and incomplete offline dependency audit), this application is **not** ready for unhardened public or multi-tenant production deployment without an external TLS reverse proxy, rate limiting, and an online dependency audit.
