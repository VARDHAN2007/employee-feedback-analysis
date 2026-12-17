# Employee Feedback Analysis Agent

A beginner-friendly GenAI and HR analytics web application built with Python and Streamlit that analyzes employee feedback using sentiment classification, summarization, concern prioritization, and interactive visualizations.

---

## 1. Project Overview

The **Employee Feedback Analysis Agent** helps HR teams and managers turn raw employee comments into structured, actionable insights. Users can create an account, sign in securely, analyze individual feedback entries or upload CSV survey files, and export sanitized summary reports—with an automatic local rule-based fallback when an external LLM API is unavailable.

---

## 2. Problem Statement

Organizations regularly collect employee feedback through surveys and open-ended forms, but manually reading, categorizing, and summarizing hundreds of comments is time-consuming and inconsistent. At the same time, employee feedback tools must handle sensitive text responsibly—avoiding permanent storage of raw feedback, protecting user access with authentication, and keeping API credentials out of source control.

---

## 3. Key Features

- **User Authentication**: Account registration and sign-in protected by `bcrypt` password hashing and parameterized SQLite queries (`data/users.db`).
- **Session Isolation**: Feedback data is stored strictly in per-session memory (`st.session_state`), cleared on logout or account switch, and never shared across users.
- **Dashboard & Visualizations**: Displays total submissions, sentiment counts (`Positive`, `Negative`, `Neutral`, `Mixed`), Plotly charts, concern frequency bars, priority-wise concern analysis, and management recommendations.
- **Single Feedback Input**: Real-time sentiment classification, plain-English summary, main concerns, and positive observations.
- **Batch CSV Upload**: Reads `.csv` files with `pandas`, strips non-feedback columns (such as names, emails, or departments), enforces size/row/length limits, and generates batch tables and summaries.
- **Downloadable Analysis Reports**: Exports analyzed results as a CSV file with spreadsheet formula-injection neutralization.
- **AI + Rule-Based Fallback**: Integrates with the OpenAI API when configured and falls back seamlessly to a built-in keyword and rule-based engine when offline or when API calls fail.

---

## 4. Technologies Used

- **Python 3.12+** — Core programming language
- **Streamlit** — Interactive dark-themed web UI
- **pandas** — CSV parsing, validation, and tabular processing
- **Plotly** — Sentiment distribution and concern priority charts
- **OpenAI API** — Optional LLM-powered sentiment analysis and summarization
- **SQLite** — Local user account storage (`data/users.db`)
- **bcrypt** — Salted password hashing
- **python-dotenv** — Environment variable loading from `.env`
- **pytest** — Automated unit, UI, and security testing

---

## 5. Project Architecture

```text
User Browser (Streamlit UI: app.py)
   │
   ├── Auth Gate & Session Isolation (utils/auth.py  ──► data/users.db via SQLite + bcrypt)
   │
   ├── CSV & Report Processor (utils/data_processor.py)
   │      ├── Drops non-feedback columns & enforces 5 MB / 500-row limits
   │      └── Neutralizes formula injection on CSV download
   │
   ├── Privacy Safeguards (utils/privacy.py)
   │      ├── Best-effort regex masking (emails, phones, SSNs, employee IDs)
   │      └── Secret redaction & privacy-safe logging
   │
   └── Analysis Engine
          ├── utils/sentiment.py  ──► OpenAI API (optional) OR Keyword Fallback
          ├── utils/summarizer.py ──► OpenAI API (optional) OR Rule-Based Fallback
          └── utils/advanced_analysis.py ──► Concern frequency & priority insights
```

---

## 6. Folder Structure

```text
employee_feedback_analysis/
│
├── app.py                        # Main Streamlit application and UI
├── requirements.txt              # Project dependencies
├── .env.example                  # Safe environment variable template
├── .gitignore                    # Excludes .env, *.db, caches, and venvs
├── sample_feedback.csv           # Synthetic sample CSV for testing
├── README.md                     # Project documentation
├── SECURITY_ASSESSMENT.md        # Formal security assessment report
│
├── utils/
│   ├── auth.py                   # Registration, login, bcrypt, SQLite, logout
│   ├── privacy.py                # Identifier masking, secret redaction, safe logging
│   ├── data_processor.py         # CSV validation, limits, metrics, safe export
│   ├── sentiment.py              # Sentiment analysis (OpenAI + fallback)
│   ├── summarizer.py             # Feedback summarization (OpenAI + fallback)
│   └── advanced_analysis.py      # Concern detection, frequencies, priorities
│
└── tests/
    ├── test_feedback_analysis.py # Functional, CSV, and fallback tests
    └── test_security_privacy.py  # Auth, session, PII, and CSV security tests
```

---

## 7. Installation Instructions

### Prerequisites
- Python 3.10 or higher
- `pip` (Python package manager)

### Virtual Environment Setup

```bash
cd employee_feedback_analysis

# Create a virtual environment
python -m venv .venv

# Activate on Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Activate on macOS / Linux
source .venv/bin/activate
```

### Dependency Installation

```bash
pip install -r requirements.txt
```

---

## 8. `.env` Configuration

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and set your configuration (never commit `.env` to Git):
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   OPENAI_MODEL=gpt-4o-mini
   ```

> **Note:** If `OPENAI_API_KEY` is left empty or set to the placeholder, the application automatically runs in local rule-based fallback mode without making external API requests.

---

## 9. How to Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal (usually `http://localhost:8501`).

### Example CSV Format

The included `sample_feedback.csv` contains synthetic demonstration rows with a `feedback` column:

```csv
feedback
The management is supportive and the workplace is excellent.
The workload is too high and employees need more holidays.
```

---

## 10. Authentication Information

- On first launch, use the **Create Account** tab to register a username (3–30 chars), email address, and password (at least 8 characters, maximum 72 bytes, with uppercase, lowercase, and a number).
- Accounts are stored locally in `data/users.db` using `bcrypt` password hashes—no default administrator credentials exist in source code.
- Use **Logout** in the top bar to end your session and wipe all in-memory feedback and summary data.

---

## 11. Privacy and Security Safeguards

- **No Permanent Feedback Storage**: Submitted and uploaded feedback is processed in memory only and cleared on logout.
- **Personal Column Stripping**: CSV uploads retain only the `feedback` column and discard columns like names, emails, or departments.
- **Best-Effort PII Masking**: Before sending text to the OpenAI API, `utils/privacy.py` masks common patterns (emails, phone numbers, SSNs, numeric employee IDs). Complete anonymization is not guaranteed; avoid uploading sensitive personal data.
- **Upload & Export Protections**: Enforces a 5 MB file limit, 500-row limit, 5,000-character entry limit, and neutralizes CSV formula injection (`=`, `+`, `-`, `@`, `\t`, `\r`) on report download.
- **Safe Logging**: API keys (`sk-...`) and raw feedback are never logged or echoed in error messages.

---

## 12. Testing Instructions

Run the full automated test suite (47 tests + 4 subtests, using mocked OpenAI API calls):

```bash
python -m pytest -v
```

Verify bytecode compilation:

```bash
python -m compileall -q -x .venv312 .
```

---

## 13. Known Limitations

- **Live OpenAI API Environment Limitation**: Live OpenAI API access cannot be relied upon in all local Windows environments due to an environment-specific DLL / Application Control restriction affecting runtime dependencies, and live API calls were not tested in this environment. The built-in keyword and rule-based fallback remains fully operational.
- **Dependency Audit**: `pip-audit` requires online access to PyPI/OSV vulnerability databases; offline environments cannot verify package CVEs.
- **In-Memory Session Model**: Streamlit `st.session_state` does not provide brute-force login rate limiting, idle session timeouts, or persistent cryptographic tokens across browser refreshes.
- **Regex-Only PII Masking**: Pattern-based masking does not redact free-form person names or unstructured context.

---

## 14. Future Improvements

- Add login rate limiting and temporary account lockout after repeated failed attempts.
- Add HTTPS reverse-proxy deployment configuration and external identity provider (OAuth2 / OIDC) support for production use.
- Integrate NLP/NER-based PII redaction for stronger anonymization prior to external LLM calls.
- Run `pip-audit` in CI/CD (e.g., GitHub Actions) on every pull request.
