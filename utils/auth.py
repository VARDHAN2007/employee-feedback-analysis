"""Authentication and account storage utilities using bcrypt and SQLite."""

import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional

import bcrypt
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_DIR / "data" / "users.db"

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{1,28}[A-Za-z0-9])$")
EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def _resolve_db_path(db_path: Optional[Path]) -> Path:
    """Resolve the SQLite database path dynamically."""
    return Path(db_path) if db_path is not None else DEFAULT_DB_PATH


def init_auth_db(db_path: Optional[Path] = None) -> None:
    """Create the SQLite users table if it does not already exist."""
    db_file = _resolve_db_path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_file)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )


def validate_username(username: str) -> Optional[str]:
    """Validate username format and length."""
    if not isinstance(username, str) or not username.strip():
        return "Username is required."
    cleaned = username.strip()
    if len(cleaned) < 3 or len(cleaned) > 30:
        return "Username must be between 3 and 30 characters."
    if not USERNAME_PATTERN.match(cleaned):
        return (
            "Username may only contain letters, numbers, '.', '_', or '-', "
            "and must start and end with a letter or number."
        )
    return None


def validate_email(email: str) -> Optional[str]:
    """Validate email format."""
    if not isinstance(email, str) or not email.strip():
        return "Email address is required."
    cleaned = email.strip()
    if len(cleaned) > 254 or not EMAIL_PATTERN.match(cleaned):
        return "Please enter a valid email address."
    return None


def validate_password(password: str) -> Optional[str]:
    """Enforce reasonable password strength requirements."""
    if not isinstance(password, str) or not password:
        return "Password is required."
    if len(password) < 8:
        return "Password must be at least 8 characters long."
    if len(password.encode("utf-8")) > 72:
        return "Password must not exceed 72 bytes."
    if not any(ch.isupper() for ch in password):
        return "Password must include at least one uppercase letter."
    if not any(ch.islower() for ch in password):
        return "Password must include at least one lowercase letter."
    if not any(ch.isdigit() for ch in password):
        return "Password must include at least one number."
    return None


def hash_password(password: str) -> str:
    """Hash a plaintext password with bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def register_user(
    username: str,
    email: str,
    password: str,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Register a new user account with validated inputs and hashed password."""
    username_err = validate_username(username)
    if username_err:
        return {"success": False, "error": username_err}

    email_err = validate_email(email)
    if email_err:
        return {"success": False, "error": email_err}

    password_err = validate_password(password)
    if password_err:
        return {"success": False, "error": password_err}

    clean_username = username.strip()
    clean_email = email.strip().lower()
    password_hash = hash_password(password)
    created_at = datetime.now(timezone.utc).isoformat()

    resolved_db = _resolve_db_path(db_path)
    init_auth_db(resolved_db)

    with closing(sqlite3.connect(resolved_db)) as conn:
        with conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)",
                (clean_username, clean_email),
            ).fetchone()
            if existing is not None:
                return {
                    "success": False,
                    "error": "An account with that username or email already exists.",
                }

            conn.execute(
                """
                INSERT INTO users (username, email, password_hash, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (clean_username, clean_email, password_hash, created_at),
            )

    return {
        "success": True,
        "user": {"username": clean_username, "email": clean_email},
    }


def authenticate_user(
    username_or_email: str,
    password: str,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Authenticate a user by username or email and password."""
    if not isinstance(username_or_email, str) or not username_or_email.strip():
        return {"success": False, "error": "Please enter your username or email."}
    if not isinstance(password, str) or not password:
        return {"success": False, "error": "Please enter your password."}

    identifier = username_or_email.strip()
    resolved_db = _resolve_db_path(db_path)
    init_auth_db(resolved_db)

    with closing(sqlite3.connect(resolved_db)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT id, username, email, password_hash
            FROM users
            WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)
            """,
            (identifier, identifier),
        ).fetchone()

    if row is None or not verify_password(password, row["password_hash"]):
        return {"success": False, "error": "Invalid username/email or password."}

    return {
        "success": True,
        "user": {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"],
        },
    }


def is_authenticated(session_state: Mapping[str, Any]) -> bool:
    """Return True only when the session holds a valid authenticated user."""
    return bool(session_state.get("authenticated")) and bool(
        session_state.get("current_user")
    )


def clear_feedback_session_data(session_state: MutableMapping[str, Any]) -> None:
    """Clear all in-memory feedback and analysis state for session isolation."""
    session_state["feedback_df"] = pd.DataFrame(
        columns=["feedback", "sentiment", "analysis_method"]
    )
    session_state["csv_feedback_df"] = pd.DataFrame()
    session_state["overall_summary"] = None
    session_state["last_single_result"] = None


def logout_session(session_state: MutableMapping[str, Any]) -> None:
    """Log out the current user and wipe all session feedback data."""
    session_state["authenticated"] = False
    session_state["current_user"] = None
    session_state["session_owner"] = None
    session_state["active_page"] = "Dashboard"
    clear_feedback_session_data(session_state)
