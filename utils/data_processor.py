"""CSV loading, processing, metrics calculation, and export helpers."""

from typing import Any, Dict

import pandas as pd

from utils.sentiment import analyze_sentiment
from utils.summarizer import summarize_feedback
from utils.advanced_analysis import identify_concerns

MAX_CSV_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_CSV_ROWS = 500
MAX_FEEDBACK_LENGTH = 5000
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _get_stream_size(uploaded_file: Any) -> int | None:
    """Return uploaded file size in bytes when available without altering stream position."""
    size = getattr(uploaded_file, "size", None)
    if isinstance(size, int):
        return size
    if hasattr(uploaded_file, "seek") and hasattr(uploaded_file, "tell"):
        try:
            pos = uploaded_file.tell()
            uploaded_file.seek(0, 2)
            end_pos = uploaded_file.tell()
            uploaded_file.seek(pos)
            return int(end_pos)
        except Exception:
            return None
    return None


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection characters on CSV export."""
    if isinstance(value, str) and value.startswith(FORMULA_PREFIXES):
        return "'" + value
    return value

def load_feedback_csv(uploaded_file: Any) -> pd.DataFrame:
    """
    Load and validate an uploaded CSV file containing employee feedback.

    Only retains the feedback column so personal employee information is not
    displayed or stored unnecessarily.
    """
    if uploaded_file is None:
        raise ValueError("Please upload a CSV file.")

    file_size = _get_stream_size(uploaded_file)
    if file_size is not None and file_size > MAX_CSV_SIZE_BYTES:
        raise ValueError("CSV file exceeds the 5 MB upload limit.")

    try:
        df = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError("Invalid CSV format. Please check the file structure.") from exc
    except UnicodeDecodeError as exc:
        raise ValueError("Could not decode the CSV file. Please save it as UTF-8.") from exc
    except Exception as exc:
        raise ValueError("Failed to read CSV file. Please ensure it is a valid UTF-8 CSV.") from exc

    if df.empty:
        raise ValueError("The uploaded CSV file contains no rows.")

    # Match feedback column case-insensitively.
    column_map = {str(col).strip().lower(): col for col in df.columns}
    matched_col = column_map.get("feedback")
    if matched_col is None:
        raise ValueError(
            "Missing feedback column. Please include a 'feedback' column in your CSV file."
        )

    cleaned_series = df[matched_col].dropna().astype(str).str.strip()
    cleaned_series = cleaned_series[cleaned_series != ""]

    if cleaned_series.empty:
        raise ValueError("No non-empty feedback entries found in the 'feedback' column.")

    if len(cleaned_series) > MAX_CSV_ROWS:
        raise ValueError(f"CSV file exceeds the maximum limit of {MAX_CSV_ROWS} feedback rows.")

    if (cleaned_series.str.len() > MAX_FEEDBACK_LENGTH).any():
        raise ValueError(
            f"One or more feedback entries exceed the {MAX_FEEDBACK_LENGTH}-character limit."
        )

    return pd.DataFrame({"feedback": cleaned_series.reset_index(drop=True)})


def process_feedback_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze each feedback row in the DataFrame and return results."""
    if df is None or df.empty or "feedback" not in df.columns:
        raise ValueError("DataFrame must contain a non-empty 'feedback' column.")

    results = []
    for text in df["feedback"].tolist():
        analysis = analyze_sentiment(text)
        summary = summarize_feedback([text])
        results.append(
            {
                "feedback": text,
                "sentiment": analysis["sentiment"],
                "analysis_method": analysis["method"],
                "positive_observations": "; ".join(summary.get("positives", [])),
                "main_concerns": "; ".join(identify_concerns(text) or summary.get("concerns", [])),
            }
        )

    return pd.DataFrame(results)


def calculate_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute counts and percentages for analyzed feedback."""
    if df is None or df.empty or "sentiment" not in df.columns:
        return {
            "total": 0,
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": 0,
            "mixed_count": 0,
            "positive_pct": 0.0,
            "negative_pct": 0.0,
            "neutral_pct": 0.0,
            "mixed_pct": 0.0,
        }

    total = len(df)
    counts = df["sentiment"].value_counts()
    positive_count = int(counts.get("Positive", 0))
    negative_count = int(counts.get("Negative", 0))
    neutral_count = int(counts.get("Neutral", 0))
    mixed_count = int(counts.get("Mixed", 0))

    return {
        "total": total,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "neutral_count": neutral_count,
        "mixed_count": mixed_count,
        "positive_pct": round((positive_count / total) * 100, 1),
        "negative_pct": round((negative_count / total) * 100, 1),
        "neutral_pct": round((neutral_count / total) * 100, 1),
        "mixed_pct": round((mixed_count / total) * 100, 1),
    }


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert an analyzed DataFrame to UTF-8 CSV bytes for download."""
    report_columns = [
        "feedback",
        "sentiment",
        "positive_observations",
        "main_concerns",
    ]
    available_columns = [column for column in report_columns if column in df.columns]
    export_df = df[available_columns].copy()
    for column in available_columns:
        export_df[column] = export_df[column].map(_sanitize_csv_cell)
    return export_df.to_csv(index=False).encode("utf-8")
