"""Feedback summarization utility with LLM API integration and rule-based fallback."""

import json
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

from utils.privacy import log_safe_event, mask_sensitive_identifiers

from utils.sentiment import (
    NEGATIVE_WORDS,
    NEGATION_WORDS,
    POSITIVE_WORDS,
    _fallback_sentiment,
    _get_api_key,
)
from utils.advanced_analysis import management_recommendations

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(PROJECT_DIR, ".env"))


def _shorten_text(text: str, max_len: int = 120) -> str:
    """Shorten a feedback snippet cleanly for summary bullet points."""
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _split_observation_clauses(text: str) -> List[str]:
    """Split feedback into sentences and clauses for observation extraction."""
    parts = re.split(r"(?<=[.!?])\s+|(?:\bhowever\b|[;,])", text, flags=re.I)
    return [
        re.sub(r"^\s*(and|but|though|however)\b[\s,:]*", "", part, flags=re.I).strip()
        for part in parts
        if part.strip()
    ]


def _keyword_polarity(text: str) -> tuple[int, int]:
    tokens = re.findall(r"\b[a-z']+\b", text.lower())
    positive = negative = 0
    for idx, token in enumerate(tokens):
        clean = token.replace("'", "")
        preceding = [value.replace("'", "") for value in tokens[max(0, idx - 3):idx]]
        negated = any(word in NEGATION_WORDS for word in preceding)
        if clean in POSITIVE_WORDS:
            if negated:
                negative += 1
            else:
                positive += 1
        elif clean in NEGATIVE_WORDS:
            if negated:
                positive += 1
            else:
                negative += 1
    lowered = text.lower()
    if re.search(r"workload.{0,25}\b(too\s+)?high\b", lowered):
        negative += 1
    if re.search(r"\bsalary\b.{0,35}\b(improvement(s)?|increase(s)?|raise(s)?|need(ed)? better)\b", lowered):
        negative += 1
    if re.search(r"(better|poor|lack of|no)\s+(?:work[- ]life\s+balance|balance)", lowered):
        negative += 1
    return positive, negative


def _positive_observations(feedback_items: List[str]) -> List[str]:
    observations = []
    seen = set()
    for item in feedback_items:
        for clause in _split_observation_clauses(item):
            positive, negative = _keyword_polarity(clause)
            if positive > 0 and negative == 0:
                lowered_clause = clause.lower()
                if "management" in lowered_clause and "supportive" in lowered_clause:
                    cleaned = "Supportive management"
                    if "working environment" in lowered_clause and "excellent" in lowered_clause:
                        cleaned += " and excellent working environment"
                else:
                    cleaned = re.sub(r"^the\s+", "", clause.strip(), flags=re.I)
                    cleaned = re.sub(r"\b(is|are)\s+", "", cleaned, flags=re.I)
                    cleaned = re.sub(r"\b(and)\s+the\s+", " and ", cleaned, flags=re.I)
                    cleaned = re.sub(r"\s+", " ", cleaned).strip()
                    cleaned = cleaned[0].upper() + cleaned[1:].rstrip(".")
                if cleaned not in seen:
                    seen.add(cleaned)
                    observations.append(cleaned + ".")
    return observations[:8]


def _concerns(feedback_items: List[str]) -> List[str]:
    concerns = []

    def add(item: str) -> None:
        if item not in concerns:
            concerns.append(item)

    for item in feedback_items:
        lowered = item.lower()
        if re.search(r"\bworkload\b", lowered) and re.search(r"\b(too\s+high|high|heavy|excessive|overwhelming)\b", lowered):
            add("High workload")
        if "work-life balance" in lowered or "work life balance" in lowered:
            if re.search(r"\b(better|poor|bad|lack|difficult|need|need(ed)?s?)\b", lowered):
                add("Poor work-life balance")
        if "salary" in lowered and re.search(r"\b(low|poor|underpaid|improvement|improvements|better|concern|needs?|need)\b", lowered):
            add("Salary concerns")
        if re.search(r"\bmanagement\b", lowered) and re.search(r"\b(poor|bad|toxic|unclear|unfair|lack|micromanage)\b", lowered):
            add("Management concerns")
        if re.search(r"\b(career growth|promotion|advancement)\b", lowered) and re.search(r"\b(lack|limited|no|poor|slow|stagnant|need)\b", lowered):
            add("Career growth concerns")

        category_terms = ("workload", "work-life balance", "work life balance", "salary", "management", "career growth")
        for clause in _split_observation_clauses(item):
            positive, negative = _keyword_polarity(clause)
            if negative > 0 or re.search(r"\b(too high|poor|bad|unfair|toxic|underpaid|overworked)\b", clause.lower()):
                if not any(category in clause.lower() for category in category_terms):
                    add(_shorten_text(clause))
    return concerns[:8]


def _fallback_summary(feedback_items: List[str], warning: Optional[str] = None) -> Dict[str, Any]:
    """Generate a simple rule-based summary when the LLM API is unavailable."""
    positive_items = []
    negative_items = []
    mixed_items = []
    neutral_items = []

    for item in feedback_items:
        label = _fallback_sentiment(item)
        if label == "Positive":
            positive_items.append(item)
        elif label == "Negative":
            negative_items.append(item)
        elif label == "Mixed":
            mixed_items.append(item)
        else:
            neutral_items.append(item)

    total = len(feedback_items)
    summary = (
        f"Analyzed {total} feedback submission(s): "
        f"{len(positive_items)} positive, {len(negative_items)} negative, "
        f"{len(mixed_items)} mixed, "
        f"and {len(neutral_items)} neutral."
    )

    positives = _positive_observations(feedback_items)
    concerns = _concerns(feedback_items)

    if (negative_items or mixed_items or concerns) and (positive_items or mixed_items or positives):
        summary += " Employees shared both encouraging experiences and areas needing improvement."
    elif negative_items or concerns:
        summary += " Key themes point to workplace challenges that may need attention."
    elif positive_items or positives:
        summary += " Overall sentiment is encouraging with positive workplace observations."
    else:
        summary += " Feedback is mostly balanced or informational."
    if positives:
        summary += " Common positive observations include " + "; ".join(positives[:3]) + "."
    if concerns:
        summary += " Areas requiring improvement include " + "; ".join(concerns[:3]) + "."

    return {
        "summary": summary,
        "concerns": concerns,
        "positives": positives,
        "executive_summary": summary,
        "recommendations": management_recommendations(feedback_items),
        "overall_sentiment": "Mixed or balanced" if mixed_items else (
            "Negative" if negative_items else "Positive" if positive_items else "Neutral"
        ),
        "method": "Fallback (Rule-based)",
        "warning": warning,
    }


def _parse_summary_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON output from the LLM response safely."""
    if not raw_text:
        return None

    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    summary = data.get("summary")
    concerns = data.get("concerns", [])
    positives = data.get("positives", [])

    if not isinstance(summary, str) or not summary.strip():
        return None
    if not isinstance(concerns, list) or not isinstance(positives, list):
        return None

    return {
        "summary": summary.strip(),
        "concerns": [str(item).strip() for item in concerns if str(item).strip()],
        "positives": [str(item).strip() for item in positives if str(item).strip()],
        "executive_summary": str(data.get("executive_summary", summary)).strip(),
        "recommendations": [str(item).strip() for item in data.get("recommendations", []) if str(item).strip()],
        "overall_sentiment": str(data.get("overall_sentiment", "")).strip(),
    }


def _fallback_advanced_fields(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Add consistent advanced fallback fields without changing existing keys."""
    summary.setdefault("executive_summary", summary.get("summary", ""))
    summary.setdefault("recommendations", [])
    summary.setdefault("overall_sentiment", "")
    return summary


def summarize_feedback(feedback_items: List[str]) -> Dict[str, Any]:
    """
    Summarize one or more employee feedback entries.

    Returns a dictionary containing:
    - summary: short overall summary
    - concerns: list of main concerns
    - positives: list of positive observations
    - method: AI (LLM) or Fallback (Rule-based)
    - warning: optional status message if fallback was used
    """
    cleaned_items = [
        item.strip()
        for item in feedback_items
        if isinstance(item, str) and item.strip()
    ]
    if not cleaned_items:
        raise ValueError("No valid feedback provided for summarization.")

    api_key = _get_api_key()
    if not api_key:
        return _fallback_advanced_fields(_fallback_summary(
            cleaned_items,
            warning="OpenAI API key is not configured. Using built-in rule-based summary.",
        ))

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    formatted_feedback = "\n".join(
        f"{idx}. {mask_sensitive_identifiers(text)}"
        for idx, text in enumerate(cleaned_items[:100], start=1)
    )

    try:
        client = OpenAI(api_key=api_key, timeout=30.0)
        response = client.chat.completions.create(
            model=model,
            temperature=0.2,
            max_tokens=450,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You summarize employee feedback clearly and concisely. "
                        "Return ONLY valid JSON with these exact keys:\n"
                        '{\n'
                        '  "summary": "2-3 sentence plain-English summary",\n'
                        '  "concerns": ["short concern 1", "short concern 2"],\n'
                        '  "positives": ["short positive observation 1", "short positive observation 2"],\n'
                        '  "executive_summary": "concise HR executive summary",\n'
                        '  "recommendations": ["action connected to a reported concern"],\n'
                        '  "overall_sentiment": "brief overall workplace sentiment"\n'
                        '}\n'
                        "Do not include personal names or identifiers."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Summarize the following employee feedback:\n\n{formatted_feedback}",
                },
            ],
        )

        content = response.choices[0].message.content if response.choices else ""
        parsed = _parse_summary_json(content or "")
        if not parsed:
            return _fallback_summary(
                cleaned_items,
                warning="Unexpected API response format. Used built-in rule-based summary.",
            )

        return {
            "summary": parsed["summary"],
            "concerns": parsed["concerns"],
            "positives": parsed["positives"],
            "executive_summary": parsed["executive_summary"],
            "recommendations": parsed["recommendations"],
            "overall_sentiment": parsed["overall_sentiment"],
            "method": "AI (LLM)",
            "warning": None,
        }

    except AuthenticationError:
        reason = "Invalid OpenAI API credentials. Using built-in rule-based summary."
    except RateLimitError:
        reason = "OpenAI API rate limit reached. Using built-in rule-based summary."
    except APIConnectionError:
        reason = "Could not connect to OpenAI API. Using built-in rule-based summary."
    except APIError as exc:
        reason = f"OpenAI API error ({exc.__class__.__name__}). Using built-in rule-based summary."
    except ImportError as exc:
        reason = f"OpenAI runtime dependency could not load ({exc.__class__.__name__}). Using built-in rule-based summary."
    except Exception:
        reason = "Unexpected error during AI summarization. Using built-in rule-based summary."

    log_safe_event(f"Feedback summarization fallback triggered: {reason}")
    return _fallback_advanced_fields(_fallback_summary(cleaned_items, warning=reason))
