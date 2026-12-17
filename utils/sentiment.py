"""Sentiment analysis utility with LLM API integration and keyword fallback."""

import os
import re
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError

from utils.privacy import log_safe_event, mask_sensitive_identifiers

PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")

VALID_SENTIMENTS = {"Positive", "Negative", "Neutral", "Mixed"}
NEGATION_WORDS = {"not", "no", "never", "hardly", "barely", "neither", "isnt", "wasnt", "dont", "didnt", "cant"}

POSITIVE_WORDS = {
    "good", "great", "excellent", "amazing", "awesome", "helpful", "supportive",
    "happy", "satisfied", "love", "loved", "like", "enjoy", "enjoyed", "positive",
    "collaborative", "flexible", "clear", "fair", "appreciate", "appreciated",
    "growth", "opportunity", "opportunities", "productive", "friendly", "welcoming",
    "balanced", "transparent", "encouraging", "recognition", "rewarding", "best",
    "smooth", "improving", "improved", "fantastic", "wonderful", "pleased",
}

NEGATIVE_WORDS = {
    "bad", "poor", "terrible", "awful", "horrible", "hate", "hated", "dislike",
    "unhappy", "unsatisfied", "dissatisfied", "negative", "stress", "stressed",
    "stressful", "burnout", "overworked", "underpaid", "unfair", "unclear",
    "toxic", "micromanage", "micromanagement", "slow", "broken", "frustrating",
    "frustrated", "lack", "lacking", "ignored", "disappointed", "disappointing",
    "confusing", "confused", "worst", "problem", "problems", "issue", "issues",
    "difficult", "hard", "exhausted", "overwhelming", "inadequate", "delayed",
    "excessive",
}


def _get_api_key() -> Optional[str]:
    """Return a configured OpenAI API key, or None if missing/placeholder."""
    load_dotenv(PROJECT_DIR / ".env", override=False)
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key or key == "your_openai_api_key_here":
        return None
    return key


def _fallback_sentiment(text: str) -> str:
    """Classify sentiment using separate positive and negative keyword scores."""
    tokens = re.findall(r"\b[a-z']+\b", text.lower())
    positive_score = 0
    negative_score = 0

    for idx, token in enumerate(tokens):
        clean_token = token.replace("'", "")
        preceding = [value.replace("'", "") for value in tokens[max(0, idx - 3):idx]]
        negated = any(word in NEGATION_WORDS for word in preceding)

        if clean_token in POSITIVE_WORDS:
            if negated:
                negative_score += 1
            else:
                positive_score += 1
        elif clean_token in NEGATIVE_WORDS:
            if negated:
                positive_score += 1
            else:
                negative_score += 1

    lowered = text.lower()
    if re.search(r"workload.{0,25}\b(too\s+)?(high|excessive|heavy|overwhelming)\b", lowered):
        negative_score += 1
    if re.search(r"\bsalary\b.{0,35}\b(improvement(s)?|increase(s)?|raise(s)?|need(ed)? better)\b", lowered):
        negative_score += 1
    if re.search(r"(better|poor|lack of|no)\s+(?:work[- ]life\s+balance|balance)", lowered):
        negative_score += 1

    if positive_score and negative_score:
        return "Mixed"
    if positive_score > negative_score:
        return "Positive"
    if negative_score > positive_score:
        return "Negative"
    return "Neutral"


def _parse_llm_sentiment(raw_text: str) -> Optional[str]:
    """Normalize and validate the LLM sentiment label."""
    if not raw_text:
        return None

    cleaned = raw_text.strip().strip(".").strip()
    lowered = cleaned.lower()

    for label in VALID_SENTIMENTS:
        if lowered == label.lower():
            return label

    # Check if the response starts with or contains exactly one valid label
    matches = [label for label in VALID_SENTIMENTS if re.search(rf"\b{label.lower()}\b", lowered)]
    if len(matches) == 1:
        return matches[0]

    return None


def analyze_sentiment(feedback: str) -> Dict[str, Optional[str]]:
    """
    Analyze employee feedback sentiment as Positive, Negative, Neutral, or Mixed.

    Uses the OpenAI LLM API when configured, and falls back to keyword-based
    classification if the API key is missing or an API error occurs.
    """
    if not isinstance(feedback, str) or not feedback.strip():
        raise ValueError("Feedback text cannot be empty.")
    if len(feedback.strip()) > 5000:
        raise ValueError("Feedback text must not exceed 5000 characters.")

    api_key = _get_api_key()
    if not api_key:
        return {
            "sentiment": _fallback_sentiment(feedback),
            "method": "Fallback (Keyword-based)",
            "warning": "OpenAI API key is not configured. Using built-in keyword fallback.",
        }

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    masked_feedback = mask_sensitive_identifiers(feedback.strip())

    try:
        client = OpenAI(api_key=api_key, timeout=20.0)
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=10,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an HR feedback sentiment classifier. "
                        "Classify the employee feedback into exactly one word: "
                        "Positive, Negative, or Neutral, or Mixed."
                    ).replace(", or Neutral, or Mixed.", ": Positive, Negative, Neutral, or Mixed."),
                },
                {"role": "user", "content": masked_feedback},
            ],
        )

        content = response.choices[0].message.content if response.choices else ""
        label = _parse_llm_sentiment(content or "")
        if not label:
            return {
                "sentiment": _fallback_sentiment(feedback),
                "method": "Fallback (Keyword-based)",
                "warning": "Unexpected API response format. Used built-in keyword fallback.",
            }

        return {
            "sentiment": label,
            "method": "AI (LLM)",
            "warning": None,
        }

    except AuthenticationError:
        reason = "Invalid OpenAI API credentials. Using built-in keyword fallback."
    except RateLimitError:
        reason = "OpenAI API rate limit reached. Using built-in keyword fallback."
    except APIConnectionError:
        reason = "Could not connect to OpenAI API. Using built-in keyword fallback."
    except APIError as exc:
        reason = f"OpenAI API error ({exc.__class__.__name__}). Using built-in keyword fallback."
    except ImportError as exc:
        reason = f"OpenAI runtime dependency could not load ({exc.__class__.__name__}). Using built-in keyword fallback."
    except Exception:
        reason = "Unexpected error during AI analysis. Using built-in keyword fallback."

    log_safe_event(f"Sentiment analysis fallback triggered: {reason}")
    return {
        "sentiment": _fallback_sentiment(feedback),
        "method": "Fallback (Keyword-based)",
        "warning": reason,
    }
