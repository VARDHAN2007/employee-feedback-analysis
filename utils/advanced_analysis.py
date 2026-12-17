"""Beginner-friendly helpers for concern detection and advanced feedback insights."""

import re
from collections import Counter
from typing import Dict, Iterable, List


CONCERN_RULES = {
    "High workload": (r"\b(workload|work load|hours|deadlines)\b", r"\b(high|heavy|too much|overwhelming|excessive|long|tight|severe|unbearable|awful|terrible)\b"),
    "Poor work-life balance": (r"\b(work[- ]life balance|personal life|overtime|time off)\b", r"\b(poor|bad|lack|difficult|need|better|imbalanced|no)\b"),
    "Salary dissatisfaction": (r"\b(salary|pay|compensation|wages)\b", r"\b(low|poor|unfair|underpaid|better|increase|improvement|raise|dissatisfied|unhappy)\b"),
    "Management issues": (r"\b(management|manager|managers|leadership)\b", r"\b(poor|bad|toxic|unclear|unfair|micromanage|lack|issue|problem)\b"),
    "Communication problems": (r"\b(communication|information|updates|feedback)\b", r"\b(poor|bad|unclear|late|lack|limited|not|missing|problem)\b"),
    "Lack of career growth": (r"\b(career|promotion|growth|advancement|development)\b", r"\b(lack|limited|no|poor|slow|stagnant|need|few|opportunity)\b"),
    "Workplace environment": (r"\b(workplace|environment|office|culture)\b", r"\b(poor|bad|toxic|unsafe|uncomfortable|stressful)\b"),
    "Employee recognition": (r"\b(recognition|appreciation|reward|recognise|recognized)\b", r"\b(lack|limited|no|poor|need|missing|rare|appreciated|recognize)\b"),
    "Team collaboration": (r"\b(team|teams|colleague|collaboration|communication)\b", r"\b(poor|bad|silo|difficult|lack|supportive|great|collaborative)\b"),
    "Job satisfaction": (r"\b(job satisfaction|motivated|engagement|engaged|enjoy|satisfied|unsatisfied)\b", r"\b(poor|low|lack|dissatisfied|unsatisfied|frustrated|unhappy)\b"),
}

SEVERITY_WORDS = {
    "high": r"\b(severe|critical|urgent|extreme|unbearable|terrible|awful|crisis|unsafe|burnout)\b",
    "medium": r"\b(too much|high|poor|bad|difficult|frequent|slow|limited|unfair)\b",
}

IMPROVEMENTS = {
    "High workload": "Review staffing and distribute work more evenly.",
    "Poor work-life balance": "Review workload, overtime, and flexible work policies.",
    "Salary dissatisfaction": "Review compensation, pay bands, and salary communication.",
    "Management issues": "Provide management coaching and clearer accountability.",
    "Communication problems": "Improve update cadence and feedback channels.",
    "Lack of career growth": "Offer clear career paths and development opportunities.",
    "Workplace environment": "Address workplace or culture concerns with employee input.",
    "Employee recognition": "Create consistent recognition and appreciation practices.",
    "Team collaboration": "Improve cross-team processes and collaboration support.",
    "Job satisfaction": "Discuss role fit, engagement drivers, and employee support.",
}


def identify_concerns(text: str) -> List[str]:
    """Identify concerns explicitly supported by feedback text."""
    if not isinstance(text, str) or not text.strip():
        return []
    lowered = text.lower()
    found = []
    for concern, (topic_pattern, negative_pattern) in CONCERN_RULES.items():
        topic_match = re.search(topic_pattern, lowered)
        if not topic_match:
            continue
        negative_match = re.search(negative_pattern, lowered)
        if not negative_match:
            continue

        # Positive statements should not create concern entries.
        positive_environment = (
            concern == "Workplace environment"
            and re.search(r"\b(excellent|great|positive|supportive|friendly)\b", lowered)
            and not re.search(r"\b(poor|bad|toxic|unsafe|stressful)\b", lowered)
        )
        positive_recognition = (
            concern == "Employee recognition"
            and re.search(r"\b(appreciated|recognized|recognition is good)\b", lowered)
            and not re.search(r"\b(lack|limited|no|missing|poor)\b", lowered)
        )
        positive_team = (
            concern == "Team collaboration"
            and re.search(r"\b(supportive|great|collaborative)\b", lowered)
            and not re.search(r"\b(poor|bad|difficult|lack)\b", lowered)
        )
        if positive_environment or positive_recognition or positive_team:
            continue
        found.append(concern)
    return found


def concern_frequencies(feedback_items: Iterable[str]) -> Dict[str, int]:
    counter = Counter()
    for item in feedback_items:
        counter.update(set(identify_concerns(item)))
    return dict(sorted(counter.items(), key=lambda pair: (-pair[1], pair[0])))


def prioritize_concerns(feedback_items: Iterable[str]) -> List[Dict[str, object]]:
    """Prioritize concerns using frequency and explicit severity language."""
    items = [item for item in feedback_items if isinstance(item, str) and item.strip()]
    frequencies = concern_frequencies(items)
    prioritized = []
    for concern, mentions in frequencies.items():
        severity = "Low"
        related_text = " ".join(
            item for item in items if concern in identify_concerns(item)
        ).lower()
        if re.search(SEVERITY_WORDS["high"], related_text):
            severity = "High"
        elif mentions >= 3 or re.search(SEVERITY_WORDS["medium"], related_text):
            severity = "Medium"
        prioritized.append({
            "Concern": concern,
            "Mentions": mentions,
            "Priority": severity,
            "Suggested improvement": IMPROVEMENTS[concern],
        })
    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    return sorted(prioritized, key=lambda row: (priority_order[row["Priority"]], -row["Mentions"], row["Concern"]))


def management_recommendations(feedback_items: Iterable[str]) -> List[str]:
    concerns = set(concern_frequencies(feedback_items).keys())
    return [IMPROVEMENTS[concern] for concern in IMPROVEMENTS if concern in concerns]


def advanced_insights(feedback_items: Iterable[str], sentiments: Iterable[str]) -> Dict[str, object]:
    items = [item for item in feedback_items if isinstance(item, str) and item.strip()]
    labels = list(sentiments)
    counts = Counter(labels)
    positive = counts.get("Positive", 0) + counts.get("Mixed", 0)
    negative = counts.get("Negative", 0) + counts.get("Mixed", 0)
    ratio = round(positive / negative, 2) if negative else (float(positive) if positive else 0.0)
    frequencies = concern_frequencies(items)
    mixed_observations = [
        item for item, label in zip(items, labels)
        if label == "Mixed"
    ]
    return {
        "total": len(items),
        "sentiment_counts": dict(counts),
        "positive_negative_ratio": ratio,
        "top_concerns": list(frequencies.items())[:5],
        "mixed_observations": mixed_observations[:5],
        "recommendations": management_recommendations(items),
    }
