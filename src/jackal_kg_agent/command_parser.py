from __future__ import annotations

import re

from jackal_kg_agent.models import MissionIntent, ParsedCommand

COLORS = {
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
    "gray",
    "grey",
    "orange",
    "purple",
    "pink",
    "brown",
}

KNOWN_CATEGORIES = {
    "backpack",
    "bag",
    "mug",
    "cup",
    "chair",
    "box",
    "extinguisher",
    "fire extinguisher",
    "bottle",
    "water bottle",
    "suitcase",
    "luggage",
    "plant",
    "potted plant",
    "laptop",
    "computer",
    "hard hat",
    "helmet",
    "traffic cone",
    "cone",
    "stop sign",
    "phone",
}


class CommandParser:
    """Constrained v0.1 parser for find-object commands."""

    _find_patterns = [
        re.compile(r"^\s*(find|look for|search for|locate)\s+(?P<object>.+?)\.?\s*$", re.I),
        re.compile(
            r"^\s*(can you|please)?\s*(find|look for|search for|locate)\s+(?P<object>.+?)\.?\s*$",
            re.I,
        ),
    ]

    def parse(self, transcript: str) -> ParsedCommand:
        cleaned = " ".join(transcript.strip().lower().split())
        if not cleaned:
            return ParsedCommand(
                supported=False,
                transcript=transcript,
                confidence=0.0,
                reason="Empty transcript.",
            )

        for pattern in self._find_patterns:
            match = pattern.match(cleaned)
            if match:
                target_text = self._normalize_target(match.group("object"))
                constraints = self._extract_constraints(target_text)
                confidence = 0.92 if constraints.get("category") else 0.78
                return ParsedCommand(
                    supported=True,
                    transcript=transcript,
                    confidence=confidence,
                    intent=MissionIntent(
                        intent="find_object",
                        target_text=target_text,
                        constraints=constraints,
                        confidence=confidence,
                    ),
                )

        return ParsedCommand(
            supported=False,
            transcript=transcript,
            confidence=0.25,
            reason="I can only run find-object missions right now.",
        )

    def _normalize_target(self, text: str) -> str:
        text = re.sub(r"\b(my|the|a|an)\b", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip(" .")

    def _extract_constraints(self, target_text: str) -> dict[str, str | None]:
        words = set(target_text.split())
        color = next((word for word in target_text.split() if word in COLORS), None)
        category = None
        for known in sorted(KNOWN_CATEGORIES, key=len, reverse=True):
            if known in target_text or known in words:
                category = known
                break

        location_hint = None
        if "near" in words:
            location_hint = target_text.split("near", maxsplit=1)[1].strip() or None
        elif "in" in words:
            location_hint = target_text.split("in", maxsplit=1)[1].strip() or None

        return {
            "color": color,
            "category": category,
            "location_hint": location_hint,
        }
