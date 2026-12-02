import re

# Try patterns from most specific to least specific.
# Take the last match so self-corrections are honored.
PATTERNS = [
    # "Answer: B" / "Answer: **B**" / "Answer: $B$"
    r"(?i)Answer\s*:\s*\$?\*{0,2}\s*([A-J])\b",
    # "The answer is B" / "The correct answer is B" / "The best answer is B"
    r"(?i)the\s+(?:correct|best|final)?\s*answer\s+is\s*:?\s*\*{0,2}\s*([A-J])\b",
    # "Answer is B"
    r"(?i)answer\s+is\s*:?\s*\*{0,2}\s*([A-J])\b",
    # Standalone letter on the last line: just "B" or "**B**" or "(B)"
    r"(?m)^\s*\(??\*{0,2}([A-J])\*{0,2}\)??\s*\.?\s*$",
]


def compute_score(solution_str, ground_truth) -> float:
    for pattern in PATTERNS:
        matches = re.findall(pattern, solution_str)
        if matches:
            return 1.0 if matches[-1].upper() == ground_truth else 0.0
    return 0.0
