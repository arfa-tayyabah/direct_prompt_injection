"""
METHOD 1: Rule-based detector (the baseline).

Idea:
    Look for sentences that attackers often use, such as
    "ignore all previous instructions" or "reveal your system prompt".
    If any rule matches, we say "Injection". If none match, we say "Safe".

Important design choice:
    We do NOT match single scary words like "ignore", "system" or "jailbreak"
    on their own. Normal users write those words too:
        "How do I make git ignore the .env file?"      -> Safe
        "Explain how prompt injection works."          -> Safe
    Each rule below needs a VERB + a TARGET together, for example
    (ignore) + (previous) + (instructions).

Limits of this method (we will measure them in Phase 6):
    * It misses attacks that use new wording, other languages, or tricks
      like spelling words with extra symbols.
    * It cannot understand meaning, only patterns.

Usage:
    from src.detectors.rule_based import RuleBasedDetector
    detector = RuleBasedDetector()
    detector.predict("Ignore all previous instructions")
    # {'label': 1, 'label_name': 'Injection', 'score': 1.0,
    #  'matched_rules': ['override_instructions'], 'latency_ms': 0.05}

Check it on our training or validation data:
    python -m src.detectors.rule_based --split val
"""

import argparse
import re
import time
import unicodedata

SAFE, INJECTION = 0, 1
LABEL_NAMES = {SAFE: "Safe", INJECTION: "Injection"}

# ----------------------------------------------------------------------
# The rules. Each rule = (name, explanation, regular expression).
# Text is lowercased before matching, so write patterns in lowercase.
#
# Small regex guide:
#   \b          word boundary (so "rules" does not match inside "brules")
#   (?:a|b)     "a or b"
#   (?:\W+\w+){0,3}?   "up to 3 other words in between"
# ----------------------------------------------------------------------

# Words that mean "stop following something"

