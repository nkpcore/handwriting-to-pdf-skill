#!/usr/bin/env python3
"""Validate a structured transcription file before rendering to handwritten PDF.

Usage:
  python scripts/validate_text.py work_dir/assignment_text.txt
"""
import argparse
import json
import os
import re
import sys

VALID_TAG_RE = re.compile(
    r"\[\[(?:BLACK|BLUE|CENTER|CENTER_UL|UL|PAGEBREAK|COL:\d+|FRAC:[^|]*\|[^|]*\|[^|]*\|[^\]]*|IMAGE:[^|]+\|\d+\|\d+|PLOT:[^\]]+)\]\]"
)
FRAC_RE = re.compile(r"^\[\[FRAC:([^|]*)\|([^|]*)\|([^|]*)\|([^\]]*)\]\]$")
IMG_RE = re.compile(r"^\[\[IMAGE:([^|]+)\|(\d+)\|(\d+)\]\]$")
PLOT_RE = re.compile(r"^\[\[PLOT:([^\]]+)\]\]$")
Q_RE = re.compile(r"\b(?:Q|Ques|Question)-(\d+)\b", re.IGNORECASE)

SUGGESTIONS = {
    "\u00b0": "remove or write '(C)'",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2022": "'- ' at start of line (auto-uses real bullet sprite)",
    "\u2192": "'->' (auto-uses real arrow sprite)",
}


def validate(txt_path: str) -> dict:
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"Text file not found: {txt_path}")

    raw = open(txt_path, encoding="utf-8-sig").read()
    lines = raw.splitlines()
    errors = []
    warnings = []
    questions = []
    units = []
    fracs = 0
    cols = 0
    plots = 0
    images = 0
    non_ascii = {}

    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped:
            continue

        # Check specific directives strictly
        eff = stripped[6:] if stripped.startswith("[[UL]]") else stripped
        if eff.startswith("[[FRAC:"):
            if FRAC_RE.match(eff):
                fracs += 1
            else:
                errors.append(f"L{idx}: malformed FRAC directive (need 3 pipes: lhs|num|den|rhs): {eff}")
        if eff.startswith("[[IMAGE:"):
            m = IMG_RE.match(eff)
            if not m:
                errors.append(f"L{idx}: malformed IMAGE directive: {eff}")
            else:
                images += 1
                if not os.path.exists(m.group(1)):
                    errors.append(f"L{idx}: missing IMAGE file: {m.group(1)}")
        if eff.startswith("[[PLOT:"):
            m = PLOT_RE.match(eff)
            if not m:
                errors.append(f"L{idx}: malformed PLOT directive: {eff}")
            else:
                plots += 1
                if not os.path.exists(m.group(1)):
                    errors.append(f"L{idx}: missing PLOT JSON file: {m.group(1)}")
                else:
                    try:
                        json.load(open(m.group(1), encoding="utf-8"))
                    except Exception as exc:
                        errors.append(f"L{idx}: invalid PLOT JSON {m.group(1)}: {exc}")
        if "[[COL:" in eff:
            cols += 1

        # Flag unknown or unclosed [[ / ]]
        rem = VALID_TAG_RE.sub("", line)
        if "[[" in rem or "]]" in rem:
            errors.append(f"L{idx}: unknown or unclosed directive: {line[:100]}")

        # Non-ASCII check
        for ch in rem:
            if ord(ch) > 127:
                non_ascii.setdefault(ch, []).append(idx)

        plain = VALID_TAG_RE.sub("", line).strip()
        if re.match(r"^UNIT[- ]", plain, re.IGNORECASE):
            units.append((idx, plain))
        qm = Q_RE.match(plain)
        if qm:
            questions.append((int(qm.group(1)), idx, plain[:70]))

    for ch, lnos in non_ascii.items():
        hint = SUGGESTIONS.get(ch, "replace with ASCII")
        warnings.append(f"Non-ASCII {repr(ch)} (U+{ord(ch):04X}) on lines {lnos[:8]} -> {hint}")

    # Check question numbering continuity
    q_nums = [q[0] for q in questions]
    if q_nums:
        expected = list(range(q_nums[0], q_nums[0] + len(q_nums)))
        if q_nums != expected:
            warnings.append(f"Question sequence is {q_nums} (expected continuous {expected})")

    word_count = sum(len(VALID_TAG_RE.sub("", l).split()) for l in lines)
    return {
        "file": os.path.abspath(txt_path),
        "lines": len(lines),
        "words": word_count,
        "units": units,
        "questions_count": len(questions),
        "question_numbers": q_nums,
        "tables_rows": cols,
        "fractions": fracs,
        "images": images,
        "plots": plots,
        "errors": errors,
        "warnings": warnings,
        "status": "OK" if not errors else "ERROR",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate handwriting transcription text file.")
    ap.add_argument("text_file", help="Path to structured .txt transcription file")
    args = ap.parse_args()

    res = validate(args.text_file)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if not res["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
