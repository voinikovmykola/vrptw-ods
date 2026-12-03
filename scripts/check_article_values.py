"""Compare the numbers printed in the article with results/numbers.json.

    python scripts/check_article_values.py [--paper PAPER] [--template TEMPLATE]
                                           [--numbers NUMBERS]

The manuscript marks every computed number with a placeholder ``⟦NUM:key⟧``,
whose key is a key of numbers.json (definitions: manuscript/EDITLOG.md, section 4).

- If PAPER still contains placeholders, each key must exist in numbers.json;
  the unresolved placeholders are listed.
- With ``--template`` (the version with placeholders), each placeholder is
  located in PAPER by the text around it in the template, and the printed value
  is compared with numbers.json at the printed precision (rounding half up:
  92.7 matches [92.65, 92.75)). "< 0.001" matches any smaller value; a range
  "a–b" is compared number by number; text values must be equal.

Exits with status 1 on any mismatch, unknown key, unresolved placeholder or a
placeholder whose position cannot be found.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from outage_vrptw import paths

PLACEHOLDER = re.compile(r"⟦NUM:([A-Za-z0-9_]+)⟧")
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")
CONTEXT = 30
MAX_PRINTED = 200  # characters; the longest value is the revision_effect phrase


def normalize(text: str) -> str:
    # Ukrainian text uses a decimal comma ("6,3"); a comma before three digits separates thousands
    text = re.sub(r"(\d),(\d{1,2})(?!\d)", r"\1.\2", text)
    return (
        text.replace("−", "-").replace(" ", "").replace(" ", "").replace("\\", "").replace(",", "")
    )


def rounded(value: float, printed: str) -> Decimal:
    places = len(printed.split(".")[1]) if "." in printed else 0
    return Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)


def compare(printed: str, value) -> tuple[bool, str]:
    text = normalize(printed).strip()
    if isinstance(value, str):
        expected = NUMBER.findall(normalize(value))
        found = NUMBER.findall(text)
        if expected and len(expected) == len(found):
            ok = all(rounded(float(e), f) == Decimal(f) for e, f in zip(expected, found))
            return ok, value
        return text == value, value
    if text.startswith("<"):
        bound = NUMBER.search(text)
        return bool(bound) and value < float(bound.group()), f"{value:.3g}"
    found = NUMBER.search(text)
    if not found:
        return False, f"{value}"
    number = found.group()
    ok = rounded(abs(value) if not number.startswith(("-", "+")) else value, number.lstrip("+"))
    return ok == Decimal(number.lstrip("+")), f"{value:.6g}"


def locate(template: str, paper: str) -> list[tuple[str, str | None]]:
    """Printed text of each placeholder of the template, found by its surrounding text."""
    located = []
    position = 0
    matches = list(PLACEHOLDER.finditer(template))
    for j, match in enumerate(matches):
        start = matches[j - 1].end() if j else 0
        before = template[max(start, match.start() - CONTEXT) : match.start()]
        end = matches[j + 1].start() if j + 1 < len(matches) else len(template)
        after = template[match.end() : min(end, match.end() + CONTEXT)]
        i = paper.find(before, position) if before else position
        if i < 0:
            located.append((match.group(1), None))
            continue
        value_start = i + len(before)
        k = paper.find(after, value_start) if after else value_start + 20
        if k < 0 or k - value_start > MAX_PRINTED:
            located.append((match.group(1), None))
            continue
        located.append((match.group(1), paper[value_start:k]))
        position = k
    return located


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paper", type=Path, default=paths.MANUSCRIPT)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--numbers", type=Path, default=paths.RESULTS / "numbers.json")
    args = parser.parse_args()
    numbers = json.loads(args.numbers.read_text())
    paper = args.paper.read_text(encoding="utf-8")
    failures = 0

    for key in sorted(set(PLACEHOLDER.findall(paper))):
        known = key in numbers
        failures += 1
        print(f"{'UNRESOLVED' if known else 'UNKNOWN KEY':16s} {key}")

    if args.template:
        template = args.template.read_text(encoding="utf-8")
        for key, printed in locate(template, paper):
            if key not in numbers:
                status, info = "UNKNOWN KEY", ""
            elif printed is None:
                status, info = "NOT FOUND", ""
            elif PLACEHOLDER.search(printed):
                continue
            else:
                ok, info = compare(printed, numbers[key])
                status = "OK" if ok else "MISMATCH"
            failures += status != "OK"
            print(f"{status:16s} {key:36s} printed={printed!r:16} computed={info}")

    print("all values match" if not failures else f"{failures} problems")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
