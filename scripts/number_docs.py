#!/usr/bin/env python3
"""Number documentation files and update Markdown references.

Preview:
    python3 scripts/number_docs.py

Apply:
    python3 scripts/number_docs.py --apply
"""

import argparse
import re
import subprocess
from pathlib import Path

ORDER = [
    "quick_start.md",
    "cuda_basics.md",
    "financial_math.md",
    "compute_model.md",
    "tutorial.md",
    "architecture.md",
    "greeks.md",
    "early_exercise.md",
    "convergence.md",
    "pde.md",
    "validation.md",
    "timing.md",
]


def markdown_files(root):
    """Include tracked and untracked Markdown, respecting Git ignore rules."""
    result = subprocess.run(
        [
            "git", "-C", str(root), "ls-files",
            "--cached", "--others", "--exclude-standard",
            "-z", "--", "*.md",
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    names = result.stdout.decode("utf-8").split("\0")
    return sorted({
        root / name
        for name in names
        if name and (root / name).is_file()
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply changes; otherwise preview only.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root; defaults to the parent of scripts/.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    docs = root / "docs"

    mapping = {
        name: f"{index:02d}-{name}"
        for index, name in enumerate(ORDER, start=1)
    }

    renames = []
    for old_name, new_name in mapping.items():
        old = docs / old_name
        new = docs / new_name

        if old.exists() and new.exists():
            raise SystemExit(
                f"Both files exist; resolve this before continuing:\n"
                f"  {old}\n  {new}"
            )

        if old.is_file():
            renames.append((old, new))
        elif not new.is_file():
            raise SystemExit(f"Missing documentation file: {old}")

    # Match standalone filenames, including relative paths and anchors.
    # Already-numbered filenames do not match on subsequent runs.
    pattern = re.compile(
        r"(?<![A-Za-z0-9_.-])("
        + "|".join(re.escape(name) for name in mapping)
        + r")(?![A-Za-z0-9_.-])"
    )

    edits = {}
    for path in markdown_files(root):
        original = path.read_text(encoding="utf-8")
        updated = pattern.sub(
            lambda match: mapping[match.group(1)],
            original,
        )
        if updated != original:
            edits[path] = updated

    # All checks and content preparation happen before writing.
    for old, new in renames:
        print(
            f"Rename {old.relative_to(root)}"
            f" -> {new.relative_to(root)}"
        )

    for path in edits:
        print(f"Update references in {path.relative_to(root)}")

    if not renames and not edits:
        print("Documentation numbering is already applied.")
        return

    if not args.apply:
        print("\nPreview only. Run again with --apply to make changes.")
        return

    for path, content in edits.items():
        path.write_text(content, encoding="utf-8")

    for old, new in renames:
        old.rename(new)

    print("\nDone. Review with git diff and git status.")


if __name__ == "__main__":
    main()
