"""Fail if any file in the repository looks like it holds a credential.

    python scripts/check_secrets.py            (what CI runs)

Checks the files Git knows about (tracked or staged); outside a Git checkout it walks the folder.
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from zastor.secrets import find_secrets  # noqa: E402

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv"}
MAX_BYTES = 2_000_000


def candidate_files():
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return [os.path.join(ROOT, p) for p in out.splitlines() if p]
    except (OSError, subprocess.CalledProcessError):
        found = []
        for base, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            found += [os.path.join(base, f) for f in files]
        return found


def scan(paths):
    problems = []
    for path in paths:
        try:
            if not os.path.isfile(path) or os.path.getsize(path) > MAX_BYTES:
                continue
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError):
            continue
        for name in find_secrets(text):
            problems.append((os.path.relpath(path, ROOT), name))
    return problems


def main():
    problems = scan(candidate_files())
    for path, name in problems:
        print(f"possible secret ({name}) in {path}")   # never print the value itself
    if problems:
        print("Remove it, then REVOKE the credential: it must be treated as leaked.")
        return 1
    print("no secrets found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
