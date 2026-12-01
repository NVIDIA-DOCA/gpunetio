#!/usr/bin/env python3
"""Check or fix tracked C/C++ and CUDA files with a pinned clang-format."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import venv


CLANG_FORMAT_VERSION = "18.1.8"
ROOT = Path(__file__).resolve().parent.parent
EXTENSIONS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh"}


def has_pinned_version(executable):
    try:
        version = subprocess.check_output([str(executable), "--version"], text=True,
                                          stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return False
    match = re.search(r"\bversion (\d+\.\d+\.\d+)\b", version)
    return bool(match and match.group(1) == CLANG_FORMAT_VERSION)


def formatter():
    """Reuse the exact version on PATH, or install it without changing system packages."""
    installed = shutil.which("clang-format")
    if installed and has_pinned_version(installed):
        return Path(installed)

    cache = ROOT / ".cache" / ("clang-format-" + CLANG_FORMAT_VERSION)
    executable = cache / "bin" / "clang-format"
    if not executable.is_file():
        print("Installing clang-format " + CLANG_FORMAT_VERSION + " in " + str(cache), flush=True)
        venv.create(cache, with_pip=True)
        subprocess.run(
            [str(cache / "bin" / "python"), "-m", "pip", "install",
             "--disable-pip-version-check", "--no-cache-dir", "--only-binary=:all:", "--no-deps",
             "clang-format==" + CLANG_FORMAT_VERSION],
            check=True,
        )
    if not has_pinned_version(executable):
        raise RuntimeError("Unexpected formatter version; remove " + str(cache) + " and retry.")
    return executable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check formatting (default)")
    mode.add_argument("--fix", action="store_true", help="format files in place")
    args = parser.parse_args()

    # NUL delimiters preserve spaces and newlines in Git filenames. Only indexed
    # files are included, so build output and nested worktrees are left alone.
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--cached"], cwd=ROOT)
    files = sorted({
        os.fsdecode(name) for name in tracked.split(b"\0")
        if name and Path(os.fsdecode(name)).suffix in EXTENSIONS
    })
    files = [name for name in files if (ROOT / name).is_file() and not (ROOT / name).is_symlink()]
    if not files:
        print("No tracked C/C++ or CUDA files found.")
        return 0

    executable = formatter()
    flags = ["-i"] if args.fix else ["--dry-run", "--Werror", "--ferror-limit=1"]
    failed = 0
    # Small batches avoid command-line length limits while checking every file.
    for start in range(0, len(files), 50):
        result = subprocess.run(
            [str(executable), "--style=file:" + str(ROOT / ".clang-format"),
             "--fallback-style=none", *flags, "--", *files[start:start + 50]],
            cwd=ROOT,
        )
        failed |= result.returncode != 0
    if failed:
        print("Formatting failed. Run python3 scripts/format.py --fix to apply formatting.", file=sys.stderr)
        return 1
    print(("Formatted" if args.fix else "Formatting passed for") + " " + str(len(files)) + " files.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError, RuntimeError) as error:
        print("Formatting error: " + str(error), file=sys.stderr)
        sys.exit(2)
