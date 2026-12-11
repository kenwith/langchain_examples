"""Tests for syntax and security of example files."""
from pathlib import Path
import ast
import importlib.util
import re
import sys
import pytest

# Directory containing example files
EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"

# Patterns for obvious hardcoded credentials (used in dedicated security test)
# Each pattern captures the assigned value to allow placeholder detection.
SECRET_ASSIGNMENT_PATTERNS = [
    re.compile(
        r"(?i)\b(?:password|passwd|pwd)\s*[=:]\s*(['\"])(?P<value>(?:(?!\1).)*)\1"
    ),
    re.compile(
        r"(?i)\b(?:api[_-]?key|apikey|secret|token|access_token|auth_token)\s*[=:]\s*(['\"])(?P<value>(?:(?!\1).)*)\1"
    ),
    re.compile(
        r"(?i)\b(?:aws_access_key_id|aws_secret_access_key)\s*[=:]\s*(['\"])(?P<value>(?:(?!\1).)*)\1"
    ),
]

# Substrings that indicate a placeholder rather than a real secret
PLACEHOLDER_SUBSTRINGS = [
    "your",
    "example",
    "changeme",
    "placeholder",
    "dummy",
    "test",
    "xxxx",
    "yyyy",
    "zzzz",
    "1234",
    "abcd",
    "secret",
]


def _looks_like_placeholder(value: str) -> bool:
    """Return True if the value is empty or contains placeholder substrings."""
    lowered = value.lower()
    if len(value) < 8:
        return True
    return any(sub in lowered for sub in PLACEHOLDER_SUBSTRINGS)


def _discover_example_files():
    """Return a sorted list of all Python example files.

    Discovery is performed recursively at test time, so new examples are
    picked up automatically without any additional configuration.
    """
    example_files = sorted(EXAMPLES_DIR.rglob("*.py"))
    if not example_files:
        raise FileNotFoundError(f"No example files found in {EXAMPLES_DIR}")
    return example_files


def _import_example(file_path: Path):
    """Import an example module from its file path."""
    rel_path = file_path.relative_to(EXAMPLES_DIR)
    module_name = "_langchain_example_" + re.sub(r"[^0-9a-zA-Z]", "_", str(rel_path.with_suffix("")))
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None:
        raise ImportError(f"Could not create a module spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)


@pytest.fixture(scope="session")
def example_files():
    """Provide the list of example files to tests."""
    return _discover_example_files()


def test_example_syntax(example_files):
    """Check that all example files are syntactically valid and importable."""
    for file_path in example_files:
        # Read source
        source = file_path.read_text(encoding="utf-8")
        # Parse and compile to catch syntax errors
        try:
            tree = ast.parse(source)
            compile(source, str(file_path), "exec")
        except SyntaxError as e:
            pytest.fail(f"Syntax error in {file_path}: {e}")
        # Check module docstring
        if not ast.get_docstring(tree):
            pytest.fail(f"Missing module docstring in {file_path}")
        # Import the module to catch runtime import errors
        try:
            _import_example(file_path)
        except Exception as e:
            pytest.fail(f"Failed to import {file_path}: {e}")


def test_no_hardcoded_credentials(example_files):
    """Fail if any example file contains hardcoded secrets (e.g., API keys, passwords)."""
    for file_path in example_files:
        source = file_path.read_text(encoding="utf-8")
        for pattern in SECRET_ASSIGNMENT_PATTERNS:
            for match in pattern.finditer(source):
                value = match.group("value")
                if not _looks_like_placeholder(value):
                    pytest.fail(
                        f"Potential hardcoded credential in {file_path}: "
                        f"matched pattern '{pattern.pattern}' with value '{value}'"
                    )
