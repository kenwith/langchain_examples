from pathlib import Path
import pytest

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"

def test_example_syntax():
    """
    Ensure all example Python files in the examples directory have valid syntax.
    Includes the new self-querying retriever example.
    Provides specific failure messages for invalid files.
    """
    # Collect all Python files in the examples directory (top-level only, adjust as needed)
    python_files = {path for path in EXAMPLES_DIR.iterdir() if path.suffix == '.py'}
    # If examples are in subdirectories, use rglob instead:
    # python_files = {path for path in EXAMPLES_DIR.rglob('*.py')}

    # Ensure the self-querying retriever example is present and will be tested
    self_query_file = EXAMPLES_DIR / "self_querying_retriever.py"
    assert self_query_file.exists(), f"Self-querying retriever example file not found: {self_query_file}"
    assert self_query_file in python_files, f"Self-querying retriever example not included in test set: {self_query_file}"

    for file_path in sorted(python_files):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                source = f.read()
            compile(source, str(file_path), 'exec')
        except SyntaxError as e:
            raise AssertionError(
                f"Syntax error in {file_path.name}: {e.msg} (line {e.lineno})"
            ) from e
        except Exception as e:
            raise AssertionError(
                f"Unexpected error while checking {file_path.name}: {e}"
            ) from e
