"""Tests for examples/119_multi_agent_collaboration.py.

These tests validate the graph state transitions and agent outputs using
mocked LLM responses. The example module is loaded dynamically from the
examples directory, and the provider-agnostic ``init_chat_model`` function
is patched to return a fake LLM.
"""

import importlib.util
from pathlib import Path
from unittest.mock import patch
