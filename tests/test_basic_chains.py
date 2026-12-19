"""Tests for the basic_chains module."""

from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage

from basic_chains import (
    build_chain,
    build_prompt,
    create_chain,
    format_response,
    run_example,
)


class FakeChatModel:
    """A fake chat model that returns a canned response."""

    def __init__(self, *args, **kwargs):
        """Accept and ignore any constructor arguments."""
        pass

    def invoke(self, messages):
        """Return a fixed AIMessage."""
        return AIMessage(content="Hello from the fake model!")


def test_build_chain_uses_patched_model():
    """Test that build_chain uses the patched model and does not hit the network."""
    with patch("basic_chains.ChatOpenAI", FakeChatModel):
        chain = build_chain()
        result = chain.invoke({"topic": "unit testing"})
        assert "Hello from the fake model!" in str(result)


def test_build_chain_with_empty_topic():
    """Test that build_chain handles an empty topic without errors."""
    with patch("basic_chains.ChatOpenAI", FakeChatModel):
        chain = build_chain()
        result = chain.invoke({"topic": ""})
        assert "Hello from the fake model!" in str(result)


def test_build_chain_with_special_characters():
    """Test that build_chain handles special characters in the topic."""
    special_topic = "!@#$%^&*()_+{}|:<>?~`-=[]\\;',./\n\t héllo wörld 你好 🎉"
    with patch("basic_chains.ChatOpenAI", FakeChatModel):
        chain = build_chain()
        result = chain.invoke({"topic": special_topic})
        assert "Hello from the fake model!" in str(result)


def test_build_prompt_formats_topic():
    """Test that build_prompt formats the topic into a prompt string."""
    prompt = build_prompt("unit testing")
    assert isinstance(prompt, str)
    assert "unit testing" in prompt


def test_run_example_uses_mocked_model():
    """Test that run_example builds the chain and invokes it with the mocked model."""
    with patch("basic_chains.ChatOpenAI", FakeChatModel):
        result = run_example()
        assert "Hello from the fake model!" in str(result)


def test_run_example_invokes_chain_with_topic():
    """Test that run_example constructs the chain and invokes it with a topic."""
    mock_chain = Mock()
    mock_chain.invoke.return_value = AIMessage(content="Mocked response")
    with patch("basic_chains.build_chain", return_value=mock_chain) as mock_build:
        result = run_example()
        mock_build.assert_called_once()
        mock_chain.invoke.assert_called_once()
        args, _ = mock_chain.invoke.call_args
        # The chain should be invoked with a dictionary containing a "topic" key.
        assert isinstance(args[0], dict)
        assert "topic" in args[0]
        assert "Mocked response" in str(result)


def test_create_chain_uses_patched_model():
    """Test that create_chain uses the patched model and does not hit the network."""
    with patch("basic_chains.ChatOpenAI", FakeChatModel):
        chain = create_chain()
        result = chain.invoke({"topic": "unit testing"})
        assert "Hello from the fake model!" in str(result)


def test_create_chain_with_empty_topic():
    """Test that create_chain handles an empty topic without errors."""
    with patch("basic_chains.ChatOpenAI", FakeChatModel):
        chain = create_chain()
        result = chain.invoke({"topic": ""})
        assert "Hello from the fake model!" in str(result)


def test_create_chain_with_special_characters():
    """Test that create_chain handles special characters in the topic."""
    special_topic = "!@#$%^&*()_+{}|:<>?~`-=[]\\;',./\n\t héllo wörld 你好 🎉"
    with patch("basic_chains.ChatOpenAI", FakeChatModel):
        chain = create_chain()
        result = chain.invoke({"topic": special_topic})
        assert "Hello from the fake model!" in str(result)


def test_format_response_outputs_consistent_strings():
    """Test that format_response returns consistent string output for model and plain text responses."""
    with patch("basic_chains.ChatOpenAI", FakeChatModel):
        chain = build_chain()
        chain_result = chain.invoke({"topic": "formatting"})
    assert format_response(chain_result) == "Hello from the fake model!"
    assert format_response("Hello from the fake model!") == "Hello from the fake model!"
