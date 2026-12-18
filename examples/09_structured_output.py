"""Example of structured output with a TypedDict response schema, Pydantic validation, and retry handling for malformed responses.

This example demonstrates how to:
- Define a TypedDict response schema with field descriptions and examples.
- Validate and clean the model output using a Pydantic model.
- Retry the language model call when validation fails, up to a configurable number of attempts.

The script prompts a chat model to generate a joke about a given topic, then validates and pretty-prints the structured response.

Output parsing steps:
1. The model returns a dictionary matching the TypedDict schema.
2. ``validate_and_pretty_print`` validates the dictionary via ``parse_structured_response`` and prints it as indented JSON.
3. If validation fails, ``retry_on_validation_error`` retries the model call until a valid response is produced or the retry limit is reached.
"""
from typing import Annotated, Literal, TypedDict
import json
import time
from pydantic import BaseModel, Field, ValidationError, field_validator, ConfigDict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


class Joke(TypedDict):
    """Joke structure with field descriptions and examples."""
    setup: Annotated[str, Field(description="The setup of the joke", examples=["Why do programmers prefer dark mode?"])]
    punchline: Annotated[str, Field(description="The punchline of the joke", examples=["Because light attracts bugs."])]
    rating: Annotated[Literal["funny", "not funny"], Field(description="How funny the joke is", examples=["funny"])]


class JokeValidator(BaseModel):
    """Validate and clean a joke response from the model.

    The validator ensures that the setup and punchline are non-empty and meet
    minimum length requirements, and that the rating is one of the allowed
    literal values. It also strips surrounding whitespace from text fields.

    Usage:
        validated = JokeValidator.model_validate(response)
        cleaned = validated.model_dump()
    """
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "setup": "Why do programmers prefer dark mode?",
                    "punchline": "Because light attracts bugs.",
                    "rating": "funny",
                }
            ]
        }
    )

    setup: str = Field(
        description="The setup of the joke, a short question or statement that sets up the punchline.",
        examples=["Why do programmers prefer dark mode?"],
    )
    punchline: str = Field(
        description="The punchline of the joke, the humorous conclusion that delivers the comedy.",
        examples=["Because light attracts bugs."],
    )
    rating: Literal["funny", "not funny"] = Field(
        description="How funny the joke is, either 'funny' or 'not funny'.",
        examples=["funny"],
    )

    @field_validator("setup", "punchline")
    @classmethod
    def check_non_empty(cls, v: str) -> str:
        """Ensure the field is not empty or whitespace-only."""
        if not v or not v.strip():
            raise ValueError("Field must not be empty")
        return v.strip()

    @field_validator("setup")
    @classmethod
    def check_setup_length(cls, v: str) -> str:
        """Ensure the setup has a reasonable length."""
        if len(v) < 3:
            raise ValueError("Setup must be at least 3 characters long")
        return v

    @field_validator("punchline")
    @classmethod
    def check_punchline_length(cls, v: str) -> str:
        """Ensure the punchline has a reasonable length."""
        if len(v) < 2:
            raise ValueError("Punchline must be at least 2 characters long")
        return v


def parse_structured_response(response: dict | str) -> dict:
    """Extract and validate a model response against the joke schema.

    The helper accepts either a dictionary (as produced by
    ``with_structured_output``) or a JSON string. It validates the response
    against :class:`JokeValidator` and returns a plain dictionary with the
    validated fields.

    Args:
        response: Raw model output, either a dict or a JSON string.

    Returns:
        A dictionary containing ``setup``, ``punchline``, and ``rating``.

    Raises:
        ValidationError: If the response does not conform to the schema.
        json.JSONDecodeError: If a string response is not valid JSON.
    """
    if isinstance(response, str):
        response = json.loads(response)
    validated = JokeValidator.model_validate(response)
    return validated.model_dump()


def validate_and_pretty_print(response: dict | str) -> dict:
    """Validate a structured response and print it as indented JSON.

    The helper wraps :func:`parse_structured_response` and prints the validated
    dictionary using :func:`json.dumps` with an indent of two spaces, making the
    output easier to inspect in a terminal.

    Args:
        response: Raw model output, either a dict or a JSON string.

    Returns:
        The validated dictionary that was printed.

    Raises:
        ValidationError: If the response does not conform to the schema.
        json.JSONDecodeError: If a string response is not valid JSON.
    """
    validated = parse_structured_response(response)
    print(json.dumps(validated, indent=2, ensure_ascii=False))
    return validated


def retry_on_validation_error(producer, validator, max_retries: int = 3, delay: float = 1.0) -> dict:
    """Call a producer and validate its output, retrying on schema validation failure.

    The helper invokes the ``producer`` callable, passes its result to the
    ``validator`` callable, and returns the validated output. If the validator
    raises a :class:`ValidationError`, the producer is called again after a short
    delay, up to ``max_retries`` attempts.

    Args:
        producer: A zero-argument callable that returns raw model output.
        validator: A callable that validates the output and returns a dict.
        max_retries: Maximum number of attempts before raising.
        delay: Seconds to wait between retries.

    Returns:
        The validated output dictionary.

    Raises:
        ValidationError: If the output remains invalid after all retries.
    """
    for attempt in range(max_retries):
        try:
            return validator(producer())
        except ValidationError as e:
            if attempt == max_retries - 1:
                raise
            print(f"Validation error on attempt {attempt + 1}: {e}. Retrying...")
            time.sleep(delay)
    raise RuntimeError("Unexpected retry loop exit")


def generate_joke(chain, topic: str, max_retries: int = 3) -> dict:
    """Invoke the chain and validate the response, retrying on malformed output.

    Args:
        chain: The composed prompt and model chain.
        topic: The joke topic.
        max_retries: Maximum number of attempts before raising.

    Returns:
        A validated joke dictionary.

    Raises:
        ValidationError: If the response remains invalid after all retries.
    """
    return retry_on_validation_error(
        lambda: chain.invoke({"topic": topic}),
        validate_and_pretty_print,
        max_retries=max_retries,
    )


def main() -> None:
    llm = ChatOpenAI(model="gpt-4o-mini")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a comedian. Output only JSON."),
            ("human", "Tell me a joke about {topic}"),
        ]
    )
    # The TypedDict defines the JSON schema for the LLM response.
    # The retry_on_validation_error helper validates the returned dictionary,
    # pretty-prints it, and retries on failure.
    chain = prompt | llm.with_structured_output(Joke)
    try:
        generate_joke(chain, "programmers")
    except ValidationError as e:
        print("Validation error after retries:", e)


if __name__ == "__main__":
    main()
