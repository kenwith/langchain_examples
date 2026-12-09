"""Example of structured output with a TypedDict response schema, Pydantic validation, and retry handling for malformed responses.

This example demonstrates how to:
- Define a TypedDict response schema with field descriptions and examples.
- Validate and clean the model output using a Pydantic model.
- Retry the language model call when validation fails, up to a configurable number of attempts.

The script prompts a chat model to generate a joke about a given topic, then validates the structured response before printing it.
"""
from typing import Annotated, Literal, TypedDict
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
    """Pydantic model used to validate and clean a Joke response."""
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
        description="The setup of the joke",
        examples=["Why do programmers prefer dark mode?"],
    )
    punchline: str = Field(
        description="The punchline of the joke",
        examples=["Because light attracts bugs."],
    )
    rating: Literal["funny", "not funny"] = Field(
        description="How funny the joke is",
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


def parse_response(response: dict) -> dict:
    """Validate the model output and return a cleaned dictionary."""
    validated = JokeValidator.model_validate(response)
    return validated.model_dump()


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
    for attempt in range(max_retries):
        try:
            result = chain.invoke({"topic": topic})
            return parse_response(result)
        except ValidationError as e:
            if attempt == max_retries - 1:
                raise
            print(f"Validation error on attempt {attempt + 1}: {e}. Retrying...")
            time.sleep(1)
    raise RuntimeError("Unexpected retry loop exit")


def main() -> None:
    llm = ChatOpenAI(model="gpt-4o-mini")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a comedian. Output only JSON."),
            ("human", "Tell me a joke about {topic}"),
        ]
    )
    # The TypedDict defines the JSON schema for the LLM response.
    # The generate_joke helper validates the returned dictionary and retries on failure.
    chain = prompt | llm.with_structured_output(Joke)
    try:
        parsed_result = generate_joke(chain, "programmers")
        print(parsed_result)
    except ValidationError as e:
        print("Validation error after retries:", e)


if __name__ == "__main__":
    main()
