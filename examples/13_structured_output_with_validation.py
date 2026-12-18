"""
Example: Structured Output with Validation
==========================================

This example demonstrates how to use `with_structured_output` with a Pydantic model
that includes field validators. We'll define a `Person` model with validation rules,
then ask a chat model to extract structured data from a text description.

The example is provider-agnostic: we use `init_chat_model` to create a chat model
based on environment variables (e.g., `OPENAI_API_KEY`, `MODEL_NAME`).

The example also shows fallback handling: if the model returns invalid structured
output, the error is reported clearly and a corrective retry is attempted. If the
retry also fails, a default `Person` instance is returned as a fallback.
"""

from typing import List, Optional

from langchain.chat_models import init_chat_model
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, EmailStr, Field, ValidationError, field_validator


# -----------------------------------------------------------------------------
# Pydantic model with validators
# -----------------------------------------------------------------------------
class Person(BaseModel):
    """A person with validated fields."""

    name: str = Field(description="Full name of the person")
    age: int = Field(description="Age in years")
    email: EmailStr = Field(description="Email address")
    tags: List[str] = Field(default_factory=list, description="Optional tags")

    @field_validator("age")
    def age_must_be_positive(cls, v: int) -> int:
        if v < 0:
            raise ValueError("Age must be a positive integer")
        return v

    @field_validator("name")
    def name_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Name cannot be empty")
        return v


class Product(BaseModel):
    """A product with validated fields."""

    name: str = Field(description="Product name")
    price: float = Field(description="Price in USD")
    rating: float = Field(description="Average rating from 0 to 5")

    @field_validator("price")
    def price_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Price must be a positive number")
        return v

    @field_validator("rating")
    def rating_must_be_in_range(cls, v: float) -> float:
        if v < 0 or v > 5:
            raise ValueError("Rating must be between 0 and 5")
        return v


# -----------------------------------------------------------------------------
# Helper for structured output with fallback
# -----------------------------------------------------------------------------
def extract_person_with_fallback(text: str, model) -> Person:
    """
    Extract a Person from text using structured output.

    If validation fails, the error is printed with field-level detail, a
    corrective retry is attempted, and finally a default Person is returned
    if the retry also fails.
    """
    structured_model = model.with_structured_output(Person)

    try:
        return structured_model.invoke(text)
    except (OutputParserException, ValidationError) as exc:
        print("\n[Structured output validation failed]")
        print("The model returned data that did not pass validation.")

        # Extract field-level errors from the exception, if available.
        if isinstance(exc, ValidationError):
            errors = exc.errors()
        elif isinstance(getattr(exc, "cause", None), ValidationError):
            errors = exc.cause.errors()
        else:
            errors = [{"loc": ("output",), "msg": str(exc)}]

        for error in errors:
            loc = ".".join(str(part) for part in error["loc"])
            print(f"  - {loc}: {error['msg']}")

        print("Retrying with corrective feedback...")
        feedback = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in errors
        )
        corrective_prompt = (
            "Extract the person information from the text below. "
            "The previous response failed validation with these errors: "
            f"{feedback}. "
            "Please provide a corrected JSON object that satisfies all constraints. "
            f"Text: {text}"
        )

        try:
            return structured_model.invoke(corrective_prompt)
        except (OutputParserException, ValidationError) as retry_exc:
            print("Fallback retry also failed. Returning a default Person.")
            print(f"Error: {retry_exc}")
            return Person(
                name="Unknown",
                age=1,
                email="unknown@example.com",
                tags=["fallback"],
            )


# -----------------------------------------------------------------------------
# Main function demonstrating structured output with validation
# -----------------------------------------------------------------------------
def run_example() -> None:
    """Run the structured output example with validation."""
    # Initialize the chat model (provider and model are set via environment)
    model = init_chat_model()

    # Input text to extract from
    text = (
        "John Doe is a 30-year-old software engineer. "
        "His email is john.doe@example.com. "
        "He is interested in AI and Python."
    )

    # Extract a validated Person instance, with fallback handling
    person = extract_person_with_fallback(text, model)

    # Print the result
    print("Extracted person:")
    print(person)
    print("\nValidated fields:")
    print(f"Name: {person.name}")
    print(f"Age: {person.age}")
    print(f"Email: {person.email}")
    print(f"Tags: {person.tags}")

    # Demonstrate error handling for invalid input
    demonstrate_error_handling()


def demonstrate_error_handling() -> None:
    """Show how Pydantic validation errors are raised and caught."""
    print("\n--- Demonstrating error handling for invalid input ---")

    # Attempt to create a Product with invalid values
    invalid_product_data = {
        "name": "Laptop",
        "price": -100.0,
        "rating": 9.5,
    }

    try:
        Product(**invalid_product_data)
    except ValidationError as exc:
        print("Validation failed for invalid product data:")
        for error in exc.errors():
            loc = ".".join(str(part) for part in error["loc"])
            print(f"  - {loc}: {error['msg']}")
    else:
        print("Unexpectedly, the product was created successfully.")


# -----------------------------------------------------------------------------
# Demo block
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    run_example()
