import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def generate_text(system_prompt, user_prompt, schema=None):
    api_key = os.getenv("OPENROUTER_API_KEY")
    base_url = os.getenv(
        "OPENROUTER_BASE_URL",
        "https://openrouter.ai/api/v1",
    )
    model = os.getenv("OPENROUTER_MODEL", "openrouter/free")

    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing. Add it to the project .env."
        )

    if not base_url.startswith("https://"):
        raise RuntimeError(
            "OPENROUTER_BASE_URL must be a plain HTTPS URL, "
            "without Markdown brackets or parentheses."
        )

    instructions = system_prompt

    if schema is not None:
        instructions += (
            "\n\nReturn exactly one valid JSON object matching "
            "the following JSON Schema. Do not include Markdown "
            "fences or text outside the JSON object.\n"
            + json.dumps(schema)
        )

    try:
        with OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=180.0,
            max_retries=0,
        ) as client:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": instructions,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                max_tokens=4096,
            )

    except AuthenticationError as exc:
        raise RuntimeError(
            "OpenRouter authentication failed. Check that .env "
            "contains an OpenRouter key, not an OpenCode key."
        ) from exc

    except RateLimitError as exc:
        raise RuntimeError(
            "OpenRouter returned a rate-limit/quota error. "
            "Check your account limits and model availability. "
            "Avoid repeatedly retrying. "
            f"Provider details: {exc}"
        ) from exc

    except APITimeoutError as exc:
        raise RuntimeError(
            "The OpenRouter request timed out. "
            "The selected model may be busy."
        ) from exc

    except APIConnectionError as exc:
        raise RuntimeError(
            "Could not connect to OpenRouter. "
            "Check your internet connection and base URL."
        ) from exc

    except APIStatusError as exc:
        raise RuntimeError(
            f"OpenRouter returned HTTP {exc.status_code}. "
            "Check model ID, account access, and available credits. "
            f"Provider details: {exc}"
        ) from exc

    if not response.choices:
        raise RuntimeError("OpenRouter returned no completion choices.")

    choice = response.choices[0]

    if choice.finish_reason == "length":
        raise RuntimeError(
            "The model response was truncated. "
            "No scenario will be executed."
        )

    content = choice.message.content

    if not content or not content.strip():
        raise RuntimeError(
            "The model returned no usable text response."
        )

    print(f"[GenAI] Response model: {response.model}")

    content = content.strip()

    if schema is not None:
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "The model returned invalid JSON. "
                "No scenario will be executed."
            ) from exc

        if not isinstance(parsed, dict):
            raise RuntimeError(
                "Expected one JSON object describing the scenario."
            )

        return json.dumps(parsed, allow_nan=False)

    return content
