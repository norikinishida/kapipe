import json
from typing import Any

from openai import OpenAI
from openai.types import Batch, FileObject
from openai.types.chat import ChatCompletion

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential
)

from .base import BaseLLM


# OpenAI Batch API limits
OPENAI_BATCH_MAX_REQUESTS: int = 50000
OPENAI_BATCH_MAX_BYTES: int = 200000000


class OpenAILLM(BaseLLM):
    """A class that wraps an OpenAI causal language model (LLM) client for text generation."""
 
    def __init__(
        self,
        model_name: str,
        max_new_tokens: int,
    ) -> None:

        self.provider: str = "openai"

        self.model_name: str = model_name
        self.max_new_tokens: int = max_new_tokens

        self.client: OpenAI = OpenAI()

    def __repr__(self) -> str:
        return (
            f"OpenAILLM("
            f"provider={self.provider}, "
            f"model_name={self.model_name}, "
            f"max_new_tokens={self.max_new_tokens})"
        )

    def generate(
        self,
        prompt: str | dict[str, str],
        temperature: float = 0.0,
    ) -> str:
        """Generate text for the given prompt."""

        # Construct the request body for the OpenAI Chat Completion API
        params: dict[str, object] = self.make_request_body(prompt=prompt, temperature=temperature)

        # Call the generate_with_backoff function to handle retries and backoff
        return generate_with_backoff(
            client=self.client,
            params=params,
        )

    def make_request_body(
        self,
        prompt: str | dict[str, str],
        temperature: float = 0.0,
    ) -> dict[str, object]:
        """Construct the request body for the OpenAI Chat Completion API."""

        # Extract system and user prompts based on the input type
        if isinstance(prompt, str):
            system_prompt: str = "You are a helpful assistant."
            user_prompt: str = prompt
        else:
            system_prompt = prompt["system_prompt"]
            user_prompt = prompt["user_prompt"]

        # Set up the parameters for the OpenAI Chat Completion API call
        params: dict[str, object] = {
            "model": self.model_name,
            "messages": [
                {
                    "role": (
                        "system" if self.model_name.startswith("gpt-4")
                        else "developer"
                    ),
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "seed": 123,
        }

        # Adjust parameters based on the model type
        if self.model_name.startswith("gpt-4"):
            params["max_tokens"] = self.max_new_tokens
            params["temperature"] = temperature
        else:
            params["max_completion_tokens"] = self.max_new_tokens
            # params["reasoning_effort"] = "medium"

        return params

    def submit_batch(
        self,
        prompts: list[str | dict[str, str]],
        temperature: float = 0.0,
    ) -> list[str]:
        """Submit prompts through the Batch API and return the Batch IDs.

        Split prompts into batches containing at most 50,000 requests and
        200 MB of JSONL input. Keep the returned IDs for a later
        fetch_batch() call.
        """

        # Validate that at least one prompt is provided
        if len(prompts) == 0:
            raise ValueError("At least one prompt is required")

        # Construct size-limited groups of JSONL request lines
        request_line_batches: list[list[bytes]] = [[]]
        batch_sizes: list[int] = [0]
        for prompt in prompts:
            # Number request IDs independently within each OpenAI batch
            request_i: int = len(request_line_batches[-1])
            request_body: dict[str, object] = self.make_request_body(
                prompt=prompt,
                temperature=temperature,
            )
            request: dict[str, object] = {
                "custom_id": f"request-{request_i:08d}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": request_body,
            }
            request_line: bytes = (
                json.dumps(request, ensure_ascii=False) + "\n"
            ).encode("utf-8")

            # Validate that the request line does not exceed the maximum allowed size
            if len(request_line) > OPENAI_BATCH_MAX_BYTES:
                raise ValueError("A single batch request exceeds 200 MB")

            # Start a new batch before exceeding either OpenAI limit
            if (
                len(request_line_batches[-1]) == OPENAI_BATCH_MAX_REQUESTS
                or batch_sizes[-1] + len(request_line)
                > OPENAI_BATCH_MAX_BYTES
            ):
                request_line_batches.append([])
                batch_sizes.append(0)

                # Restart custom IDs because each batch is fetched separately
                request["custom_id"] = "request-00000000"
                request_line = (
                    json.dumps(request, ensure_ascii=False) + "\n"
                ).encode("utf-8")

            # Preserve the prompt order within and across batches
            request_line_batches[-1].append(request_line)
            batch_sizes[-1] += len(request_line)

        # Upload and submit every size-limited request file
        batch_ids: list[str] = []
        for request_lines in request_line_batches:
            # Combine the encoded lines without changing their order
            content: bytes = b"".join(request_lines)

            # Upload the request file for Batch API processing
            input_file: FileObject = self.client.files.create(
                file=("requests.jsonl", content, "application/jsonl"),
                purpose="batch",
            )

            # Submit the uploaded requests without waiting for completion
            batch: Batch = self.client.batches.create(
                input_file_id=input_file.id,
                endpoint="/v1/chat/completions",
                completion_window="24h",
            )
            batch_ids.append(batch.id)

        return batch_ids

    def fetch_batch(
        self,
        batch_ids: list[str],
    ) -> list[str]:
        """Fetch generated texts from batches in the original prompt order.

        Fetch batches created by submit_batch(). Raise an error if any batch
        is unfinished or any request failed. Do not wait or resubmit requests.
        """

        # Preserve strict failure handling for existing callers
        results: list[dict[str, Any]] = self.fetch_batch_with_request_errors(batch_ids=batch_ids)
        generated_texts: list[str] = []
        for result in results:
            if result["error"] is not None:
                raise RuntimeError(result["error"])
            generated_texts.append(result["text"])
        return generated_texts

    def fetch_batch_with_request_errors(
        self,
        batch_ids: list[str],
    ) -> list[dict[str, Any]]:
        """Fetch successful texts and request errors in original prompt order.

        Keep failed requests in their original positions. Raise for unfinished
        batches or inconsistent response IDs. Do not wait or resubmit requests.
        """

        # Collect one result for every submitted request across batches
        results: list[dict[str, Any]] = []
        for batch_id in batch_ids:
            # Retrieve the batch status before downloading its output
            batch: Batch = self.client.batches.retrieve(batch_id)

            # Validate the batch status before fetching its responses
            if batch.status != "completed":
                raise RuntimeError(f"Batch {batch_id} has status {batch.status}")
            # Download successful responses and failed request details together
            lines: list[str] = []
            for file_id in (batch.output_file_id, batch.error_file_id):
                if file_id is not None:
                    content: bytes = self.client.files.content(file_id).read()
                    lines.extend(content.decode("utf-8").splitlines())

            # Associate every success or failure with its submitted request ID
            custom_id_to_result: dict[str, dict[str, Any]] = {}
            for line in lines:
                # Parse the JSON line and extract the request ID
                record: dict[str, Any] = json.loads(line)
                custom_id: str = record["custom_id"]

                # Validate the response for the current request ID
                if custom_id in custom_id_to_result:
                    raise RuntimeError(f"Duplicate response ID: {custom_id}")
                result: dict[str, Any] = {
                    "batch_id": batch_id,
                    "custom_id": custom_id,
                    "text": None,
                    "error": None,
                }
                if record["error"] is not None:
                    result["error"] = json.dumps(record["error"], ensure_ascii=False)
                elif record["response"]["status_code"] != 200:
                    result["error"] = json.dumps(record["response"], ensure_ascii=False)
                else:
                    # Preserve empty or refused completions as explicit failures
                    choices: list[dict[str, Any]] = record["response"]["body"]["choices"]
                    if choices and isinstance(choices[0]["message"]["content"], str):
                        result["text"] = choices[0]["message"]["content"]
                    else:
                        result["error"] = "OpenAI response did not contain text output"
                custom_id_to_result[custom_id] = result

            # Generate the expected request IDs for the current batch
            expected_ids: list[str] = [
                f"request-{request_i:08d}"
                for request_i in range(batch.request_counts.total)
            ]

            # Validate that every expected request has one response
            if set(custom_id_to_result) != set(expected_ids):
                raise RuntimeError(
                    "Response IDs do not match the submitted requests"
                )

            # Restore input order within the current batch
            for custom_id in expected_ids:
                results.append(custom_id_to_result[custom_id])

        return results


@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def generate_with_backoff(
    client: OpenAI,
    params: dict[str, object],
) -> str:
    """Submit the request and extract generated text with retries and backoff."""

    # Send the request to the OpenAI Chat Completion API and get the response
    response: ChatCompletion = client.chat.completions.create(**params)

    # Extract the generated text from the first completion
    generated_text: str | None = response.choices[0].message.content

    # Validate the generated text
    if generated_text is None:
        raise RuntimeError("OpenAI response did not contain text output.")

    return generated_text
