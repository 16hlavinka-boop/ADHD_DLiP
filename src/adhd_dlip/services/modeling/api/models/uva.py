"""Isolated fold requests with named images through the UvA AI proxy."""

import base64
import json
import random
import re
import time
from collections.abc import Callable
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from adhd_dlip.services.modeling.api.config import APIConfig
from adhd_dlip.services.modeling.api.inputs import APIFold

API_PROTOCOL = "uva-image-chat-v2"  # v2 shows every participant twice
IMAGES_PER_MESSAGE = 10  # UvA refuses more
NETWORK_TIMEOUT = 300
RETRY_DELAYS = (2, 4, 8)
RETRYABLE_ERRORS = {408, 500, 502, 503, 504}


def _post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=NETWORK_TIMEOUT) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError("The UvA proxy returned an invalid response.")
    return result


def fold_messages(fold: APIFold, prompt: str) -> list[list[dict[str, Any]]]:
    """Message contents of one chat: references first, then the held-out images.

    Each image directly follows its name, because the model never sees filenames.
    Only the last message asks for the answer.
    """
    images = fold.named_images
    split = len(fold.references)
    batches = [
        group[start : start + IMAGES_PER_MESSAGE]
        for group in (images[:split], images[split:])
        for start in range(0, len(group), IMAGES_PER_MESSAGE)
    ]
    messages = []
    for number, batch in enumerate(batches, start=1):
        heading = f"IMAGES, MESSAGE {number} OF {len(batches)}"
        texts = [f"{prompt}\n\n{heading}" if number == 1 else heading]
        content: list[dict[str, Any]] = []
        for name, image, label in batch:
            texts.append(
                f"ASSESSMENT {name}.png: participant_id = {name}; label withheld."
                if label is None
                else f"REFERENCE {name}.png: research group = {label} "
                "(ADHD=1, non-ADHD=0)."
            )
            png = base64.b64encode(image.png).decode()
            content += [
                {"type": "text", "text": "\n".join(texts)},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{png}"},
                },
            ]
            texts = []
        content.append(
            {
                "type": "text",
                "text": "All images are attached. Return the JSON object now."
                if number == len(batches)
                else "More images follow in the next message. Reply only with: READY",
            }
        )
        messages.append(content)
    return messages


def generate_response(
    fold: APIFold,
    config: APIConfig,
    *,
    on_status: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Show every named image in one chat, then classify; labels stay training-only.

    A fresh conversation per attempt prevents context crossing folds or retries.
    The proxy manages the UvA session; this client never receives its credentials.
    """

    def report(message: str) -> None:
        if on_status is not None:
            on_status(message)

    messages = fold_messages(fold, config.prompt)
    retries = len(RETRY_DELAYS)
    for attempt in range(retries + 1):
        thread = uuid4().hex
        prefix = f"Attempt {attempt + 1}/{retries + 1}"
        try:
            for number, content in enumerate(messages, start=1):
                report(
                    f"{prefix}: message {number}/{len(messages)} sent; waiting for "
                    f"the reply (up to {NETWORK_TIMEOUT} s)…"
                )
                result = _post(
                    f"{config.proxy_url}/v1/chat/completions",
                    {
                        "model": config.model,
                        "messages": [{"role": "user", "content": content}],
                        "thread_id": thread,
                        "new_thread": number == 1,
                        "stream": False,
                    },
                )
                images = sum(part["type"] == "image_url" for part in content)
                if result.get("images_sent") != images:
                    raise ValueError(
                        "This UvA proxy does not show images to the model. "
                        "Update and restart the proxy."
                    )
            response_text(result)
            if result.get("model") != config.model:
                raise ValueError(
                    "The UvA proxy returned a different model. Use its full model ID "
                    "from /v1/models; no model fallback is accepted."
                )
            return {**result, "proxy_thread_id": thread}
        except HTTPError as error:
            code = error.code
            # The proxy wraps upstream authentication/quota errors in HTTP 502.
            # Inspect only that documented prefix; never expose response bodies.
            try:
                detail = json.load(error).get("detail", "")
                match = re.match(r"UvA (?:API|upload) error (\d{3}):", str(detail))
                if match is not None:
                    code = int(match[1])
            except (ValueError, AttributeError):
                pass
            finally:
                error.close()
            if code == 429:
                raise ValueError(
                    "UvA rate or quota limit reached; try again later."
                ) from None
            if code not in RETRYABLE_ERRORS:
                raise ValueError(
                    f"UvA request failed (HTTP {code}). Check the proxy session "
                    "and access to the selected model."
                ) from None
            failure = f"UvA HTTP {code}"
        except TimeoutError:
            failure = "UvA proxy request timed out"
        except URLError as error:
            if not isinstance(error.reason, TimeoutError):
                raise ValueError(
                    "Cannot reach the UvA proxy. Start it and check the proxy URL."
                ) from None
            failure = "UvA proxy request timed out"
        if attempt == retries:
            raise ValueError(
                f"{failure} after {attempt + 1} attempts. "
                "Try again later; completed fold responses remain saved."
            ) from None
        delay = RETRY_DELAYS[attempt] + random.randint(0, 2)
        for remaining in range(delay, 0, -1):
            report(f"{failure}; retry {attempt + 1}/{retries} in {remaining}s…")
            time.sleep(1)
    raise AssertionError("Unreachable retry state.")


def response_text(response: dict[str, Any]) -> str:
    """Read the single visible assistant response from Chat Completions."""
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Invalid UvA proxy response: expected one completion choice.")
    choice = choices[0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise ValueError("Invalid UvA proxy completion choice.")
    message = choice["message"]
    if message.get("role") != "assistant" or not isinstance(
        message.get("content"), str
    ):
        raise ValueError("Invalid UvA proxy assistant text.")
    return str(message["content"])
