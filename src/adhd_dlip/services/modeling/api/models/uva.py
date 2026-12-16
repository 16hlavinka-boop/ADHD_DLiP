"""Named image uploads and isolated fold requests through the UvA AI proxy."""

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

API_PROTOCOL = "uva-upload-chat-v1"
NETWORK_TIMEOUT = 120
RETRY_DELAYS = (2, 4, 8)
RETRYABLE_ERRORS = {408, 500, 502, 503, 504}


def _post(url: str, data: bytes, content_type: str) -> dict[str, Any]:
    request = Request(
        url,
        data=data,
        headers={"Content-Type": content_type},
        method="POST",
    )
    with urlopen(request, timeout=NETWORK_TIMEOUT) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError("The UvA proxy returned an invalid response.")
    return result


def _upload(config: APIConfig, thread: str, name: str, png: bytes) -> None:
    boundary = uuid4().hex
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="{name}.png"\r\nContent-Type: image/png\r\n\r\n'
        ).encode()
        + png
        + f"\r\n--{boundary}--\r\n".encode()
    )
    result = _post(
        f"{config.proxy_url}/upload?chat_thread_id={thread}",
        body,
        f"multipart/form-data; boundary={boundary}",
    )
    events = result.get("uva_response")
    if (
        result.get("thread_id") != thread
        or result.get("filename") != f"{name}.png"
        or result.get("size") != len(png)
        or not isinstance(events, list)
        or not events
        or any(
            isinstance(event, dict)
            and (
                event.get("error")
                or event.get("type") == "error"
                or event.get("status") in ("error", "failed")
            )
            for event in events
        )
    ):
        raise ValueError(f"The UvA proxy did not confirm upload of {name}.png.")


def generate_response(
    fold: APIFold,
    config: APIConfig,
    *,
    on_status: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Upload every named image before classifying; labels stay training-only.

    A fresh conversation per attempt prevents context crossing folds or retries.
    The proxy manages the UvA session; this client never receives its credentials.
    """

    def report(message: str) -> None:
        if on_status is not None:
            on_status(message)

    descriptions = [config.prompt, "ATTACHED PNG FILES"]
    for name, _, label in fold.named_images:
        descriptions.append(
            f"ASSESSMENT {name}.png: participant_id = {name}; label withheld."
            if label is None
            else f"REFERENCE {name}.png: research group = {label} (ADHD=1, non-ADHD=0)."
        )
    retries = len(RETRY_DELAYS)
    for attempt in range(retries + 1):
        thread = uuid4().hex
        prefix = f"Attempt {attempt + 1}/{retries + 1}"
        try:
            images = fold.named_images
            for index, (name, image, _) in enumerate(images, start=1):
                report(f"{prefix}: uploading {name}.png ({index}/{len(images)})…")
                _upload(config, thread, name, image.png)
            report(
                f"Waiting for UvA proxy ({prefix.lower()}; "
                f"network timeout {NETWORK_TIMEOUT}s)…"
            )
            result = _post(
                f"{config.proxy_url}/v1/chat/completions",
                json.dumps(
                    {
                        "model": config.model,
                        "messages": [
                            {"role": "user", "content": "\n".join(descriptions)}
                        ],
                        "thread_id": thread,
                        "stream": False,
                    }
                ).encode(),
                "application/json",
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
