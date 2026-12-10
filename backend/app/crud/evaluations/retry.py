"""Retry policies for synchronous evaluation stages.

Embeddings/judge retry on exceptions. Generation retries per chunk in waves
(`RETRY_WAVE_DELAYS_SECONDS`), since a provider outage outlasts per-row backoff.
"""

import logging
import re
from collections.abc import Callable
from typing import ParamSpec, TypeVar

import openai
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

RETRY_MAX_ATTEMPTS = 3
RETRY_BASE_DELAY_SECONDS = 1.0
RETRY_MAX_DELAY_SECONDS = 30.0

# Waits before each re-run of a chunk's retryable failed rows; 8 min total.
RETRY_WAVE_DELAYS_SECONDS: tuple[int, ...] = (60, 120, 300)

# 4xx codes that are temporary: timeout, conflict, rate limit.
TRANSIENT_CLIENT_ERROR_CODES = frozenset({408, 409, 429})
PROVIDER_STATUS_CODE_PATTERN = re.compile(r"\(code: (\d{3})")

RETRYABLE_OPENAI_ERRORS: tuple[type[Exception], ...] = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)

P = ParamSpec("P")
R = TypeVar("R")


def retry_openai_call(
    logger: logging.Logger,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Tenacity decorator retrying transient OpenAI errors with jittered backoff.

    `reraise=True` so call-site handlers see the original `OpenAIError` rather
    than tenacity's `RetryError`.
    """
    return retry(
        retry=retry_if_exception_type(RETRYABLE_OPENAI_ERRORS),
        wait=wait_random_exponential(
            multiplier=RETRY_BASE_DELAY_SECONDS, max=RETRY_MAX_DELAY_SECONDS
        ),
        stop=stop_after_attempt(RETRY_MAX_ATTEMPTS),
        before_sleep=before_sleep_log(logger, logging.INFO),
        reraise=True,
    )


def is_permanent_provider_error(error: str) -> bool:
    """True when the provider error text has a 4xx code that a retry cannot fix.

    Providers report errors as text only, so the status code is read from the
    `(code: NNN` prefix; an unmatched format stays retryable.
    """
    match = PROVIDER_STATUS_CODE_PATTERN.search(error)
    if match is None:
        return False
    code = int(match.group(1))
    return 400 <= code < 500 and code not in TRANSIENT_CLIENT_ERROR_CODES
