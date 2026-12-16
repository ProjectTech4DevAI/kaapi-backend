"""Retry policies for synchronous evaluation stages.

Embeddings/judge retry on exceptions. Generation retries per chunk in waves
(`RETRY_WAVE_DELAYS_SECONDS`), since a provider outage outlasts per-row backoff.
"""

import logging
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
