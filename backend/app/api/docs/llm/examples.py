"""Request-body and response examples for the LLM routes.


"""

from app.api.openapi_docs import Examples, ResponseDoc, ref

LLM_CALL_EXAMPLES: Examples = {
    "stored_config": (
        "Call with a stored config",
        {
            "query": {
                "input": "What are the early signs of dehydration in children?",
                "conversation": {"auto_create": True},
            },
            "config": {
                "id": "3f2b8c1e-7d4a-4b6e-9c2f-1a5d8e7b9c40",
                "version": 1,
            },
            "callback_url": "https://example.com/webhooks/llm-call",
            "request_metadata": {"request_id": "req-20261116-0001"},
        },
    ),
    "inline_config": (
        "Call with an inline config blob",
        {
            "query": {
                "input": "Summarise the benefits of handwashing in two sentences."
            },
            "config": {
                "blob": {
                    "completion": {
                        "provider": "openai",
                        "type": "text",
                        "params": {
                            "model": "gpt-4o-mini",
                            "instructions": "You are a concise public-health assistant.",
                            "temperature": 0.2,
                        },
                    },
                    "input_guardrails": [{"type": "pii_remover", "on_fail": "fix"}],
                }
            },
            "callback_url": "https://example.com/webhooks/llm-call",
        },
    ),
    "text_to_speech": (
        "Speak text with Sarvam (voice omitted: provider default speaker)",
        {
            "query": {"input": "Your appointment is confirmed for Monday at 10 AM."},
            "config": {
                "blob": {
                    "completion": {
                        "provider": "sarvamai",
                        "type": "tts",
                        "params": {
                            "model": "bulbul:v3",
                            "language": "hi-IN",
                            "response_format": "mp3",
                        },
                    }
                }
            },
            "callback_url": "https://example.com/webhooks/llm-call",
        },
    ),
    "image_question": (
        "Ask a question about a photo (text and image input)",
        {
            "query": {
                "input": [
                    {
                        "type": "text",
                        "content": {
                            "format": "text",
                            "value": "How many students are in this photo?",
                        },
                    },
                    {
                        "type": "image",
                        "content": {
                            "format": "url",
                            "value": "https://example.com/media/classroom-photo.jpg",
                            "mime_type": "image/jpeg",
                        },
                    },
                ]
            },
            "config": {
                "blob": {
                    "completion": {
                        "provider": "openai",
                        "type": "text",
                        "params": {
                            "model": "gpt-4o-mini",
                            "instructions": "Answer in one short sentence.",
                        },
                    }
                }
            },
            "callback_url": "https://example.com/webhooks/llm-call",
        },
    ),
}

LLM_CHAIN_EXAMPLES: Examples = {
    "answer_then_translate": (
        "Answer with a stored config, then translate",
        {
            "query": {
                "input": "My child has had a fever for three days, what should I do?"
            },
            "blocks": [
                {
                    "config": {
                        "id": "3f2b8c1e-7d4a-4b6e-9c2f-1a5d8e7b9c40",
                        "version": 1,
                    },
                    "intermediate_callback": True,
                    "conversation": {"auto_create": True},
                },
                {
                    "config": {
                        "blob": {
                            "completion": {
                                "provider": "openai",
                                "type": "text",
                                "params": {
                                    "model": "gpt-4o-mini",
                                    "instructions": "Translate the text into simple Hindi.",
                                },
                            },
                            "prompt_template": {
                                "template": "Translate this answer: {{input}}"
                            },
                        }
                    }
                },
            ],
            "callback_url": "https://example.com/webhooks/llm-chain",
            "request_metadata": {"request_id": "chain-20261116-0001"},
        },
    ),
    "describe_photo_then_caption": (
        "Describe a photo, then turn the description into a Hindi caption",
        {
            "query": {
                "input": {
                    "type": "image",
                    "content": {
                        "format": "url",
                        "value": "https://example.com/media/classroom-photo.jpg",
                        "mime_type": "image/jpeg",
                    },
                }
            },
            "blocks": [
                {
                    "config": {
                        "blob": {
                            "completion": {
                                "provider": "openai",
                                "type": "text",
                                "params": {
                                    "model": "gpt-4o-mini",
                                    "instructions": "Describe the classroom activity in this photo in two sentences.",
                                },
                            }
                        }
                    }
                },
                {
                    "config": {
                        "blob": {
                            "completion": {
                                "provider": "openai",
                                "type": "text",
                                "params": {
                                    "model": "gpt-4o-mini",
                                    "instructions": "Rewrite the text as a one-line Hindi caption.",
                                },
                            }
                        }
                    }
                },
            ],
            "callback_url": "https://example.com/webhooks/llm-chain",
        },
    ),
    "reply_in_hindi_then_speak": (
        "Answer in Hindi with a stored config, then speak it",
        {
            "query": {"input": "What should I feed my baby at six months?"},
            "blocks": [
                {
                    "config": {
                        "id": "3f2b8c1e-7d4a-4b6e-9c2f-1a5d8e7b9c40",
                        "version": 1,
                    },
                    "intermediate_callback": True,
                    "reply_language": "hi-IN",
                },
                {
                    "config": {
                        "blob": {
                            "completion": {
                                "provider": "sarvamai",
                                "type": "tts",
                                "params": {"model": "bulbul:v3", "voice": "shubh"},
                            }
                        }
                    },
                    "reply_language": "hi-IN",
                },
            ],
            "callback_url": "https://example.com/webhooks/llm-chain",
        },
    ),
}

SPEECH_TO_SPEECH_EXAMPLES: Examples = {
    "voice_note": (
        "Answer a Hindi voice note from a knowledge base",
        {
            "query": {
                "input": {
                    "type": "audio",
                    "content": {
                        "format": "url",
                        "value": "https://example.com/media/voice-note.ogg",
                        "mime_type": "audio/ogg",
                    },
                }
            },
            "config": {
                "stt": {
                    "provider": "sarvamai",
                    "params": {"model": "saaras:v3", "input_language": "hi-IN"},
                },
                "llm": {
                    "provider": "openai",
                    "params": {
                        "model": "gpt-4o-mini",
                        "instructions": "Answer briefly using only the knowledge base.",
                        "knowledge_base_ids": ["vs_abc123"],
                    },
                },
                "tts": {
                    "provider": "sarvamai",
                    "params": {"model": "bulbul:v3", "voice": "shubh"},
                },
            },
            "callback_url": "https://example.com/webhooks/sts",
            "request_metadata": {"session_id": "wa-session-42"},
        },
    ),
    "continue_conversation": (
        "Continue an OpenAI conversation with stored STT/TTS configs",
        {
            "query": {
                "input": {
                    "type": "audio",
                    "content": {
                        "format": "url",
                        "value": "https://example.com/media/follow-up.ogg",
                        "mime_type": "audio/ogg",
                    },
                }
            },
            "config": {
                "stt": {"id": "8d1e4f2a-3b5c-4d6e-9f70-1a2b3c4d5e6f", "version": 2},
                "llm": {
                    "provider": "openai",
                    "params": {"model": "gpt-5.4"},
                    "conversation": {"id": "conv_6b0512565bdc8195"},
                },
                "tts": {"id": "9e2f5a3b-4c6d-4e7f-8a91-2b3c4d5e6f70", "version": 1},
            },
            "callback_url": "https://example.com/webhooks/sts",
        },
    ),
    "reply_in_hindi": (
        "Reply in Hindi whatever language the voice note is in",
        {
            "query": {
                "input": {
                    "type": "audio",
                    "content": {
                        "format": "url",
                        "value": "https://example.com/media/voice-note.ogg",
                        "mime_type": "audio/ogg",
                    },
                }
            },
            "config": {
                "stt": {
                    "provider": "sarvamai",
                    "params": {
                        "model": "saaras:v3",
                        "input_language": "auto",
                        "output_language": "hi-IN",
                    },
                },
                "llm": {
                    "provider": "openai",
                    "params": {
                        "model": "gpt-4o-mini",
                        "instructions": "Answer briefly and helpfully.",
                    },
                },
                "tts": {
                    "provider": "sarvamai",
                    "params": {"model": "bulbul:v3", "voice": "shubh"},
                },
            },
            "callback_url": "https://example.com/webhooks/sts",
        },
    ),
}

_DECISION_CONFIG_ID = "5a7c9e1b-2d4f-4a6b-8c0e-3f5a7b9c1d2e"
_DECISION_JOB_ID = "7c1e3a5b-9d2f-4b6a-8e0c-1f3a5b7d9e2c"
_DECISION_PHOTO_URL = "https://example.com/media/classroom-photo.jpg"

DECISION_CALL_EXAMPLES: Examples = {
    "stored_config_image_url": (
        "Classify a photo by URL with a stored DECISION config",
        {
            "query": {
                "input": {
                    "type": "image",
                    "content": {
                        "format": "url",
                        "value": _DECISION_PHOTO_URL,
                        "mime_type": "image/jpeg",
                    },
                }
            },
            "config": {"id": _DECISION_CONFIG_ID, "version": 1},
            "callback_url": "https://example.com/webhooks/decision",
            "request_metadata": {"photo_id": "school-42-photo-7"},
        },
    ),
    "inline_noul_base64": (
        "Two-label (noul) question on a base64 photo with an inline config blob",
        {
            "query": {
                "input": {
                    "type": "image",
                    "content": {
                        "format": "base64",
                        "value": "/9j/4AAQSkZJRgABAQAAAQABAAD...",
                        "mime_type": "image/jpeg",
                    },
                }
            },
            "config": {
                "blob": {
                    "completion": {
                        "provider": "google-aistudio",
                        "type": "decision",
                        "params": {
                            "model": "gemini-decision-1",
                            "decision_type": "noul",
                            "instructions": "Is this class held indoors or outdoors?",
                            "choices": {
                                "indoor": "The class is inside a room or building.",
                                "outdoor": "The class is in an open space outside.",
                            },
                        },
                    }
                }
            },
            "callback_url": "https://example.com/webhooks/decision",
        },
    ),
    "text_and_image": (
        "Classify a photo together with its caption",
        {
            "query": {
                "input": [
                    {
                        "type": "text",
                        "content": {
                            "format": "text",
                            "value": "Science class, Grade 6",
                        },
                    },
                    {
                        "type": "image",
                        "content": {
                            "format": "url",
                            "value": _DECISION_PHOTO_URL,
                            "mime_type": "image/jpeg",
                        },
                    },
                ]
            },
            "config": {"id": _DECISION_CONFIG_ID, "version": 1},
            "callback_url": "https://example.com/webhooks/decision",
        },
    ),
}


def _api_success(data: object, metadata: object = None) -> dict[str, object]:
    return {"success": True, "data": data, "error": None, "metadata": metadata}


def _api_failure(error: str) -> dict[str, object]:
    return {
        "success": False,
        "data": None,
        "error": error,
        "errors": None,
        "metadata": None,
    }


_JOB_NOT_FOUND = ResponseDoc(
    "No Decision job with this id in your project. Also returned for a job of "
    "another type, such as an /llm/call job.",
    _api_failure("Job not found"),
)

DECISION_CALL_RESPONSES = {
    200: ResponseDoc(
        "Job created; the result is delivered to `callback_url` or polled with "
        "`GET /decisions/call/{job_id}`.",
        _api_success(
            {
                "job_id": _DECISION_JOB_ID,
                "status": "PENDING",
                "message": "Your decision is being generated and will be delivered via callback.",
                "job_inserted_at": "2026-11-30T10:15:00.000000",
                "job_updated_at": "2026-11-30T10:15:00.000000",
            }
        ),
        ref("APIResponse_LLMJobImmediatePublic_"),
    ),
    404: ResponseDoc(
        "The stored config, or its version, does not exist in your project.",
        _api_failure(f"config with id '{_DECISION_CONFIG_ID}' not found"),
    ),
    422: ResponseDoc(
        "Invalid request: wrong config tag, non-decision config blob, or input "
        "outside the limits. No job is created.",
        _api_failure(
            f"Config '{_DECISION_CONFIG_ID}' has tag 'default'; this endpoint runs "
            "only 'DECISION' configs."
        ),
    ),
}

GET_DECISION_CALL_RESPONSES = {
    200: ResponseDoc(
        "Job status; `llm_response` is set once the job has succeeded.",
        _api_success(
            {
                "job_id": _DECISION_JOB_ID,
                "status": "SUCCESS",
                "llm_response": {
                    "response": {
                        "provider_response_id": "google-aistudio-decision-3f9a2c7e",
                        "conversation_id": None,
                        "provider": "google-aistudio",
                        "model": "gemini-decision-1",
                        "output": {
                            "type": "decision",
                            "content": {
                                "decision_type": "classification",
                                "choice": "watching video",
                                "confidence": 0.94,
                                "probabilities": {
                                    "watching video": 0.94,
                                    "students working": 0.05,
                                    "uncertain": 0.01,
                                },
                            },
                        },
                    },
                    "usage": {
                        "input_tokens": 1182,
                        "output_tokens": 0,
                        "total_tokens": 1182,
                        "reasoning_tokens": None,
                    },
                    "provider_raw_response": None,
                },
                "error_message": None,
            },
            metadata={"photo_id": "school-42-photo-7"},
        ),
        ref("APIResponse_DecisionJobPublic_"),
    ),
    404: _JOB_NOT_FOUND,
}
