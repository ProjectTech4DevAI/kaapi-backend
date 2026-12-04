"""Request-body examples for the Config routes.


"""

from app.api.openapi_docs import Examples

CONFIG_CREATE_EXAMPLES: Examples = {
    "text_completion": (
        "Create an OpenAI text-completion config",
        {
            "name": "helpline-assistant",
            "description": "Answers beneficiary questions about the program",
            "config_blob": {
                "completion": {
                    "provider": "openai",
                    "type": "text",
                    "params": {
                        "model": "gpt-4o-mini",
                        "instructions": "You are a helpful assistant. Answer briefly and politely.",
                        "temperature": 0.3,
                        "max_output_tokens": 1024,
                    },
                }
            },
            "commit_message": "Initial configuration",
        },
    ),
    "text_to_speech": (
        "Create a Gemini text-to-speech config",
        {
            "name": "helpline-voice",
            "config_blob": {
                "completion": {
                    "provider": "google",
                    "type": "tts",
                    "params": {
                        "model": "gemini-3.8-flash-tts",
                        "voice": "Kore",
                        "language": "en-IN",
                        "response_format": "ogg",
                    },
                }
            },
        },
    ),
    "decision_classification": (
        "Create a Decision config for /decisions/call (tag DECISION)",
        {
            "name": "classroom-photo-classifier",
            "description": "Classifies school activity photos",
            "tag": "DECISION",
            "config_blob": {
                "completion": {
                    "provider": "google-aistudio",
                    "type": "decision",
                    "params": {
                        "model": "gemini-decision-1",
                        "decision_type": "classification",
                        "instructions": "Which label best describes this classroom photo?",
                        "choices": {
                            "watching video": "Students are watching content on a screen.",
                            "students working": "Students are doing a task themselves.",
                            "uncertain": "Cannot tell from the photo.",
                        },
                    },
                }
            },
            "commit_message": "Initial classifier",
        },
    ),
}

CONFIG_UPDATE_EXAMPLES: Examples = {
    "rename": (
        "Update name and description",
        {
            "name": "helpline-assistant-v2",
            "description": "Answers beneficiary questions in English and Hindi",
        },
    ),
}

CONFIG_VERSION_CREATE_EXAMPLES: Examples = {
    "change_params": (
        "Change model and temperature",
        {
            "config_blob": {
                "completion": {"params": {"model": "gpt-4o", "temperature": 0.5}}
            },
            "commit_message": "Switch to gpt-4o with higher temperature",
        },
    ),
    "decision_edit_choices": (
        "Decision config: add one choice and delete another (null deletes)",
        {
            "config_blob": {
                "completion": {
                    "params": {
                        "choices": {
                            "group discussion": "Students are talking in small groups.",
                            "uncertain": None,
                        }
                    }
                }
            },
            "commit_message": "Add group discussion, drop uncertain",
        },
    ),
    "decision_replace_choices": (
        "Decision config: replace all choices with a list",
        {
            "config_blob": {
                "completion": {
                    "params": {
                        "choices": [
                            {
                                "value": "watching video",
                                "description": "Students are watching content on a screen.",
                            },
                            {
                                "value": "students working",
                                "description": "Students are doing a task themselves.",
                            },
                        ]
                    }
                }
            },
            "commit_message": "Reset choices",
        },
    ),
}
