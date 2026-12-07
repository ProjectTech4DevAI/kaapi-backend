from enum import StrEnum
from typing import Literal, Union, get_args

from sqlalchemy import text


class Provider(StrEnum):
    OPENAI = "openai"
    GOOGLE = "google"
    SARVAMAI = "sarvamai"
    ELEVENLABS = "elevenlabs"
    ANTHROPIC = "anthropic"
    GOOGLE_AISTUDIO = "google-aistudio"
    GOOGLE_GCP = "google-gcp"
    PROXY = "proxy"


# Provider Literals reused across request models. Reference Provider enum
# members directly so a rename in the enum surfaces at every call site
# instead of leaving behind stale magic strings.
STTProvider = Literal[
    Provider.GOOGLE,
    Provider.GOOGLE_GCP,
    Provider.SARVAMAI,
    Provider.ELEVENLABS,
    Provider.GOOGLE_AISTUDIO,
]
TTSProvider = Literal[
    Provider.GOOGLE,
    Provider.GOOGLE_GCP,
    Provider.SARVAMAI,
    Provider.ELEVENLABS,
    Provider.GOOGLE_AISTUDIO,
]
RAGProvider = Literal[
    Provider.OPENAI, Provider.GOOGLE, Provider.GOOGLE_AISTUDIO, Provider.GOOGLE_GCP
]

TextProvider = Literal[
    Provider.OPENAI,
    Provider.GOOGLE,
    Provider.ANTHROPIC,
    Provider.GOOGLE_AISTUDIO,
    Provider.GOOGLE_GCP,
]

KaapiProvider = Union[TextProvider, STTProvider, TTSProvider]

GoogleProvider = Literal[Provider.GOOGLE, Provider.GOOGLE_AISTUDIO]

# Native provider names are the Kaapi providers with a "-native" suffix.
# Kept as explicit strings since there's no corresponding enum member.
NativeProvider = Literal[
    "openai-native",
    "google-native",
    "sarvamai-native",
    "elevenlabs-native",
    "anthropic-native",
    "google-aistudio-native",
    "google-gcp-native",
]


class CompletionType(StrEnum):
    TEXT = "text"
    STT = "stt"
    TTS = "tts"
    DECISION = "decision"


class Modality(StrEnum):
    TEXT = "TEXT"
    AUDIO = "AUDIO"
    IMAGE = "IMAGE"
    FILES = "FILES"


# BCP-47 language codes accepted by the speech-to-speech endpoint (STT input /
# TTS output). This Literal is the single source of truth; `SUPPORTED_LANGUAGE_CODES`
# in `app/services/llm/chain/utils.py` is derived from it via `get_args`.
SUPPORTED_STS_LANGUAGE_CODES = Literal[
    "auto",
    "unknown",
    "en-IN",
    "hi-IN",
    "bn-IN",
    "kn-IN",
    "ml-IN",
    "mr-IN",
    "od-IN",
    "pa-IN",
    "ta-IN",
    "te-IN",
    "gu-IN",
    "as-IN",
    "ur-IN",
    "ne-IN",
    "kok-IN",
    "ks-IN",
    "sd-IN",
    "sa-IN",
    "sat-IN",
    "mni-IN",
    "brx-IN",
    "mai-IN",
    "doi-IN",
]

# Languages an STT provider may report as detected: the STS codes minus the
# "no language" sentinels.
_DETECTABLE_LANGUAGES = frozenset(get_args(SUPPORTED_STS_LANGUAGE_CODES)) - {
    "auto",
    "unknown",
}

# Aliases accepted for STT/TTS/STS language fields — bare ISO 639-1/639-3 codes
# and English language names, all lowercase — mapped to the canonical BCP-47 tag.
# ISO 639-3 codes are needed because ElevenLabs STT reports the detected language that way.
LANGUAGE_ALIAS_TO_BCP47: dict[str, str] = {
    "en": "en-IN",
    "english": "en-IN",
    "eng": "en-IN",
    "hi": "hi-IN",
    "hindi": "hi-IN",
    "hin": "hi-IN",
    "bn": "bn-IN",
    "bengali": "bn-IN",
    "ben": "bn-IN",
    "kn": "kn-IN",
    "kannada": "kn-IN",
    "kan": "kn-IN",
    "ml": "ml-IN",
    "malayalam": "ml-IN",
    "mal": "ml-IN",
    "mr": "mr-IN",
    "marathi": "mr-IN",
    "mar": "mr-IN",
    "od": "od-IN",
    "or": "od-IN",
    "odia": "od-IN",
    "oriya": "od-IN",
    "ori": "od-IN",
    "ory": "od-IN",
    "pa": "pa-IN",
    "punjabi": "pa-IN",
    "pan": "pa-IN",
    "ta": "ta-IN",
    "tamil": "ta-IN",
    "tam": "ta-IN",
    "te": "te-IN",
    "telugu": "te-IN",
    "tel": "te-IN",
    "gu": "gu-IN",
    "gujarati": "gu-IN",
    "guj": "gu-IN",
    "as": "as-IN",
    "assamese": "as-IN",
    "asm": "as-IN",
    "ur": "ur-IN",
    "urdu": "ur-IN",
    "urd": "ur-IN",
    "ne": "ne-IN",
    "nepali": "ne-IN",
    "nep": "ne-IN",
    "kok": "kok-IN",
    "konkani": "kok-IN",
    "ks": "ks-IN",
    "kashmiri": "ks-IN",
    "kas": "ks-IN",
    "sd": "sd-IN",
    "sindhi": "sd-IN",
    "snd": "sd-IN",
    "sa": "sa-IN",
    "sanskrit": "sa-IN",
    "san": "sa-IN",
    "sat": "sat-IN",
    "santali": "sat-IN",
    "mni": "mni-IN",
    "manipuri": "mni-IN",
    "meitei": "mni-IN",
    "brx": "brx-IN",
    "bodo": "brx-IN",
    "mai": "mai-IN",
    "maithili": "mai-IN",
    "doi": "doi-IN",
    "dogri": "doi-IN",
}


def normalize_bcp47_language(value: str) -> str:
    """Best-effort normalize a user-supplied language value (English name,
    bare ISO 639 code, or BCP-47 tag, any casing) to the canonical Kaapi
    BCP-47 tag, e.g. 'hindi' / 'HI' / 'hi-in' -> 'hi-IN'.

    Unrecognized input is returned unchanged so callers keep validating/
    rejecting it themselves.
    """
    key = value.strip().lower()
    if key in ("auto", "unknown"):
        return key
    if key in LANGUAGE_ALIAS_TO_BCP47:
        return LANGUAGE_ALIAS_TO_BCP47[key]
    parts = key.split("-")
    if len(parts) == 2:
        return f"{parts[0]}-{parts[1].upper()}"
    return value


def detected_language_tag(code: str | None) -> str | None:
    """Kaapi BCP-47 tag for an STT provider's detected language ('hin' / 'hi-IN' -> 'hi-IN').

    None when nothing was detected or the language isn't one Kaapi supports, so
    TTS keeps its en-IN fallback instead of getting a code it can't voice.
    """
    if not code:
        return None
    tag = normalize_bcp47_language(code)
    return tag if tag in _DETECTABLE_LANGUAGES else None


def language_name(code: str) -> str:
    """English name for a Kaapi BCP-47 tag (e.g. 'hi-IN' -> 'Hindi'); unknown tags are returned as-is."""
    for alias, tag in LANGUAGE_ALIAS_TO_BCP47.items():
        # Aliases longer than 3 chars are the English names; the rest are ISO codes.
        if tag == code and len(alias) > 3:
            return alias.title()
    return code


DEFAULT_STT_MODEL = "gemini-3.8-flash"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
DEFAULT_TTS_VOICE = "Kore"
DEFAULT_RAG_MODEL = "gpt-6-luna"

# Default text-completion model per provider. Used by both the native flow
# (provider.execute) and the Kaapi mapper so the two stay in sync.
DEFAULT_TEXT_MODELS: dict[str, str] = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-6-luna",
    "google": "gemini-2.5-pro",
    "google-gcp": "gemini-3.1-pro-preview",
}

DEFAULT_ANTHROPIC_MAX_TOKENS = 4096

DEFAULT_ASSESSMENT_BATCH_MAX_TOKENS = 16384

# Provider-native STT/TTS defaults (used when caller omits model).
DEFAULT_SARVAM_STT_MODEL = "saaras:v3"
DEFAULT_SARVAM_TTS_MODEL = "bulbul:v3"
DEFAULT_ELEVENLABS_STT_MODEL = "scribe_v2"
DEFAULT_ELEVENLABS_TTS_MODEL = "eleven_v4"

# Kaapi BCP-47 tag -> Gemini TTS language. Full locales, not bare ISO codes:
# en-IN keeps the Indian accent where "en" does not. Unlisted tags fall back
# to auto-detect.
BCP47_LOCALE_TO_GEMINI_LANG: dict[str, str] = {
    "en-IN": "en-IN",
    "hi-IN": "hi-IN",
    "bn-IN": "bn-IN",
    "ta-IN": "ta-IN",
    "te-IN": "te-IN",
    "mr-IN": "mr-IN",
    "gu-IN": "gu-IN",
    "kn-IN": "kn-IN",
    "ml-IN": "ml-IN",
    "pa-IN": "pa-IN",
    # Kaapi uses the non-standard "od-IN" for Odia; the real tag is "or-IN".
    "od-IN": "or-IN",
    # "as-IN": not supported by Gemini
    "sd-IN": "sd-IN",
}

# BCP-47 language tag → ElevenLabs ISO 639-1 code (Indic + English)
BCP47_TO_ELEVENLABS_LANG: dict[str, str] = {
    "en-IN": "en",
    "hi-IN": "hi",
    "bn-IN": "bn",  # Bengali
    "ta-IN": "ta",
    "te-IN": "te",
    "mr-IN": "mr",
    "gu-IN": "gu",
    "kn-IN": "kn",
    "ml-IN": "ml",
    "pa-IN": "pa",
    # "od-IN": "or",  # Not supported by Elevenlabs explicitly but works in auto detect mode
    "as-IN": "as",
    "ur-IN": "ur",
    "ne-IN": "ne",
    "sd-IN": "sd",
}

# Sarah/George/Callum/Liam are ElevenLabs default (premade) voices, which ElevenLabs
# retires on 2026-12-31. Rahul is "Rahul S - Hindi Conversational" from the voice library.
ELEVENLABS_VOICE_TO_ID: dict[str, str] = {
    "Sarah": "EXAVITQu4vr4xnSDxMaL",
    "George": "JBFqnCBsd6RMkjVDRZzb",
    "Callum": "N2lVS1w4EtoT3dr4eOWO",
    "Liam": "TX3LPaxmHKxFdv7VOQHJ",
    "Rahul": "2cdvnKJ5TZi631y5PN1s",
}


class LlmAudioKindEnum(StrEnum):
    STT = "stt"
    TTS = "tts"


REDACTION_PLACEHOLDER = "[redacted]"

REDACT_LLM_CALL_RECORDS_SQL = text(
    """
    UPDATE llm_call
    SET input = :redaction_placeholder,
        content = CASE
            WHEN jsonb_typeof(content) = 'object'
            THEN jsonb_set(content, '{content,value}', to_jsonb(CAST(:redaction_placeholder AS text)), false)
            ELSE content
        END
    WHERE updated_at <= :retention_cutoff
      AND (
        input <> :redaction_placeholder
        OR (
            jsonb_typeof(content) = 'object'
            AND content #>> '{content,value}' <> :redaction_placeholder
        )
      )
    """
)
