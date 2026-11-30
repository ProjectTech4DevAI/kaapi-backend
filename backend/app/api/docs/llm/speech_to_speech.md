# Speech-to-Speech (STS)

Runs a voice note through a 3-block chain as a background job: **STT → LLM → TTS**. Returns the job immediately (poll it, or receive results via `callback_url`).

## Request

```json
{
  "query": {"input": {"type": "audio", "content": {"format": "url", "value": "https://...", "mime_type": "audio/ogg"}}},
  "config": {
    "stt": {"provider": "sarvamai", "params": {"model": "saaras:v3", "input_language": "auto"}},
    "llm": {"provider": "openai", "params": {"model": "gpt-4o", "knowledge_base_ids": ["vs_abc123"]}, "conversation": {"id": "conv_abc123"}},
    "tts": {"provider": "sarvamai", "params": {"model": "bulbul:v3", "voice": "shubh", "language": "hi-IN"}}
  },
  "callback_url": "https://client.app/webhook",
  "include_provider_raw_response": false,
  "request_metadata": {"user_id": "42"}
}
```

- `query.input` must be a single audio input.
- `config` and each of `config.stt`, `config.llm`, `config.tts` are optional. Each step is **either** a stored config `{"id": "<uuid>", "version": 1}` **or** inline `{"provider": ..., "params": {...}}` — not both. `params` use the same schema as the `stt`, `text` and `tts` completion params of `/llm/call`.
- An inline step is used as written; missing `params` fields fall back to that params model's defaults (not the endpoint defaults below). An inline `llm` step without `provider` uses `openai`, and without `params.model` uses that provider's default text model; inline `stt`/`tts` without `provider` use the configured Google credential.
- `knowledge_base_ids` in `llm.params` enables file-search retrieval. Not supported with provider `google-gcp`.
- `llm.conversation` continues a conversation (`{"id": "conv_..."}`) or starts one (`{"auto_create": true}`), as `query.conversation` does on `/llm/call`. OpenAI only. Read the id from the LLM callback's `response.conversation_id` and send it with the next voice note. Setting `query.conversation` is rejected.
- `request_metadata` is passed through unchanged to every callback.

## Defaults for omitted steps

- **stt**: Google, model `gemini-3.8-flash`, `input_language: "auto"`.
- **llm**: `openai`, model `gpt-6-luna`, `effort: "none"`, short concise-answer instructions, no knowledge base.
- **tts**: Google, model `gemini-3.8-flash-tts`, voice `Kore`, `response_format: "ogg"` (WhatsApp-compatible opus).

An inline llm step without `params.instructions` gets the same concise-answer instructions. Stored llm configs run as saved.

## Reply language

Set `config.stt.params.output_language` (e.g. `hi-IN`) to choose the language of the spoken reply. Kaapi tells the LLM to reply in that language (in its native script) and uses it as the TTS language unless `tts.params.language` is set. This works for inline and stored steps. The STT step still runs as configured; whether STT itself translates the transcript varies by provider.

## TTS language

When `tts.params.language` is not set, TTS uses, in order: the stt step's `output_language`; then the stt step's `input_language` if it is a concrete code (e.g. `hi-IN`) on an inline stt step; otherwise the language STT detected. Sarvam and ElevenLabs STT report the language they heard (also returned as `language_code` in the STT callback); Google STT doesn't. Only Sarvam TTS uses the detected language, and falls back to `en-IN` when STT reported none. Google TTS (the default) and ElevenLabs TTS get no language and work it out from the answer text. Set `tts.params.language` to pin it.

## Callbacks

With `callback_url` set you receive 3 callbacks: STT transcript (intermediate), LLM answer (intermediate), and the final TTS audio. If STT returns an empty transcript, the chain fails and later blocks do not run; any block failure stops the chain and is reported in the callback.
