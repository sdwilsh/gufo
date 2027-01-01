# TTS speech that reaches max_new_tokens

`src/ext/tts.hpp` adds `SynthesisResult::reached_max_new_tokens`. A runner sets
it when generation stopped at `SynthesisRequest::max_new_tokens` before the
model ended the speech, so the audio is cut.

When the request leaves `max_new_tokens` to the server,
`POST /v1/audio/speech` answers such speech as a failure with
`code="max_new_tokens_reached"`: 500 with a JSON error for WAV, and for a
stream that has begun, an `event: error` without `speech.audio.done` or a raw
PCM body that does not end whole. Before, the cut audio came back as a
success. A request that sets `max_new_tokens` itself still gets the cut audio
as a success.

The change is additive. A runner that leaves the field `false` keeps its
behavior. Rebuild runners against the new header.
