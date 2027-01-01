# TTS text that max_new_tokens can finish speaking

`src/ext/tts.hpp` adds `SynthesisRequest::fit_text_to_max_new_tokens`, false by
default. When it is true, the speech must end within `max_new_tokens`: a runner
also throws `TtsInputTooLongError` for text that `max_new_tokens` codec steps
may not finish speaking, and `maximum()` counts that bound. A caller that
speaks long text in pieces sets it so that each piece ends before
`max_new_tokens`. `gufo serve` sets it when a request leaves `max_new_tokens`
to the server, the one case in which it splits long text and fails cut speech.
When it is false, `max_new_tokens` is a cap that may cut the speech on purpose,
as before. A runner need not apply it to a request with `next_text`.

The change is additive. Existing runners keep their behavior. Rebuild them
against the new header.
