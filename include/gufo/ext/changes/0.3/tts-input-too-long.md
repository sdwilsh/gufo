# TTS input too long for one generation

`src/ext/tts.hpp` adds `TtsInputTooLongError(message, tokens, maximum)`, a
`std::runtime_error`. `TtsRunner::Synthesize` throws it when
`SynthesisRequest::text` has more tokens than one generation speaks in the
runner's context with the request's `max_new_tokens`. `tokens()` is the
text's, and `maximum()` the most text tokens such a generation takes, 0 when
the request's other inputs leave room for none.

`POST /v1/audio/speech` answers 400 with `type="invalid_request_error"` and
`code="context_length_exceeded"` and the exception's message, as the text,
embedding, rerank and decision routes do. A runner need not throw it for a
request with `next_text`. Any other exception stays a failure: 500.

The change is additive. Existing runners keep their behavior. Rebuild them
against the new header.
