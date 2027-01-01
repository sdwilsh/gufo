//! The speech route with a model that speaks silence. The C++ tests cover the
//! replies.

use crate::ffi::GufoApiCancel;
use crate::host::Host;
use crate::tests::{Server, refuse_each, table};
use gufo_audio::speech::Fault;
use gufo_audio::{
    Conditioning, GufoAudioService, Mode, Presets, Started, Synthesis, SynthesisRunner, Variant,
};
use gufo_audio_model::{
    GufoAudioModelFailure, GufoAudioModelOut, GufoSpeechAudio, GufoSpeechEvents, GufoTtsInput,
    GufoTtsModel, GufoTtsSampling, REFUSED, TOO_LONG, TtsModel,
};
use gufo_ffi::testing::refuse_nth;
use gufo_serve_host::{GufoServeBytes, ServedNames};
use std::ffi::c_void;
use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const RATE: u32 = 24_000;
static AUDIO: [f32; 2_000] = [0.25; 2_000];
/// Models that the service has not freed.
static OPEN: AtomicUsize = AtomicUsize::new(0);
/// The model fails after its audio.
static FAILS: AtomicBool = AtomicBool::new(false);
static FAILS_FIRST: AtomicBool = AtomicBool::new(false);
static TAKES_NONE: AtomicBool = AtomicBool::new(false);
static CUTS: AtomicBool = AtomicBool::new(false);
/// The tests share the model's switches.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

extern "C" fn free(_: *mut c_void) {
    OPEN.fetch_sub(1, Ordering::SeqCst);
}

/// Speaks in two pieces, or once as a whole.
#[allow(unsafe_code)]
unsafe extern "C" fn speak(
    _: *mut c_void,
    _: *const GufoTtsInput,
    events: *const GufoSpeechEvents,
    out: *const GufoAudioModelOut,
) -> bool {
    // SAFETY: the route lends both for the call.
    let (events, out) = unsafe { (&*events, &*out) };
    let fail = |kind, message: &[u8], tokens, maximum_tokens| {
        let message = GufoServeBytes::new(message);
        let failure = GufoAudioModelFailure { kind, message, tokens, maximum_tokens };
        // SAFETY: as above.
        unsafe { (out.failed)(out.out, &raw const failure) };
        false
    };
    let failed = || fail(REFUSED, b"busy", 0, 0);
    if FAILS_FIRST.load(Ordering::SeqCst) {
        return failed();
    }
    if TAKES_NONE.load(Ordering::SeqCst) {
        return fail(TOO_LONG, TAKES_NO_TEXT.as_bytes(), 2, 0);
    }
    if let Some(on_audio) = events.on_audio {
        for half in AUDIO.chunks(1_000) {
            // SAFETY: as above, with samples that live on.
            if !unsafe { on_audio(events.call, half.as_ptr(), half.len()) } {
                return failed();
            }
        }
    }
    if FAILS.load(Ordering::SeqCst) {
        return failed();
    }
    let audio = GufoSpeechAudio {
        samples: AUDIO.as_ptr(),
        sample_count: if events.on_audio.is_some() { 0 } else { AUDIO.len() },
        sample_rate: RATE,
        codec_steps: 3,
        cut: CUTS.load(Ordering::SeqCst),
    };
    // SAFETY: as above.
    unsafe { (events.on_result)(events.call, &raw const audio) };
    true
}

fn model() -> TtsModel {
    let table = GufoTtsModel {
        context: std::ptr::null_mut(),
        free: Some(free),
        name: GufoServeBytes::new(b"tts"),
        backend: GufoServeBytes::new(b"fake"),
        sample_rate: RATE,
        variant: 2,
        unconditioned: true,
        require_voice: false,
        reference_presets: false,
        reference_audio: 1,
        instructions: 1,
        default_voice: GufoServeBytes::EMPTY,
        voices: std::ptr::null(),
        voice_count: 0,
        concurrent: true,
        text_streaming: false,
        defaults: GufoTtsSampling {
            max_new_tokens: 3_000,
            temperature: 1.0,
            top_p: 1.0,
            predictor_temperature: 1.0,
            predictor_top_p: 1.0,
            repetition_penalty: 1.0,
            ..GufoTtsSampling::default()
        },
        speak: Some(speak),
    };
    OPEN.fetch_add(1, Ordering::SeqCst);
    // SAFETY: the texts are static, and the functions take any context.
    #[allow(unsafe_code)]
    unsafe {
        TtsModel::new(table)
    }
}

fn service() -> GufoAudioService {
    let runner = SynthesisRunner {
        name: b"tts".to_vec(),
        sample_rate: RATE,
        variant: Variant::CustomVoice,
        conditioning: Conditioning {
            unconditioned: true,
            require_voice: false,
            default_voice: Vec::new(),
            reference_audio: Mode::Optional,
            reference_presets: false,
            instructions: Mode::Optional,
        },
        voices: vec![b"ada".to_vec()],
        presets: Presets::new(),
        concurrent: true,
        text_streaming: false,
        model: Some(Arc::new(model())),
    };
    let names = ServedNames::new(std::iter::empty());
    GufoAudioService::new(Started::Synthesis(Synthesis::new(names, runner, Ok(()))))
}

fn with_host<R>(test: impl FnOnce(&Host) -> R) -> R {
    let service = service();
    let mut table = table(std::ptr::null_mut());
    table.speech = &raw const service;
    // SAFETY: the table's callbacks are functions, and the service outlives
    // the host.
    #[allow(unsafe_code)]
    let result = test(&unsafe { Host::new(&table) }.unwrap());
    drop(service);
    assert_eq!(OPEN.load(Ordering::SeqCst), 0, "a request kept the model");
    result
}

fn over_http<R>(test: impl FnOnce(&Server) -> R) -> R {
    let service = service();
    let server = Server::speaking(&[], |_| {}, &raw const service);
    let result = test(&server);
    drop(server);
    drop(service);
    assert_eq!(OPEN.load(Ordering::SeqCst), 0, "a request kept the model");
    result
}

fn post(server: &Server, input: &str, format: &str) -> (String, String) {
    post_with(server, input, format, "")
}

fn post_with(server: &Server, input: &str, format: &str, members: &str) -> (String, String) {
    let body =
        format!(r#"{{"model":"tts","input":"{input}","response_format":"{format}"{members}}}"#);
    let length = body.len();
    let mut reply = Vec::new();
    let mut stream = server.send(&format!(
        "POST /v1/audio/speech HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\
         Content-Length: {length}\r\n\r\n{body}"
    ));
    stream.read_to_end(&mut reply).unwrap();
    let reply = String::from_utf8_lossy(&reply);
    let (head, body) = reply.split_once("\r\n\r\n").unwrap();
    (head.to_owned(), body.to_owned())
}

const TAKES_NO_TEXT: &str = "the 2 text tokens leave max_new_tokens 3000 no room";
const PCM: &str = "pcm";
const SSE: &str = r#"pcm","stream_format":"sse"#;

#[test]
fn a_stream_that_fails_before_its_audio_answers_with_the_status() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    over_http(|server| {
        FAILS_FIRST.store(true, Ordering::SeqCst);
        let replies = [PCM, SSE].map(|format| post(server, "hi", format));
        FAILS_FIRST.store(false, Ordering::SeqCst);
        for (head, body) in replies {
            assert!(head.starts_with("HTTP/1.1 500 "), "{head}");
            assert!(head.contains("Content-Type: application/json"), "{head}");
            let error = r#"{"error":{"message":"busy","type":"invalid_request_error","code":"generation_failed"}}"#;
            assert_eq!(body, error);
        }
    });
}

#[test]
fn text_the_model_takes_none_of_answers_400_in_every_format() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    over_http(|server| {
        TAKES_NONE.store(true, Ordering::SeqCst);
        let replies = ["wav", PCM, SSE].map(|format| post(server, "hi", format));
        TAKES_NONE.store(false, Ordering::SeqCst);
        let error = format!(
            r#"{{"error":{{"message":"{TAKES_NO_TEXT}","type":"invalid_request_error","code":"context_length_exceeded"}}}}"#
        );
        for (head, body) in replies {
            assert!(head.starts_with("HTTP/1.1 400 "), "{head}");
            assert_eq!(body, error);
        }
    });
}

#[test]
fn a_stream_that_fails_after_its_audio_reports_it_in_the_stream() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    over_http(|server| {
        FAILS.store(true, Ordering::SeqCst);
        let [(pcm_head, pcm), (sse_head, sse)] =
            [PCM, SSE].map(|format| post(server, "hi", format));
        FAILS.store(false, Ordering::SeqCst);
        assert!(pcm_head.starts_with("HTTP/1.1 200 ") && sse_head.starts_with("HTTP/1.1 200 "));
        assert!(!pcm.ends_with("0\r\n\r\n"), "a cut body: {pcm:?}");
        assert!(sse.contains("event: speech.audio.delta\n"), "{sse}");
        assert!(
            sse.contains("event: error\ndata: {\"type\":\"error\",\"message\":\"busy\"}"),
            "{sse}"
        );
        assert!(!sse.contains("speech.audio.done") && sse.ends_with("0\r\n\r\n"), "{sse}");
    });
}

#[test]
fn speech_that_reaches_max_new_tokens_fails_in_every_format() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    over_http(|server| {
        CUTS.store(true, Ordering::SeqCst);
        let [(wav_head, wav), (pcm_head, pcm), (sse_head, sse)] =
            ["wav", PCM, SSE].map(|format| post(server, "hi", format));
        CUTS.store(false, Ordering::SeqCst);
        let message = "speech reached max_new_tokens (3 codec steps, 0.1 s) before it ended";
        assert!(wav_head.starts_with("HTTP/1.1 500 "), "{wav_head}");
        assert_eq!(
            wav,
            format!(
                r#"{{"error":{{"message":"{message}","type":"invalid_request_error","code":"max_new_tokens_reached"}}}}"#
            )
        );
        assert!(pcm_head.starts_with("HTTP/1.1 200 ") && sse_head.starts_with("HTTP/1.1 200 "));
        assert!(!pcm.ends_with("0\r\n\r\n"), "a cut body: {pcm:?}");
        assert!(sse.contains("event: speech.audio.delta\n"), "{sse}");
        let error = format!("event: error\ndata: {{\"type\":\"error\",\"message\":\"{message}\"}}");
        assert!(sse.contains(&error), "{sse}");
        assert!(!sse.contains("speech.audio.done") && sse.ends_with("0\r\n\r\n"), "{sse}");
    });
}

#[test]
fn speech_cut_at_the_requests_own_max_new_tokens_answers_200_in_every_format() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    over_http(|server| {
        CUTS.store(true, Ordering::SeqCst);
        let capped = r#","max_new_tokens":64"#;
        let [(wav_head, wav), (pcm_head, pcm), (sse_head, sse)] =
            ["wav", PCM, SSE].map(|format| post_with(server, "hi", format, capped));
        CUTS.store(false, Ordering::SeqCst);
        assert!(wav_head.starts_with("HTTP/1.1 200 ") && wav.starts_with("RIFF"), "{wav_head}");
        assert!(pcm_head.starts_with("HTTP/1.1 200 ") && sse_head.starts_with("HTTP/1.1 200 "));
        assert!(pcm.ends_with("0\r\n\r\n"), "a whole body: {pcm:?}");
        assert!(sse.contains("speech.audio.done") && !sse.contains("event: error"), "{sse}");
    });
}

#[test]
fn a_refused_allocation_raises() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    let long = "y".repeat(20_000);
    with_host(|host| {
        for (body, status) in [
            (format!(r#"{{"model":"tts","input":"hi","instructions":"{long}"}}"#), 200),
            (format!(r#"{{"model":"tts","input":"hi","voice":"{long}"}}"#), 400),
            (format!(r#"{{"model":"{long}","input":"hi"}}"#), 400),
        ] {
            assert!(refuse_each(host, "/v1/audio/speech", &body, status) > 0);
        }
        stream_without_memory(host);
    });
}

/// A client that has left before the model fails gets no error event.
#[test]
fn a_cancelled_stream_has_no_error_event() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    with_host(|host| {
        let body = br#"{"model":"tts","input":"hi","response_format":"pcm","stream_format":"sse"}"#;
        for (leaves, code, told) in [(true, "cancelled", false), (false, "generation_failed", true)]
        {
            let speech = host.speech().unwrap().read(body).unwrap();
            let left = AtomicBool::new(false);
            let mut events = Vec::new();
            FAILS.store(true, Ordering::SeqCst);
            let end =
                speech.stream(&speech.admit(), &|| left.load(Ordering::SeqCst), &mut |piece| {
                    events.push(String::from_utf8_lossy(piece).into_owned());
                    left.store(leaves && events.len() == 2, Ordering::SeqCst);
                    true
                });
            FAILS.store(false, Ordering::SeqCst);
            let end = end.unwrap();
            assert_eq!((end.error, end.told), (Some(code), told));
            assert_eq!(events.len(), if told { 3 } else { 2 }, "{events:?}");
        }
    });
}

/// The base64 of 1,000 samples has 2,668 characters. A stream without memory for its audio ends early and raises.
fn stream_without_memory(host: &Host) {
    let speaker = host.speech().unwrap();
    let cancel =
        GufoApiCancel { cancelled: None, context: std::ptr::null(), retain: None, release: None };
    for (format, whole) in [("pcm", 4_000), ("pcm\",\"stream_format\":\"sse", 5_336)] {
        let body = format!(r#"{{"model":"tts","input":"hi","response_format":"{format}"}}"#);
        let speak = |nth| {
            let speech = speaker.read(body.as_bytes()).unwrap();
            let mut sent = 0;
            let (end, refused) = refuse_nth(nth, || {
                speech.stream(&speech.admit(), &|| cancel.is_cancelled(), &mut |piece| {
                    sent += piece.len();
                    true
                })
            });
            (end, refused, sent)
        };
        let (end, refused, sent) = speak(usize::MAX);
        let end = end.unwrap();
        assert_eq!((refused, end.error, end.audio_ms), (false, None, 83));
        assert!(sent >= whole, "{sent}");
        // The samples, and as events also their frame, of either piece.
        let blocks = if format == "pcm" { 2 } else { 4 };
        for nth in 1..=blocks {
            let (end, refused, less) = speak(nth);
            let Err(Fault::Threw(message)) = end else { panic!("{format} {nth}: no failure") };
            assert_eq!((refused, message.as_str()), (true, "std::bad_alloc"));
            assert!(less < sent, "{less}");
        }
    }
}
