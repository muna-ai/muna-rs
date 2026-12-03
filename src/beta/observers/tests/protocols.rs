/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use serde_json::{json, Value};

use super::{at, chunk};
use crate::beta::adapters::{
    ChatCompletion, ChatCompletionChunk, EmbeddingCreateResponse, ImageResponse, Message,
    RawMessageStreamEvent, Transcription,
};
use crate::beta::observers::*;

#[test]
fn adapted_openai_chunks_record_usage_snapshots_and_ttft_without_network_tps() {
    let mut observer = OpenAICompletionObserver::default();
    for (delta, elapsed) in [
        (json!({"role":"assistant"}), 10),
        (json!({"content":"Hello"}), 100),
        (json!({"content":" world"}), 200),
    ] {
        let typed: ChatCompletionChunk = serde_json::from_value(chunk(delta)).unwrap();
        observer = observer.observe(&typed, at(elapsed));
    }
    let usage = json!({
        "choices": [],
        "usage":{
            "prompt_tokens": 20,
            "completion_tokens": 10
        }
    });
    let result = observer
        .observe(&usage, at(210))
        .observe(&usage, at(220))
        .finish(at(300), Outcome::Completed);
    assert_eq!(result.ttft_ms, Some(100.0));
    assert_eq!(result.input_tokens, Some(20));
    assert_eq!(result.output_tokens, Some(10));
    assert_eq!(result.generation_tps, None);
    assert_eq!(result.content_chunks, 2);
}

#[test]
fn unary_completions_have_usage_without_inventing_ttft_or_tps() {
    let json = json!({
        "object": "chat.completion",
        "id": "chat_test",
        "model": "@test/chat",
        "created": 0,
        "choices": [
            {
                "index":0,
                "message":{
                    "role": "assistant",
                    "content": "hello"
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30
        }
    });
    let typed: ChatCompletion = serde_json::from_value(json.clone()).unwrap();
    let typed = OpenAICompletionObserver::default()
        .observe(&typed, at(1_000))
        .finish(at(1_000), Outcome::Completed);
    let untyped = OpenAICompletionObserver::new(false)
        .observe(&json, at(1_000))
        .finish(at(1_000), Outcome::Completed);
    assert_eq!(typed, untyped);
    assert_eq!(typed.output_tokens, Some(10));
    assert_eq!(typed.ttft_ms, None);
    assert_eq!(typed.generation_tps, None);
}

fn message() -> Value {
    json!({
        "type": "message",
        "id": "msg_test",
        "model": "@test/chat",
        "role": "assistant",
        "content": [],
        "stop_reason": null,
        "usage":{
            "input_tokens": 20,
            "cache_read_input_tokens": 7,
            "cache_creation_input_tokens": 3,
            "output_tokens": 0
        }
    })
}

#[test]
fn typed_and_json_anthropic_events_have_identical_usage_and_first_meaningful_output() {
    let events = [
        json!({"type":"message_start","message":message()}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Thinking"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"answer"}}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":12}}),
        json!({"type":"message_stop"}),
    ];
    let mut typed = AnthropicMessagesObserver::default();
    let mut untyped = AnthropicMessagesObserver::default();
    for (index, event) in events.iter().enumerate() {
        let parsed: RawMessageStreamEvent = serde_json::from_value(event.clone()).unwrap();
        typed = typed.observe(&parsed, at(index as u64 * 100));
        untyped = untyped.observe(event, at(index as u64 * 100));
    }
    let typed = typed.finish(at(600), Outcome::Completed);
    assert_eq!(typed, untyped.finish(at(600), Outcome::Completed));
    assert_eq!(typed.ttft_ms, Some(200.0));
    assert_eq!(typed.input_tokens, Some(30));
    assert_eq!(typed.cached_input_tokens, Some(7));
    assert_eq!(typed.output_tokens, Some(12));
    assert_eq!(typed.generation_tps, None);
}

#[test]
fn unary_messages_and_empty_observers_preserve_missing_usage() {
    let typed: Message = serde_json::from_value(message()).unwrap();
    let result = AnthropicMessagesObserver::default()
        .observe(&typed, at(500))
        .finish(at(500), Outcome::Completed);
    assert_eq!(result.input_tokens, Some(30));
    assert_eq!(result.ttft_ms, None);
    assert_eq!(result.generation_tps, None);
    assert_eq!(
        OpenAICompletionObserver::default()
            .finish(at(0), Outcome::Completed)
            .input_tokens,
        None
    );
    assert_eq!(
        AnthropicMessagesObserver::default()
            .finish(at(0), Outcome::Completed)
            .input_tokens,
        None
    );
}

#[test]
fn embeddings_use_reported_usage_without_counting_vectors() {
    let json = json!({
        "object": "list",
        "model": "@test/embed",
        "data": [],
        "usage": {
            "prompt_tokens": 42,
            "total_tokens": 42
        }
    });
    let typed: EmbeddingCreateResponse = serde_json::from_value(json.clone()).unwrap();
    let a = OpenAIEmbeddingsObserver::default()
        .observe(&typed, at(100))
        .finish(at(100), Outcome::Completed);
    let b = OpenAIEmbeddingsObserver::default()
        .observe(&json, at(100))
        .finish(at(100), Outcome::Completed);
    assert_eq!(a, b);
    assert_eq!(a.input_tokens, Some(42));
    assert_eq!(a.kind(), "embeddings");
}

#[test]
fn image_counts_do_not_retain_image_contents() {
    let json = json!({
        "created": 0,
        "data": [
            { "b64_json": "secret image bytes" },
            { "b64_json": "another image" }
        ]
    });
    let typed: ImageResponse = serde_json::from_value(json.clone()).unwrap();
    let a = OpenAIImagesObserver::default()
        .observe(&typed, at(100))
        .finish(at(100), Outcome::Completed);
    let b = OpenAIImagesObserver::default()
        .observe(&json, at(100))
        .finish(at(100), Outcome::Completed);
    assert_eq!(a, b);
    assert_eq!(a.output_count, Some(2));
    assert!(!serde_json::to_string(&a).unwrap().contains("secret"));
    assert_eq!(a.kind(), "images");
}

#[test]
fn transcriptions_measure_audio_duration_not_request_duration() {
    let json = json!({
        "text": "secret transcript",
        "usage": {
            "type": "duration",
            "seconds": 14.5
        }
    });
    let typed: Transcription = serde_json::from_value(json.clone()).unwrap();
    let a = OpenAITranscriptionsObserver::default()
        .observe(&typed, at(100))
        .finish(at(200), Outcome::Completed);
    let b = OpenAITranscriptionsObserver::default()
        .observe(&json, at(100))
        .finish(at(200), Outcome::Completed);
    assert_eq!(a, b);
    assert_eq!(a.duration_seconds, Some(14.5));
    assert!(!serde_json::to_string(&a).unwrap().contains("secret"));
    assert_eq!(a.kind(), "transcription");
}

#[test]
fn transcription_tokens_and_invalid_duration() {
    let json = json!({
        "text": "hello",
        "usage": {
            "type": "tokens",
            "input_tokens": 10,
            "output_tokens": 3,
            "total_tokens": 13,
            "input_token_details":{
                "audio_tokens": 8,
                "text_tokens": 2
            }
        }
    });
    let typed: Transcription = serde_json::from_value(json.clone()).unwrap();
    let a = OpenAITranscriptionsObserver::default()
        .observe(&typed, at(100))
        .finish(at(100), Outcome::Completed);
    let b = OpenAITranscriptionsObserver::default()
        .observe(&json, at(100))
        .finish(at(100), Outcome::Completed);
    assert_eq!(a, b);
    assert_eq!(a.input_tokens, Some(10));
    assert_eq!(a.output_tokens, Some(3));
    assert_eq!(a.duration_seconds, None);
    let invalid = json!({"usage":{"type":"duration","seconds":-2}});
    assert_eq!(
        OpenAITranscriptionsObserver::default()
            .observe(&invalid, at(1))
            .finish(at(2), Outcome::Completed)
            .duration_seconds,
        None
    );
}

#[test]
fn trait_finish_supports_generic_consumers_without_a_protocol_dependency() {
    fn finish<T, O: Observer<T>>(observer: O) -> O::Observation {
        Observer::<T>::finish(observer, at(100), Outcome::Completed)
    }
    let observer =
        OpenAICompletionObserver::default().observe(&chunk(json!({"content":"hello"})), at(50));
    let result = finish::<Value, _>(observer);
    assert_eq!(result.kind(), "generation");
    assert_eq!(result.ttft_ms, Some(50.0));
}
