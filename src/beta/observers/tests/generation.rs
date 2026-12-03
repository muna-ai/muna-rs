/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};

use super::{at, chunk, done, prediction};
use crate::beta::observers::{
    AnthropicMessagesObserver, Observer, OpenAICompletionObserver, Outcome,
};
use crate::types::{Dtype, RemoteValue, Value as PredictionValue};

#[test]
fn final_only_usage_measures_native_stream_for_both_public_response_modes() {
    for streaming in [false, true] {
        let observation = OpenAICompletionObserver::new(streaming)
            .observe(
                &prediction(chunk(json!({"role":"assistant"})), Some(1.0)),
                at(50),
            )
            .observe(
                &prediction(chunk(json!({"content":"Hello"})), Some(100.0)),
                at(200),
            )
            .observe(
                &prediction(chunk(json!({"content":" there"})), Some(300.0)),
                at(400),
            )
            .observe(&done(20), at(5_000))
            .finish(at(6_000), Outcome::Completed);
        assert_eq!(observation.generation_tps, Some(100.0));
        assert_eq!(observation.ttft_ms, Some(200.0));
        assert_eq!(observation.native_first_output_ms, Some(100.0));
        assert_eq!(observation.native_last_output_ms, Some(300.0));
        assert_eq!(observation.last_output_ms, Some(400.0));
        assert_eq!(observation.content_chunks, 2);
        assert_eq!(observation.input_tokens, Some(100));
        assert_eq!(observation.cached_input_tokens, Some(40));
        assert_eq!(observation.output_tokens, Some(20));
        assert_eq!(
            observation.tps_method,
            "approximate_output_tokens_over_native_content_span"
        );
    }
}

#[test]
fn delta_usage_counts_emitted_speculative_tokens_without_counting_chunks_or_drafts() {
    let mut observer = OpenAICompletionObserver::default();
    for (index, tokens) in [4, 8, 20].into_iter().enumerate() {
        let mut value = chunk(json!({"content":"accepted output"}));
        value["usage"] = json!({"completion_tokens": tokens,
            "completion_tokens_details":{"rejected_prediction_tokens":999}});
        observer = observer.observe(
            &prediction(value, Some(100.0 + index as f64 * 100.0)),
            at(500),
        );
    }
    let mut terminal = done(0);
    if let PredictionValue::Dict(value) = &mut terminal.results.as_mut().unwrap()[0] {
        value.remove("usage");
    }
    let result = observer
        .observe(&terminal, at(700))
        .finish(at(800), Outcome::Completed);
    assert_eq!(result.output_tokens, Some(32));
    assert_eq!(result.generation_tps, Some(160.0));
}

#[test]
fn network_coalescing_does_not_inflate_generation_speed() {
    let result = OpenAICompletionObserver::default()
        .observe(
            &prediction(chunk(json!({"content":"a"})), Some(100.0)),
            at(2_000),
        )
        .observe(
            &prediction(chunk(json!({"content":"b"})), Some(1_100.0)),
            at(2_001),
        )
        .observe(&done(100), at(2_002))
        .finish(at(2_002), Outcome::Completed);
    assert_eq!(result.generation_tps, Some(100.0));
}

#[test]
fn anthropic_and_openai_observers_measure_the_same_native_predictions() {
    for streaming in [false, true] {
        let mut messages = AnthropicMessagesObserver::new(streaming);
        let mut completions = OpenAICompletionObserver::new(streaming);
        for (frame, elapsed) in [
            (
                prediction(chunk(json!({"reasoning_content":"Thinking"})), Some(10.0)),
                at(100),
            ),
            (
                prediction(chunk(json!({"content":"Answer"})), Some(110.0)),
                at(200),
            ),
            (done(30), at(300)),
        ] {
            messages = messages.observe(&frame, elapsed);
            completions = completions.observe(&frame, elapsed);
        }
        let mut a = messages.finish(at(400), Outcome::Completed);
        let b = completions.finish(at(400), Outcome::Completed);
        assert_eq!(a.protocol, "anthropic");
        a.protocol = "openai";
        assert_eq!(a, b);
        assert_eq!(a.generation_tps, Some(300.0));
    }
}

#[test]
fn meaningful_output_includes_reasoning_and_tool_fragments_but_not_empty_frames() {
    for delta in [
        json!({"reasoning_content":"thought"}),
        json!({"reasoning":"thought"}),
        json!({"tool_calls":[{"function":{"name":"lookup"}}]}),
        json!({"tool_calls":[{"function":{"arguments":"{}"}}]}),
        json!({"function_call":{"arguments":"{}"}}),
    ] {
        let result = OpenAICompletionObserver::default()
            .observe(
                &prediction(chunk(json!({"role":"assistant","content":""})), None),
                at(10),
            )
            .observe(&prediction(chunk(delta), Some(20.0)), at(20))
            .observe(
                &prediction(chunk(json!({"content":"result"})), Some(120.0)),
                at(120),
            )
            .observe(&done(10), at(200))
            .finish(at(300), Outcome::Completed);
        assert_eq!(result.ttft_ms, Some(20.0));
        assert_eq!(result.content_chunks, 2);
        assert_eq!(result.generation_tps, Some(100.0));
    }
}

#[test]
fn invalid_or_missing_native_content_times_never_produce_a_rate() {
    for middle in [
        None,
        Some(-1.0),
        Some(f64::NAN),
        Some(f64::INFINITY),
        Some(5.0),
    ] {
        let result = OpenAICompletionObserver::default()
            .observe(
                &prediction(chunk(json!({"content":"a"})), Some(10.0)),
                at(10),
            )
            .observe(&prediction(chunk(json!({"content":"b"})), middle), at(20))
            .observe(
                &prediction(chunk(json!({"content":"c"})), Some(30.0)),
                at(30),
            )
            .observe(&done(100), at(40))
            .finish(at(50), Outcome::Completed);
        assert_eq!(result.generation_tps, None, "invalid latency {middle:?}");
    }
}

#[test]
fn single_output_and_zero_native_spans_do_not_have_generation_tps() {
    for frames in [1, 2] {
        let mut observer = OpenAICompletionObserver::default();
        for _ in 0..frames {
            observer = observer.observe(
                &prediction(chunk(json!({"content":"a"})), Some(100.0)),
                at(100),
            );
        }
        assert_eq!(
            observer
                .observe(&done(10), at(200))
                .finish(at(300), Outcome::Completed)
                .generation_tps,
            None
        );
    }
}

fn two_outputs() -> OpenAICompletionObserver {
    OpenAICompletionObserver::default()
        .observe(
            &prediction(chunk(json!({"content":"a"})), Some(10.0)),
            at(100),
        )
        .observe(
            &prediction(chunk(json!({"content":"b"})), Some(110.0)),
            at(200),
        )
}

#[test]
fn failed_incomplete_unfinished_and_backpressured_streams_do_not_report_tps() {
    for outcome in [Outcome::Failed, Outcome::Incomplete] {
        assert_eq!(
            two_outputs()
                .observe(&done(10), at(300))
                .finish(at(400), outcome)
                .generation_tps,
            None
        );
    }
    let unfinished = two_outputs().finish(at(400), Outcome::Completed);
    assert!(!unfinished.finished);
    assert_eq!(unfinished.generation_tps, None);
    let mut blocked = two_outputs().observe(&done(10), at(300));
    blocked.backpressure();
    let blocked = blocked.finish(at(400), Outcome::Completed);
    assert_eq!(blocked.generation_tps, None);
    assert_eq!(blocked.ttft_ms, Some(100.0));
    let mut before_first = OpenAICompletionObserver::default();
    before_first.backpressure();
    assert_eq!(
        before_first
            .observe(
                &prediction(chunk(json!({"content":"a"})), Some(10.0)),
                at(100)
            )
            .finish(at(200), Outcome::Completed)
            .ttft_ms,
        None
    );
}

#[test]
fn native_prediction_errors_override_a_successful_transport_outcome() {
    let mut failure = done(10);
    failure.error = Some("sensitive predictor error".into());
    let result = two_outputs()
        .observe(&failure, at(300))
        .finish(at(400), Outcome::Completed);
    assert_eq!(result.outcome, Outcome::Failed);
    assert_eq!(result.generation_tps, None);
    assert!(!serde_json::to_string(&result)
        .unwrap()
        .contains("sensitive"));
}

#[test]
fn missing_or_zero_usage_and_multiple_choices_do_not_produce_tps() {
    for tokens in [None, Some(0)] {
        let mut terminal = done(0);
        if tokens.is_none() {
            if let PredictionValue::Dict(value) = &mut terminal.results.as_mut().unwrap()[0] {
                value.remove("usage");
            }
        }
        assert_eq!(
            two_outputs()
                .observe(&terminal, at(300))
                .finish(at(400), Outcome::Completed)
                .generation_tps,
            None
        );
    }
    for choices in [
        json!([{"index":1,"delta":{"content":"other choice"}}]),
        json!([{"index":0,"delta":{"content":"a"}},{"index":1,"delta":{"content":"b"}}]),
    ] {
        let mut value = chunk(json!({}));
        value["choices"] = choices;
        let result = two_outputs()
            .observe(&prediction(value, Some(200.0)), at(300))
            .observe(&done(10), at(400))
            .finish(at(500), Outcome::Completed);
        assert_eq!(result.generation_tps, None);
        assert_eq!(result.ttft_ms, None);
        assert!(result.multiple_choices);
    }
}

#[test]
fn native_token_overflow_remains_invalid_after_later_usage() {
    let result = two_outputs()
        .observe(&done(u64::MAX), at(300))
        .observe(&done(1), at(400))
        .observe(&done(2), at(500))
        .finish(at(600), Outcome::Completed);
    assert_eq!(result.output_tokens, None);
    assert_eq!(result.generation_tps, None);
}

#[test]
fn passthrough_dictionary_outputs_match_decoded_predictions() {
    let mut local = OpenAICompletionObserver::default();
    let mut remote = OpenAICompletionObserver::default();
    for (frame, elapsed) in [
        (
            prediction(chunk(json!({"content":"a"})), Some(10.0)),
            at(100),
        ),
        (
            prediction(chunk(json!({"content":"b"})), Some(110.0)),
            at(200),
        ),
        (done(10), at(300)),
    ] {
        local = local.observe(&frame, elapsed);
        let mut encoded = frame.clone();
        let PredictionValue::Dict(value) = &frame.results.as_ref().unwrap()[0] else {
            panic!()
        };
        encoded.results = Some(vec![PredictionValue::Remote(RemoteValue {
            dtype: Dtype::Dict,
            data: Some(
                format!(
                    "data:application/json;base64,{}",
                    STANDARD.encode(serde_json::to_vec(value).unwrap())
                )
                .into(),
            ),
        })]);
        remote = remote.observe(&encoded, elapsed);
    }
    assert_eq!(
        local.finish(at(400), Outcome::Completed),
        remote.finish(at(400), Outcome::Completed)
    );
}

#[test]
fn unavailable_or_malformed_remote_dictionaries_do_not_get_fetched_or_invent_timing() {
    for data in [
        None,
        Some("https://invalid.example/output.json"),
        Some("data:application/json;base64,???"),
        Some("data:application/json;base64,bnVsbA=="),
    ] {
        let mut frame = done(0);
        frame.results = Some(vec![PredictionValue::Remote(RemoteValue {
            dtype: Dtype::Dict,
            data: data.map(|data| data.to_string().into()),
        })]);
        let result = two_outputs()
            .observe(&frame, at(250))
            .observe(&done(10), at(300))
            .finish(at(400), Outcome::Completed);
        assert_eq!(result.generation_tps, None);
    }
}

#[test]
fn observations_contain_no_prompt_output_log_or_tool_argument_content() {
    let mut frame = prediction(
        chunk(json!({"tool_calls":[{"function":{"arguments":"secret tool input"}}]})),
        Some(10.0),
    );
    frame.logs = Some("secret log".into());
    let result = OpenAICompletionObserver::default()
        .observe(&frame, at(100))
        .observe(
            &prediction(
                chunk(json!({"content":"secret generated output"})),
                Some(110.0),
            ),
            at(200),
        )
        .observe(&done(10), at(300))
        .finish(at(400), Outcome::Completed);
    let serialized: Value = serde_json::to_value(result).unwrap();
    assert!(!serialized.to_string().contains("secret"));
    assert_eq!(serialized["content_chunks"], 2);
}
