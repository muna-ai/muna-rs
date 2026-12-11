/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use super::at;
use crate::beta::adapters::SpeechAdapterResponse;
use crate::beta::observers::{Observation, Observer, OpenAISpeechObserver, Outcome};

fn response(duration: f64, latency: Option<f64>) -> SpeechAdapterResponse {
    SpeechAdapterResponse {
        // Deliberately not decodable audio: observers only read numeric facts.
        content: b"private speech content".to_vec(),
        mime: "audio/wav".into(),
        duration,
        latency,
    }
}

#[test]
fn speech_separates_native_rates_from_caller_elapsed_time() {
    let observation = OpenAISpeechObserver::default()
        .observe(&response(4.0, Some(1000.0)), at(1500))
        .finish(at(2500), Outcome::Completed);
    assert_eq!(observation.kind(), "speech");
    assert_eq!(observation.outcome, Outcome::Completed);
    assert_eq!(observation.duration_seconds, Some(4.0));
    assert_eq!(observation.native_latency_ms, Some(1000.0));
    assert_eq!(observation.elapsed_ms, 2500.0);
    assert_eq!(observation.rtf, Some(0.25));
    assert_eq!(observation.audio_seconds_per_second, Some(4.0));
    assert_eq!(
        serde_json::to_value(observation).unwrap(),
        serde_json::json!({
            "outcome": "completed", "duration_seconds": 4.0,
            "native_latency_ms": 1000.0, "elapsed_ms": 2500.0,
            "rtf": 0.25, "audio_seconds_per_second": 4.0
        })
    );
}

#[test]
fn speech_empty_observer_preserves_outcome_and_elapsed() {
    for outcome in [Outcome::Completed, Outcome::Failed, Outcome::Incomplete] {
        let observation = <OpenAISpeechObserver as Observer<SpeechAdapterResponse>>::finish(
            OpenAISpeechObserver::default(),
            at(1250),
            outcome,
        );
        assert_eq!(observation.outcome, outcome);
        assert_eq!(observation.elapsed_ms, 1250.0);
        assert_eq!(observation.duration_seconds, None);
        assert_eq!(observation.native_latency_ms, None);
        assert_eq!(observation.rtf, None);
        assert_eq!(observation.audio_seconds_per_second, None);
    }
}

#[test]
fn speech_missing_or_zero_native_timing_never_falls_back_to_elapsed() {
    for latency in [None, Some(0.0)] {
        let observation = OpenAISpeechObserver::default()
            .observe(&response(4.0, latency), at(1000))
            .finish(at(2000), Outcome::Completed);
        assert_eq!(observation.native_latency_ms, latency);
        assert_eq!(observation.duration_seconds, Some(4.0));
        assert_eq!(observation.rtf, None);
        assert_eq!(observation.audio_seconds_per_second, None);
    }
}

#[test]
fn speech_rejects_invalid_metadata_and_nonfinite_rates() {
    for duration in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let observation = OpenAISpeechObserver::default()
            .observe(&response(duration, Some(1000.0)), at(1000))
            .finish(at(1000), Outcome::Completed);
        assert_eq!(observation.duration_seconds, None);
        assert_eq!(observation.native_latency_ms, Some(1000.0));
        assert_eq!(observation.rtf, None);
        assert_eq!(observation.audio_seconds_per_second, None);
        assert!(serde_json::to_string(&observation).is_ok());
    }
    for latency in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let observation = OpenAISpeechObserver::default()
            .observe(&response(4.0, Some(latency)), at(1000))
            .finish(at(1000), Outcome::Completed);
        assert_eq!(observation.native_latency_ms, None);
        assert_eq!(observation.duration_seconds, Some(4.0));
        assert_eq!(observation.rtf, None);
        assert_eq!(observation.audio_seconds_per_second, None);
    }
    // Valid primitives can still produce underflow or overflow in ratios.
    for (duration, latency) in [
        (f64::MIN_POSITIVE, f64::MAX),
        (f64::MAX, f64::MIN_POSITIVE),
        (1.0, f64::from_bits(1)),
    ] {
        let observation = OpenAISpeechObserver::default()
            .observe(&response(duration, Some(latency)), at(1000))
            .finish(at(1000), Outcome::Completed);
        assert_eq!(observation.duration_seconds, Some(duration));
        assert_eq!(observation.native_latency_ms, Some(latency));
        assert_eq!(observation.rtf, None);
        assert_eq!(observation.audio_seconds_per_second, None);
    }
}

#[test]
fn speech_failed_and_incomplete_requests_keep_facts_without_rates() {
    for outcome in [Outcome::Failed, Outcome::Incomplete] {
        let observation = OpenAISpeechObserver::default()
            .observe(&response(4.0, Some(1000.0)), at(1000))
            .finish(at(1500), outcome);
        assert_eq!(observation.outcome, outcome);
        assert_eq!(observation.duration_seconds, Some(4.0));
        assert_eq!(observation.native_latency_ms, Some(1000.0));
        assert_eq!(observation.rtf, None);
        assert_eq!(observation.audio_seconds_per_second, None);
    }
}

#[test]
fn speech_uses_latest_unary_snapshot_without_counting_reobservations() {
    let first = response(4.0, Some(1000.0));
    let observation = OpenAISpeechObserver::default()
        .observe(&first, at(1000))
        .observe(&first, at(2000))
        .finish(at(2500), Outcome::Completed);
    assert_eq!(observation.duration_seconds, Some(4.0));
    assert_eq!(observation.rtf, Some(0.25));

    let observation = OpenAISpeechObserver::default()
        .observe(&first, at(1000))
        .observe(&response(2.0, Some(500.0)), at(2000))
        .finish(at(2500), Outcome::Completed);
    assert_eq!(observation.duration_seconds, Some(2.0));
    assert_eq!(observation.native_latency_ms, Some(500.0));

    let observation = OpenAISpeechObserver::default()
        .observe(&first, at(1000))
        .observe(&response(f64::NAN, None), at(2000))
        .finish(at(2500), Outcome::Completed);
    assert_eq!(observation.duration_seconds, None);
    assert_eq!(observation.native_latency_ms, None);
    assert_eq!(observation.rtf, None);
}

#[test]
fn speech_observation_retains_numeric_facts_without_audio_content() {
    let observation = OpenAISpeechObserver::default()
        .observe(&response(4.0, Some(1000.0)), at(1000))
        .finish(at(2000), Outcome::Completed);
    let serialized = serde_json::to_value(observation).unwrap();
    assert_eq!(serialized["duration_seconds"], 4.0);
    assert!(serialized.get("content").is_none());
    assert!(serialized.get("mime").is_none());
    assert!(!serialized.to_string().contains("private speech content"));
}
