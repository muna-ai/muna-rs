/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use serde::Serialize;
use std::time::Duration;

use super::{Observation, Observer, Outcome};
use crate::beta::adapters::SpeechAdapterResponse;

/// Measures a buffered speech adapter result using its duration and native latency.
/// Observe the result before constructing the public binary HTTP response.
///
/// Only numeric facts are retained. Reobserving a unary response replaces the
/// previous snapshot; it does not add its duration again. Arrival time is not
/// time to first audio because the adapter returns a complete encoded clip.
#[derive(Default, Debug)]
pub struct OpenAISpeechObserver {
    duration_seconds: Option<f64>,
    native_latency_ms: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SpeechObservation {
    pub outcome: Outcome,
    /// Generated audio duration, counting frames rather than interleaved samples.
    pub duration_seconds: Option<f64>,
    /// Native predictor latency, excluding adapter encoding and transport.
    pub native_latency_ms: Option<f64>,
    /// Caller-supplied elapsed time from the request origin to completion.
    pub elapsed_ms: f64,
    /// Native prediction seconds / generated audio seconds. Lower is faster.
    pub rtf: Option<f64>,
    /// Generated audio seconds / native prediction seconds. Higher is faster.
    pub audio_seconds_per_second: Option<f64>,
}

impl Observation for SpeechObservation {
    fn kind(&self) -> &'static str {
        "speech"
    }
}

impl OpenAISpeechObserver {
    /// Rates require completed output and strictly positive, finite native timing.
    /// Aggregate the duration and native latency totals before computing rates
    /// across requests; averaging individual request ratios weights them equally.
    pub fn finish(self, elapsed: Duration, outcome: Outcome) -> SpeechObservation {
        let mut rtf = None;
        let mut audio_seconds_per_second = None;
        if outcome == Outcome::Completed {
            if let (Some(duration), Some(latency)) = (self.duration_seconds, self.native_latency_ms)
            {
                let native_seconds = latency / 1000.0;
                if native_seconds > 0.0 {
                    rtf = positive_finite(native_seconds / duration);
                    audio_seconds_per_second = positive_finite(duration / native_seconds);
                }
            }
        }
        SpeechObservation {
            outcome,
            duration_seconds: self.duration_seconds,
            native_latency_ms: self.native_latency_ms,
            elapsed_ms: elapsed.as_secs_f64() * 1000.0,
            rtf,
            audio_seconds_per_second,
        }
    }
}

impl Observer<SpeechAdapterResponse> for OpenAISpeechObserver {
    type Observation = SpeechObservation;

    fn observe(mut self, value: &SpeechAdapterResponse, _: Duration) -> Self {
        self.duration_seconds = positive_finite(value.duration);
        self.native_latency_ms = value
            .latency
            .filter(|latency| latency.is_finite() && *latency >= 0.0);
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> SpeechObservation {
        self.finish(elapsed, outcome)
    }
}

fn positive_finite(value: f64) -> Option<f64> {
    (value.is_finite() && value > 0.0).then_some(value)
}
