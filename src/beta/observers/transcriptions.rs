/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use super::{Observation, Observer, Outcome};
use serde::Serialize;
use serde_json::Value;
use std::time::Duration;

use crate::beta::adapters::{Transcription, TranscriptionUsage};

/// Audio content usage, independent of execution time or wall-clock latency.
#[derive(Default, Debug)]
pub struct OpenAITranscriptionsObserver {
    observation: TranscriptionObservation,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct TranscriptionObservation {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub duration_seconds: Option<f64>,
}

impl Observation for TranscriptionObservation {
    fn kind(&self) -> &'static str {
        "transcription"
    }
}

impl OpenAITranscriptionsObserver {
    pub fn finish(self, _: Duration, _: Outcome) -> TranscriptionObservation {
        self.observation
    }
}

impl Observer<Transcription> for OpenAITranscriptionsObserver {
    type Observation = TranscriptionObservation;

    fn observe(mut self, value: &Transcription, _: Duration) -> Self {
        match &value.usage {
            TranscriptionUsage::Duration { seconds } if seconds.is_finite() && *seconds >= 0.0 => {
                self.observation.duration_seconds = Some(*seconds);
            }
            TranscriptionUsage::Tokens {
                input_tokens,
                output_tokens,
                ..
            } => {
                self.observation.input_tokens = Some(*input_tokens);
                self.observation.output_tokens = Some(*output_tokens);
            }
            _ => {}
        }
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> TranscriptionObservation {
        self.finish(elapsed, outcome)
    }
}

impl Observer<Value> for OpenAITranscriptionsObserver {
    type Observation = TranscriptionObservation;

    fn observe(mut self, value: &Value, _: Duration) -> Self {
        let usage = &value["usage"];
        match usage["type"].as_str() {
            Some("duration") => {
                self.observation.duration_seconds = usage["seconds"]
                    .as_f64()
                    .filter(|n| n.is_finite() && *n >= 0.0)
                    .or(self.observation.duration_seconds)
            }
            Some("tokens") => {
                self.observation.input_tokens = usage["input_tokens"]
                    .as_u64()
                    .or(self.observation.input_tokens);
                self.observation.output_tokens = usage["output_tokens"]
                    .as_u64()
                    .or(self.observation.output_tokens);
            }
            _ => {}
        }
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> TranscriptionObservation {
        self.finish(elapsed, outcome)
    }
}
