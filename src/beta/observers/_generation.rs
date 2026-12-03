/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use serde::Serialize;
use serde_json::Value;
use std::time::Duration;

use crate::types::Prediction;

use super::_prediction::dictionaries;
use super::{Observation, Outcome};

/// Usage and generation timing shared by completion and message observers.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct GenerationObservation {
    pub protocol: &'static str,
    pub outcome: Outcome,
    pub input_tokens: Option<u64>,
    pub cached_input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    /// Caller elapsed time to the first meaningful output, including any wait
    /// before observation. This is distinct from native execution latency.
    pub ttft_ms: Option<f64>,
    pub first_output_ms: Option<f64>,
    pub last_output_ms: Option<f64>,
    pub content_chunks: u64,
    /// Cumulative prediction latency at the first/last meaningful output.
    pub native_first_output_ms: Option<f64>,
    pub native_last_output_ms: Option<f64>,
    /// Approximate output tokens per second over the native first-to-last
    /// content span. The final output total includes the first output's tokens;
    /// this slightly overestimates speed, especially for short generations.
    /// No rate is inferred from network arrival times or unary responses.
    pub generation_tps: Option<f64>,
    pub tps_method: &'static str,
    pub backpressured: bool,
    pub multiple_choices: bool,
    pub finished: bool,
}

impl Observation for GenerationObservation {
    fn kind(&self) -> &'static str {
        "generation"
    }
}

/// Shared arithmetic. All content is inspected transiently and then discarded.
#[derive(Default)]
pub(super) struct Generation {
    first: Option<Duration>,
    last: Option<Duration>,
    chunks: u64,
    native: NativeTiming,
    input: TokenCount,
    output: TokenCount,
    cached: Option<u64>,
    backpressured: bool,
    first_backpressured: bool,
    pub multiple_choices: bool,
    pub finished: bool,
    pub failed: bool,
}

impl Generation {
    pub fn content(&mut self, elapsed: Duration) {
        if self.first.is_none() {
            self.first_backpressured = self.backpressured;
        }
        self.first.get_or_insert(elapsed);
        self.last = Some(elapsed);
        self.chunks += 1;
    }

    pub fn backpressure(&mut self) {
        self.backpressured = true;
    }

    pub fn prediction(&mut self, prediction: &Prediction, elapsed: Duration) {
        self.failed |= prediction.error.is_some();
        let inspected = dictionaries(prediction, |map| {
            if !matches!(
                map.get("object").and_then(Value::as_str),
                Some("chat.completion.chunk" | "chat.completion")
            ) {
                return;
            }
            // Borrow protocol fields directly. Neither decoded dictionaries
            // nor native tensors/images are cloned to capture these facts.
            self.chat_fields(
                map.get("choices"),
                map.get("usage"),
                elapsed,
                Some(prediction.latency),
            );
        });
        if !inspected {
            self.native.invalid = true;
        }
    }

    /// Native predictor usage consists of deltas; adapted protocol usage is a
    /// snapshot. A single final native usage total also works as one delta.
    pub fn chat(&mut self, value: &Value, elapsed: Duration, native: Option<Option<f64>>) {
        self.chat_fields(value.get("choices"), value.get("usage"), elapsed, native);
    }

    fn chat_fields(
        &mut self,
        choices: Option<&Value>,
        usage: Option<&Value>,
        elapsed: Duration,
        native: Option<Option<f64>>,
    ) {
        if let Some(usage) = usage {
            self.usage(
                usage["prompt_tokens"].as_u64(),
                usage
                    .pointer("/prompt_tokens_details/cached_tokens")
                    .and_then(Value::as_u64),
                usage["completion_tokens"].as_u64(),
                native.is_some(),
            );
        }
        let choices = choices.unwrap_or(&Value::Null);
        self.multiple_choices |= multiple_choices(choices);
        self.finished |= choices.as_array().is_some_and(|choices| {
            choices.iter().any(|choice| {
                choice
                    .get("finish_reason")
                    .is_some_and(|reason| !reason.is_null())
            })
        });
        if content(choices) {
            self.content(elapsed);
            if let Some(latency) = native {
                self.native.content(latency);
            }
        }
    }

    pub fn usage(
        &mut self,
        input: Option<u64>,
        cached: Option<u64>,
        output: Option<u64>,
        deltas: bool,
    ) {
        self.input.record(input, deltas);
        self.output.record(output, deltas);
        self.cached = cached.or(self.cached);
    }

    pub fn finish(self, protocol: &'static str, outcome: Outcome) -> GenerationObservation {
        let outcome = if self.failed {
            Outcome::Failed
        } else {
            outcome
        };
        let output_tokens = self.output.get();
        // Usage may arrive only in the final frame. Timing depends exclusively
        // on content-bearing native frames, never a later usage/finish flush.
        let generation_tps = self.native.tps(output_tokens).filter(|_| {
            !self.backpressured
                && !self.multiple_choices
                && self.finished
                && outcome == Outcome::Completed
        });
        GenerationObservation {
            protocol,
            outcome,
            input_tokens: self.input.get(),
            cached_input_tokens: self.cached,
            output_tokens,
            ttft_ms: self
                .first
                .filter(|_| !self.multiple_choices && !self.first_backpressured)
                .map(ms),
            first_output_ms: self.first.map(ms),
            last_output_ms: self.last.map(ms),
            content_chunks: self.chunks,
            native_first_output_ms: self.native.first,
            native_last_output_ms: self.native.last,
            generation_tps,
            tps_method: "approximate_output_tokens_over_native_content_span",
            backpressured: self.backpressured,
            multiple_choices: self.multiple_choices,
            finished: self.finished,
        }
    }
}

/// Overflow stays invalid even if later frames contain small token counts.
#[derive(Default)]
struct TokenCount {
    value: Option<u64>,
    overflow: bool,
}

impl TokenCount {
    fn record(&mut self, value: Option<u64>, deltas: bool) {
        let Some(value) = value else { return };
        self.value = if deltas {
            self.value.unwrap_or(0).checked_add(value)
        } else {
            Some(value)
        };
        self.overflow |= self.value.is_none();
    }

    fn get(&self) -> Option<u64> {
        self.value.filter(|_| !self.overflow)
    }
}

#[derive(Default)]
struct NativeTiming {
    first: Option<f64>,
    last: Option<f64>,
    invalid: bool,
}

impl NativeTiming {
    fn content(&mut self, latency_ms: Option<f64>) {
        let Some(latency) = latency_ms.filter(|ms| ms.is_finite() && *ms >= 0.0) else {
            self.invalid = true;
            return;
        };
        self.invalid |= self.last.is_some_and(|previous| latency < previous);
        self.first.get_or_insert(latency);
        self.last = Some(latency);
    }

    fn tps(&self, output_tokens: Option<u64>) -> Option<f64> {
        if self.invalid {
            return None;
        }
        let span_ms = self.last? - self.first?;
        let tokens = output_tokens?;
        let tps = tokens as f64 * 1000.0 / span_ms;
        (tokens > 0 && span_ms > 0.0 && tps.is_finite()).then_some(tps)
    }
}

fn multiple_choices(value: &Value) -> bool {
    value.as_array().is_some_and(|choices| {
        choices.len() > 1
            || choices
                .iter()
                .any(|choice| choice["index"].as_u64().unwrap_or(0) != 0)
    })
}

fn content(value: &Value) -> bool {
    value.as_array().is_some_and(|choices| {
        choices.iter().any(|choice| {
            let delta = &choice["delta"];
            ["content", "reasoning_content", "reasoning"]
                .iter()
                .any(|key| nonempty(&delta[*key]))
                || delta["tool_calls"].as_array().is_some_and(|calls| {
                    calls.iter().any(|call| {
                        nonempty(&call["function"]["name"])
                            || nonempty(&call["function"]["arguments"])
                    })
                })
                || nonempty(&delta["function_call"]["name"])
                || nonempty(&delta["function_call"]["arguments"])
        })
    })
}

pub(super) fn nonempty(value: &Value) -> bool {
    value.as_str().is_some_and(|text| !text.is_empty())
}

fn ms(value: Duration) -> f64 {
    value.as_secs_f64() * 1000.0
}
