/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use serde_json::{json, Value};
use std::time::Duration;

use crate::beta::adapters::{ChatCompletion, ChatCompletionChunk};
use crate::types::Prediction;

use super::_generation::Generation;
use super::{GenerationObservation, Observer, Outcome};

/// Observe native chat predictions or adapted OpenAI completions/chunks.
/// Native streams are measured regardless of the caller's public stream mode.
pub struct OpenAICompletionObserver {
    streaming: bool,
    generation: Generation,
}

impl Default for OpenAICompletionObserver {
    fn default() -> Self {
        Self::new(true)
    }
}

impl OpenAICompletionObserver {
    /// Whether adapted JSON inputs are chunks. This option does not affect
    /// observation of raw `Prediction` values, which retain native timing.
    pub fn new(streaming: bool) -> Self {
        Self {
            streaming,
            generation: Generation::default(),
        }
    }

    /// Mark downstream backpressure when it may have stalled generation.
    pub fn backpressure(&mut self) {
        self.generation.backpressure();
    }

    pub fn finish(self, _: Duration, outcome: Outcome) -> GenerationObservation {
        self.generation.finish("openai", outcome)
    }
}

impl Observer<Prediction> for OpenAICompletionObserver {
    type Observation = GenerationObservation;

    fn observe(mut self, prediction: &Prediction, elapsed: Duration) -> Self {
        self.generation.prediction(prediction, elapsed);
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> GenerationObservation {
        self.finish(elapsed, outcome)
    }
}

impl Observer<Value> for OpenAICompletionObserver {
    type Observation = GenerationObservation;

    fn observe(mut self, value: &Value, elapsed: Duration) -> Self {
        if self.streaming {
            self.generation.chat(value, elapsed, None);
        } else if let Some(usage) = value.get("usage") {
            self.generation.usage(
                usage["prompt_tokens"].as_u64(),
                usage
                    .pointer("/prompt_tokens_details/cached_tokens")
                    .and_then(Value::as_u64),
                usage["completion_tokens"].as_u64(),
                false,
            );
        }
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> GenerationObservation {
        self.finish(elapsed, outcome)
    }
}

impl Observer<ChatCompletionChunk> for OpenAICompletionObserver {
    type Observation = GenerationObservation;

    fn observe(mut self, chunk: &ChatCompletionChunk, elapsed: Duration) -> Self {
        let value = json!({
            "choices": chunk.choices,
            "usage": chunk.usage
        });
        self.generation.chat(&value, elapsed, None);
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> GenerationObservation {
        self.finish(elapsed, outcome)
    }
}

impl Observer<ChatCompletion> for OpenAICompletionObserver {
    type Observation = GenerationObservation;

    fn observe(mut self, completion: &ChatCompletion, _: Duration) -> Self {
        if let Some(usage) = &completion.usage {
            self.generation.usage(
                Some(usage.prompt_tokens),
                usage
                    .prompt_tokens_details
                    .as_ref()
                    .and_then(|details| details.cached_tokens),
                Some(usage.completion_tokens),
                false,
            );
        }
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> GenerationObservation {
        self.finish(elapsed, outcome)
    }
}
