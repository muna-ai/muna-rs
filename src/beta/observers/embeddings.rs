/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use super::{Observation, Observer, Outcome};
use serde::Serialize;
use serde_json::Value;
use std::time::Duration;

use crate::beta::adapters::EmbeddingCreateResponse;

/// Token usage from an embedding response. Embedding vectors are not retained.
#[derive(Default, Debug)]
pub struct OpenAIEmbeddingsObserver {
    input_tokens: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct EmbeddingObservation {
    pub input_tokens: Option<u64>,
}

impl Observation for EmbeddingObservation {
    fn kind(&self) -> &'static str {
        "embeddings"
    }
}

impl OpenAIEmbeddingsObserver {
    pub fn finish(self, _: Duration, _: Outcome) -> EmbeddingObservation {
        EmbeddingObservation {
            input_tokens: self.input_tokens,
        }
    }
}

impl Observer<EmbeddingCreateResponse> for OpenAIEmbeddingsObserver {
    type Observation = EmbeddingObservation;

    fn observe(mut self, value: &EmbeddingCreateResponse, _: Duration) -> Self {
        self.input_tokens = Some(value.usage.prompt_tokens);
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> EmbeddingObservation {
        self.finish(elapsed, outcome)
    }
}

impl Observer<Value> for OpenAIEmbeddingsObserver {
    type Observation = EmbeddingObservation;

    fn observe(mut self, value: &Value, _: Duration) -> Self {
        self.input_tokens = value
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .or(self.input_tokens);
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> EmbeddingObservation {
        self.finish(elapsed, outcome)
    }
}
