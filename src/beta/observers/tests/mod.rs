/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

mod generation;
mod protocols;
mod speech;

use serde_json::{json, Value};
use std::time::Duration;

use crate::types::{Prediction, Value as PredictionValue};

fn at(ms: u64) -> Duration {
    Duration::from_millis(ms)
}

fn chunk(delta: Value) -> Value {
    json!({
        "object": "chat.completion.chunk", "id": "chat_test", "model": "@test/chat", "created": 0,
        "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
    })
}

fn prediction(value: Value, latency: Option<f64>) -> Prediction {
    Prediction {
        id: "pred_test".into(),
        tag: "@test/chat".into(),
        created: "2026-12-03T00:00:00Z".into(),
        configuration: None,
        resources: None,
        requirements: None,
        results: Some(vec![PredictionValue::Dict(
            value.as_object().unwrap().clone(),
        )]),
        latency,
        error: None,
        logs: None,
    }
}

fn done(tokens: u64) -> Prediction {
    prediction(
        json!({
            "object":"chat.completion.chunk",
            "choices":[{"index":0,"delta":{},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":100,"completion_tokens":tokens,
                "prompt_tokens_details":{"cached_tokens":40}}
        }),
        Some(5_000.0),
    )
}
