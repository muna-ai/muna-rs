/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{Map, Value};

use crate::types::{Dtype, Prediction, Value as PredictionValue};

/// Visit dictionary outputs without invoking native codecs or fetching URLs.
/// Decoded inline JSON is temporary; only the observer's numeric facts survive.
/// Return false when a dictionary could not be inspected, so a missing frame
/// cannot silently produce a plausible but incorrect generation rate.
pub(super) fn dictionaries(
    prediction: &Prediction,
    mut visit: impl FnMut(&Map<String, Value>),
) -> bool {
    let mut complete = true;
    for result in prediction.results.iter().flatten() {
        match result {
            PredictionValue::Dict(value) => visit(value),
            PredictionValue::Remote(remote) if remote.dtype == Dtype::Dict => {
                let decoded = remote
                    .data
                    .as_ref()
                    .and_then(|data| data.as_str())
                    .and_then(|data| data.strip_prefix("data:"))
                    .and_then(|data| data.split_once(";base64,"))
                    .and_then(|(_, payload)| STANDARD.decode(payload).ok())
                    .and_then(|bytes| serde_json::from_slice::<Map<String, Value>>(&bytes).ok());
                match decoded {
                    Some(value) => visit(&value),
                    None => complete = false,
                }
            }
            _ => {}
        }
    }
    complete
}
