/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use serde::Serialize;
use std::time::Duration;

/// A functional fold over an observed type, independent of its transport.
/// Elapsed time is measured from the same request origin on every call.
pub trait Observer<T>: Sized {
    type Observation: Observation;

    fn observe(self, value: &T, elapsed: Duration) -> Self;
    fn finish(self, elapsed: Duration, outcome: Outcome) -> Self::Observation;
}

/// Numeric facts from a single observer. Storage schemas belong to consumers.
pub trait Observation: Serialize {
    fn kind(&self) -> &'static str;
}

/// How consumption ended. Dropped or cancelled streams are incomplete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Completed,
    Failed,
    Incomplete,
}
