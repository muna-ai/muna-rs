/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use super::{Observation, Observer, Outcome};
use serde::Serialize;
use serde_json::Value;
use std::time::Duration;

use crate::beta::adapters::ImageResponse;

/// Counts output images without inspecting or retaining pixel/base64 data.
#[derive(Default, Debug)]
pub struct OpenAIImagesObserver {
    output_count: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ImageObservation {
    pub output_count: Option<u64>,
}

impl Observation for ImageObservation {
    fn kind(&self) -> &'static str {
        "images"
    }
}

impl OpenAIImagesObserver {
    pub fn finish(self, _: Duration, _: Outcome) -> ImageObservation {
        ImageObservation {
            output_count: self.output_count,
        }
    }
}

impl Observer<ImageResponse> for OpenAIImagesObserver {
    type Observation = ImageObservation;

    fn observe(mut self, value: &ImageResponse, _: Duration) -> Self {
        self.output_count = value
            .data
            .as_ref()
            .map(|images| images.len() as u64)
            .or(self.output_count);
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> ImageObservation {
        self.finish(elapsed, outcome)
    }
}

impl Observer<Value> for OpenAIImagesObserver {
    type Observation = ImageObservation;

    fn observe(mut self, value: &Value, _: Duration) -> Self {
        self.output_count = value["data"]
            .as_array()
            .map(|images| images.len() as u64)
            .or(self.output_count);
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> ImageObservation {
        self.finish(elapsed, outcome)
    }
}
