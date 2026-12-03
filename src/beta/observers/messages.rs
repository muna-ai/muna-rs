/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use serde_json::Value;
use std::time::Duration;

use crate::beta::adapters::{
    ContentBlock, ContentBlockDelta, Message,
    RawMessageStreamEvent, Usage,
};
use crate::types::Prediction;

use super::_generation::{nonempty, Generation};
use super::{GenerationObservation, Observer, Outcome};

/// Observe native chat predictions or adapted Anthropic messages/events.
/// Muna's messages adapter consumes the same native chat chunks as completions.
pub struct AnthropicMessagesObserver {
    streaming: bool,
    generation: Generation,
    input_tokens: Option<u64>,
    cache_read: Option<u64>,
    cache_creation: Option<u64>,
    output_tokens: Option<u64>,
    adapted_usage: bool,
}

impl Default for AnthropicMessagesObserver {
    fn default() -> Self {
        Self::new(true)
    }
}

impl AnthropicMessagesObserver {
    /// Whether adapted JSON inputs are stream events. Raw predictions are
    /// always observed as a native stream, including for unary public requests.
    pub fn new(streaming: bool) -> Self {
        Self {
            streaming,
            generation: Generation::default(),
            input_tokens: None,
            cache_read: None,
            cache_creation: None,
            output_tokens: None,
            adapted_usage: false,
        }
    }

    pub fn backpressure(&mut self) {
        self.generation.backpressure();
    }

    fn usage(
        &mut self,
        input: Option<u64>,
        read: Option<u64>,
        creation: Option<u64>,
        output: Option<u64>,
    ) {
        self.adapted_usage = true;
        self.input_tokens = input.or(self.input_tokens);
        self.cache_read = read.or(self.cache_read);
        self.cache_creation = creation.or(self.cache_creation);
        self.output_tokens = output.or(self.output_tokens);
    }

    fn typed_usage(&mut self, usage: &Usage) {
        self.usage(
            usage.input_tokens,
            usage.cache_read_input_tokens,
            usage.cache_creation_input_tokens,
            Some(usage.output_tokens),
        );
    }

    pub fn finish(mut self, _: Duration, outcome: Outcome) -> GenerationObservation {
        // Anthropic's input_tokens excludes cache reads and cache creation.
        // Native OpenAI-shaped usage already includes these in prompt_tokens.
        if self.adapted_usage {
            let input = self
                .input_tokens
                .and_then(|input| input.checked_add(self.cache_read.unwrap_or(0)))
                .and_then(|input| input.checked_add(self.cache_creation.unwrap_or(0)));
            self.generation
                .usage(input, self.cache_read, self.output_tokens, false);
        }
        self.generation.finish("anthropic", outcome)
    }
}

impl Observer<Prediction> for AnthropicMessagesObserver {
    type Observation = GenerationObservation;

    fn observe(mut self, prediction: &Prediction, elapsed: Duration) -> Self {
        self.generation.prediction(prediction, elapsed);
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> GenerationObservation {
        self.finish(elapsed, outcome)
    }
}

impl Observer<Value> for AnthropicMessagesObserver {
    type Observation = GenerationObservation;

    fn observe(mut self, value: &Value, elapsed: Duration) -> Self {
        if let Some(usage) = value
            .pointer("/message/usage")
            .or_else(|| value.get("usage"))
        {
            self.usage(
                usage["input_tokens"].as_u64(),
                usage["cache_read_input_tokens"].as_u64(),
                usage["cache_creation_input_tokens"].as_u64(),
                usage["output_tokens"].as_u64(),
            );
        }
        if !self.streaming {
            return self;
        }
        self.generation.finished |= value["type"] == "message_stop"
            || value
                .pointer("/delta/stop_reason")
                .is_some_and(|reason| !reason.is_null());
        let content = match value["type"].as_str() {
            Some("content_block_start") => {
                let block = &value["content_block"];
                nonempty(&block["text"])
                    || nonempty(&block["thinking"])
                    || (block["type"] == "tool_use" && nonempty(&block["name"]))
            }
            Some("content_block_delta") => {
                let delta = &value["delta"];
                match delta["type"].as_str() {
                    Some("text_delta") => nonempty(&delta["text"]),
                    Some("thinking_delta") => nonempty(&delta["thinking"]),
                    Some("input_json_delta") => nonempty(&delta["partial_json"]),
                    _ => false,
                }
            }
            _ => false,
        };
        if content {
            self.generation.content(elapsed);
        }
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> GenerationObservation {
        self.finish(elapsed, outcome)
    }
}

impl Observer<RawMessageStreamEvent> for AnthropicMessagesObserver {
    type Observation = GenerationObservation;

    fn observe(mut self, event: &RawMessageStreamEvent, elapsed: Duration) -> Self {
        match event {
            RawMessageStreamEvent::MessageStart { message } => self.typed_usage(&message.usage),
            RawMessageStreamEvent::ContentBlockStart { content_block, .. } => {
                let present = match content_block {
                    ContentBlock::Text { text } => !text.is_empty(),
                    ContentBlock::Thinking { thinking, .. } => !thinking.is_empty(),
                    ContentBlock::ToolUse { name, .. } => !name.is_empty(),
                };
                if present {
                    self.generation.content(elapsed);
                }
            }
            RawMessageStreamEvent::ContentBlockDelta { delta, .. } => {
                let text = match delta {
                    ContentBlockDelta::TextDelta { text } => text,
                    ContentBlockDelta::ThinkingDelta { thinking } => thinking,
                    ContentBlockDelta::InputJsonDelta { partial_json } => partial_json,
                };
                if !text.is_empty() {
                    self.generation.content(elapsed);
                }
            }
            RawMessageStreamEvent::MessageDelta { delta, usage } => {
                self.typed_usage(usage);
                self.generation.finished |= delta.stop_reason.is_some();
            }
            RawMessageStreamEvent::MessageStop => self.generation.finished = true,
            _ => {}
        }
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> GenerationObservation {
        self.finish(elapsed, outcome)
    }
}

impl Observer<Message> for AnthropicMessagesObserver {
    type Observation = GenerationObservation;

    fn observe(mut self, message: &Message, _: Duration) -> Self {
        self.typed_usage(&message.usage);
        self
    }

    fn finish(self, elapsed: Duration, outcome: Outcome) -> GenerationObservation {
        self.finish(elapsed, outcome)
    }
}
