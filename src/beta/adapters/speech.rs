/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use std::collections::HashMap;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::c;
use crate::client::{MunaError, Result};
use crate::types::{Dtype, Parameter, Prediction, Signature, Value};

use super::audio::validate_samples;
use super::extra::{bind_extra_inputs, extra_parameters, Extra};
use super::{
    utils::{decode, get_parameter, parameter, result, FLOATS},
    Adapter,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpeechResponseFormat {
    #[default]
    Mp3,
    Opus,
    Aac,
    Flac,
    Wav,
    Pcm,
}

impl SpeechResponseFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mp3 => "mp3",
            Self::Opus => "opus",
            Self::Aac => "aac",
            Self::Flac => "flac",
            Self::Wav => "wav",
            Self::Pcm => "pcm",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpeechStreamFormat {
    #[default]
    Audio,
    Sse,
}

/// Encoded audio and measurement facts, independent of HTTP response construction.
#[derive(Debug)]
pub struct SpeechAdapterResponse {
    pub content: Vec<u8>,
    pub mime: String,
    /// Generated audio duration in seconds.
    pub duration: f64,
    /// Native predictor latency in milliseconds, excluding audio encoding and transport.
    pub latency: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct OpenAISpeechOptions {
    pub response_format: SpeechResponseFormat,
    pub stream_format: SpeechStreamFormat,
}

#[derive(Debug, Clone)]
pub struct OpenAISpeechAdapter {
    pub input: Parameter,
    pub voice: Option<Parameter>,
    pub output: usize,
    pub sample_rate: u32,
    pub speed: Option<Parameter>,
    pub instructions: Option<Parameter>,
    pub additional_parameters: HashMap<String, Parameter>,
}

impl OpenAISpeechAdapter {
    /// Returns `None` when the signature is incompatible or ambiguous.
    pub fn from_signature(signature: &Signature) -> Option<Self> {
        // Explicit prompt annotation opts in; voice and speed are independent
        // capabilities so fixed-voice predictors do not need a voice input.
        let input = parameter(
            &signature.inputs,
            &[Dtype::String],
            Some("openai.audio.speech.input"),
        )
        .ok()??;
        let voice = parameter(
            &signature.inputs,
            &[Dtype::String],
            Some("openai.audio.speech.voice"),
        )
        .ok()?;
        let speed = parameter(&signature.inputs, FLOATS, Some("openai.audio.speech.speed")).ok()?;
        let instructions = parameter(
            &signature.inputs,
            &[Dtype::String],
            Some("openai.audio.speech.instructions"),
        )
        .ok()?;
        // A wrong-typed or duplicate role is invalid even when optional.
        for (denotation, matched) in [
            ("openai.audio.speech.input", Some(&input)),
            ("openai.audio.speech.voice", voice.as_ref()),
            ("openai.audio.speech.speed", speed.as_ref()),
            ("openai.audio.speech.instructions", instructions.as_ref()),
        ] {
            let count = signature
                .inputs
                .iter()
                .filter(|parameter| parameter.denotation.as_deref() == Some(denotation))
                .count();
            if count > 1 || (count > 0 && matched.is_none()) {
                return None;
            }
        }
        let additional_parameters = extra_parameters(
            signature,
            &[
                ("openai.audio.speech.input", Some(&input)),
                ("openai.audio.speech.voice", voice.as_ref()),
                ("openai.audio.speech.speed", speed.as_ref()),
                ("openai.audio.speech.instructions", instructions.as_ref()),
            ],
            &["input", "voice", "speed", "instructions"],
        )?;
        // Audio output.
        let (output, audio) =
            get_parameter(&signature.outputs, &[Dtype::Float32], Some("audio")).ok()??;
        let sample_rate = audio.sample_rate.filter(|rate| *rate > 0)?;
        Some(Self {
            input,
            voice,
            output,
            sample_rate,
            speed,
            instructions,
            additional_parameters,
        })
    }

    /// Map annotated roles to predictor input names. Omitted optional inputs
    /// retain the predictor's defaults; unsupported delivery text is rejected.
    pub fn inputs(
        &self,
        input: String,
        voice: Option<String>,
        speed: Option<f64>,
        instructions: Option<String>,
        extra: Option<&Extra>,
    ) -> Result<HashMap<String, Value>> {
        let mut inputs = HashMap::from([(self.input.name.clone(), Value::String(input))]);
        if let Some(parameter) = &self.instructions {
            if let Some(instructions) = instructions {
                inputs.insert(parameter.name.clone(), Value::String(instructions));
            } else if parameter.optional != Some(true) {
                return Err(MunaError::InvalidInput(
                    "This speech predictor requires instructions".into(),
                ));
            }
        } else if instructions.is_some_and(|value| !value.trim().is_empty()) {
            return Err(MunaError::InvalidInput(
                "This speech predictor does not support instructions".into(),
            ));
        }
        if let Some(parameter) = &self.voice {
            if let Some(voice) = voice {
                inputs.insert(parameter.name.clone(), Value::String(voice));
            } else if parameter.optional != Some(true) {
                return Err(MunaError::InvalidInput(
                    "This speech predictor requires a voice".into(),
                ));
            }
        }
        if let Some(parameter) = &self.speed {
            let speed = speed.unwrap_or(1.0);
            inputs.insert(
                parameter.name.clone(),
                if parameter.dtype == Some(Dtype::Float64) {
                    Value::Double(speed)
                } else {
                    Value::Float(speed as f32)
                },
            );
        }
        bind_extra_inputs(inputs, extra, &self.additional_parameters)
    }

    fn response(
        &self,
        audio: &Value,
        format: SpeechResponseFormat,
        latency: Option<f64>,
    ) -> Result<SpeechAdapterResponse> {
        let samples = match audio {
            Value::Tensor(samples) => samples,
            _ => {
                return Err(MunaError::Prediction(
                    "Speech predictor did not return an audio tensor.".into(),
                ))
            }
        };
        let frames =
            validate_samples(samples).map_err(|error| MunaError::Prediction(error.to_string()))?;
        if self.sample_rate == 0 {
            return Err(MunaError::Prediction(
                "Speech audio must have a positive sample rate.".into(),
            ));
        }
        let duration = frames as f64 / self.sample_rate as f64;
        let (content, content_type) = if format == SpeechResponseFormat::Pcm {
            let channels = samples.shape.get(1).copied().unwrap_or(1);
            let content_type = format!(
                "audio/pcm;rate={};channels={channels};encoding=float;bits=32",
                self.sample_rate
            );
            let crate::types::TensorData::Float32(data) = &samples.data else {
                unreachable!()
            };
            (
                data.iter().flat_map(|value| value.to_ne_bytes()).collect(),
                content_type,
            )
        } else {
            let content_type = format!("audio/{};rate={}", format.as_str(), self.sample_rate);
            let content = c::Value::from_object(&Value::Tensor(samples.clone()))?
                .serialize(Some(&content_type))?;
            (content, content_type)
        };
        Ok(SpeechAdapterResponse {
            content,
            mime: content_type,
            duration,
            latency,
        })
    }
}

#[async_trait]
impl Adapter for OpenAISpeechAdapter {
    type Source = Prediction;
    type Options = OpenAISpeechOptions;
    type Response = SpeechAdapterResponse;

    fn kind(&self) -> &'static str {
        "openai.audio.speech.create"
    }

    async fn adapt(
        &self,
        prediction: Prediction,
        options: Option<Self::Options>,
    ) -> Result<Self::Response> {
        let options = options.unwrap_or_default();
        if options.stream_format != SpeechStreamFormat::Audio {
            return Err(MunaError::InvalidInput(
                "Only the audio speech stream format is supported".into(),
            ));
        }
        let audio = decode(result(&prediction, self.output)?, Dtype::Float32).await?;
        self.response(&audio, options.response_format, prediction.latency)
    }
}
