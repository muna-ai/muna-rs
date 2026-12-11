/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use std::collections::HashMap;

use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use serde::{Deserialize, Serialize};

use crate::client::{MunaError, Result};
use crate::types::{Dtype, Parameter, Prediction, Signature, Value};

use super::extra::{bind_extra_inputs, extra_parameters, Extra};
use super::{
    utils::{decode, get_parameter, output, parameter, result, INTEGERS},
    Adapter,
};

/// One embedding input. Image data URLs may be passed as ordinary strings;
/// content parts additionally allow explicit text and remote image URLs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    String(String),
    Part(EmbeddingContentPart),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum EmbeddingContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    Image { image_url: EmbeddingImageUrl },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingImageUrl {
    pub url: String,
    pub detail: Option<String>,
}

impl From<String> for EmbeddingInput {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for EmbeddingInput {
    fn from(value: &str) -> Self {
        Self::String(value.into())
    }
}

/// Request input accepted by both the SDK and HTTP handlers.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInputs {
    One(EmbeddingInput),
    Many(Vec<EmbeddingInput>),
}

impl EmbeddingInputs {
    pub fn into_vec(self) -> Vec<EmbeddingInput> {
        match self {
            Self::One(input) => vec![input],
            Self::Many(inputs) => inputs,
        }
    }
}

/// Embedding data, either as float values or base64-encoded bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingData {
    Float(Vec<f32>),
    Base64(String),
}

/// Embedding vector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Embedding {
    /// Object type, always `embedding`.
    pub object: String,
    /// Embedding vector as float values or a base64-encoded string.
    pub embedding: EmbeddingData,
    /// Index of the embedding in the response list.
    pub index: usize,
}

/// Usage information for an embedding request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    /// Number of tokens in the input prompt.
    pub prompt_tokens: u64,
    /// Total number of tokens used in the request.
    pub total_tokens: u64,
}

/// Response from creating embeddings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingCreateResponse {
    pub object: String,
    pub model: String,
    pub data: Vec<Embedding>,
    pub usage: EmbeddingUsage,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EncodingFormat {
    #[default]
    Float,
    Base64,
}

#[derive(Debug, Clone, Default)]
pub struct OpenAIEmbeddingsOptions {
    pub encoding_format: EncodingFormat,
}

/// Annotated text/image inputs and a float32 embedding matrix with optional token usage.
#[derive(Debug, Clone)]
pub struct OpenAIEmbeddingsAdapter {
    pub input: Option<Parameter>,
    pub images: Option<Parameter>,
    pub output: usize,
    pub dimensions: Option<Parameter>,
    pub usage: Option<usize>,
    pub additional_parameters: HashMap<String, Parameter>,
}

impl OpenAIEmbeddingsAdapter {
    /// Returns `None` when the signature is incompatible or ambiguous.
    pub fn from_signature(signature: &Signature) -> Option<Self> {
        // Text input.
        let input = parameter(
            &signature.inputs,
            &[Dtype::List],
            Some("openai.embeddings.texts"),
        )
        .ok()?;
        let images = parameter(
            &signature.inputs,
            &[Dtype::ImageList],
            Some("openai.embeddings.images"),
        )
        .ok()?;
        if input.is_none() && images.is_none() {
            return None;
        }
        // Matryoshka dimensions.
        let dimensions =
            parameter(&signature.inputs, INTEGERS, Some("openai.embeddings.dims")).ok()?;
        let additional_parameters = extra_parameters(
            signature,
            &[
                ("openai.embeddings.texts", input.as_ref()),
                ("openai.embeddings.images", images.as_ref()),
                ("openai.embeddings.dims", dimensions.as_ref()),
            ],
            &["input", "dimensions"],
        )?;
        // Embedding matrix and optional token usage.
        let (output, _) =
            get_parameter(&signature.outputs, &[Dtype::Float32], Some("embedding")).ok()??;
        let usage = output_usage(signature).ok()?;
        Some(Self {
            input,
            images,
            output,
            dimensions,
            usage,
            additional_parameters,
        })
    }

    pub fn inputs(
        &self,
        input: Vec<EmbeddingInput>,
        dimensions: Option<i32>,
        extra: Option<&Extra>,
    ) -> Result<HashMap<String, Value>> {
        if input.is_empty() {
            return Err(MunaError::InvalidInput(
                "input must contain at least one item".into(),
            ));
        }
        let mut texts = Vec::new();
        let mut images = Vec::new();
        for item in input {
            let url = match item {
                EmbeddingInput::String(text) if text.starts_with("data:image/") => text,
                EmbeddingInput::String(text)
                | EmbeddingInput::Part(EmbeddingContentPart::Text { text }) => {
                    texts.push(serde_json::Value::String(text));
                    continue;
                }
                EmbeddingInput::Part(EmbeddingContentPart::Image { image_url }) => image_url.url,
            };
            if self.images.is_none() {
                return Err(MunaError::InvalidInput(
                    "This predictor does not support image input".into(),
                ));
            }
            images.push(decode_image(&url)?);
        }
        if !texts.is_empty() && self.input.is_none() {
            return Err(MunaError::InvalidInput(
                "This predictor does not support text input".into(),
            ));
        }
        if !images.is_empty() && self.images.is_none() {
            return Err(MunaError::InvalidInput(
                "This predictor does not support image input".into(),
            ));
        }
        let mut inputs = HashMap::new();
        // Empty modalities remain bound, leaving mutual exclusivity or joint
        // text/image semantics to the predictor rather than this adapter.
        if let Some(parameter) = &self.input {
            inputs.insert(parameter.name.clone(), Value::List(texts));
        }
        if let Some(parameter) = &self.images {
            inputs.insert(parameter.name.clone(), Value::ImageList(images));
        }
        if let (Some(parameter), Some(dimensions)) = (&self.dimensions, dimensions) {
            inputs.insert(parameter.name.clone(), Value::Int(dimensions));
        }
        bind_extra_inputs(inputs, extra, &self.additional_parameters)
    }
}

/// Adapters own base64 and codec decoding; prediction receives native pixels.
fn decode_image(url: &str) -> Result<crate::types::Image> {
    let (header, payload) = url.split_once(',').ok_or_else(|| {
        MunaError::InvalidInput(
            "Image inputs must be base64 image data URLs; inline remote URLs before binding".into(),
        )
    })?;
    if !header.starts_with("data:image/") || !header.ends_with(";base64") {
        return Err(MunaError::InvalidInput(
            "Image inputs must be base64 image data URLs; inline remote URLs before binding".into(),
        ));
    }
    let encoded = BASE64.decode(payload).map_err(|error| {
        MunaError::InvalidInput(format!("Cannot decode embedding image base64: {error}"))
    })?;
    match crate::c::Value::from_bytes(&encoded, "image/*")
        .and_then(|value| value.to_object())
        .map_err(|error| {
            MunaError::InvalidInput(format!("Cannot decode embedding image: {error}"))
        })? {
        Value::Image(image) => Ok(image),
        _ => Err(MunaError::InvalidInput(
            "Embedding image did not decode to pixels".into(),
        )),
    }
}

fn output_usage(signature: &Signature) -> Result<Option<usize>> {
    output(signature, &[Dtype::Dict], "Usage")
}

#[async_trait]
impl Adapter for OpenAIEmbeddingsAdapter {
    type Source = Prediction;
    type Options = OpenAIEmbeddingsOptions;
    type Response = EmbeddingCreateResponse;

    fn kind(&self) -> &'static str {
        "openai.embeddings.create"
    }

    async fn adapt(
        &self,
        prediction: Prediction,
        options: Option<Self::Options>,
    ) -> Result<Self::Response> {
        let options = options.unwrap_or_default();
        let Value::Tensor(matrix) =
            decode(result(&prediction, self.output)?, Dtype::Float32).await?
        else {
            return Err(MunaError::Prediction(
                "Embeddings output must be a float32 matrix".into(),
            ));
        };
        let crate::types::TensorData::Float32(values) = matrix.data else {
            return Err(MunaError::Prediction(
                "Embeddings output must be a float32 matrix".into(),
            ));
        };
        let [rows, columns] = matrix.shape.as_slice() else {
            return Err(MunaError::Prediction(
                "Embeddings output must have two dimensions".into(),
            ));
        };
        let rows = usize::try_from(*rows)
            .map_err(|_| MunaError::Prediction("Invalid embedding shape".into()))?;
        let columns = usize::try_from(*columns)
            .map_err(|_| MunaError::Prediction("Invalid embedding shape".into()))?;
        if rows.checked_mul(columns) != Some(values.len()) {
            return Err(MunaError::Prediction(
                "Embedding shape does not match its data".into(),
            ));
        }
        let usage = match self.usage {
            Some(index) => {
                let Value::Dict(usage) = decode(result(&prediction, index)?, Dtype::Dict).await?
                else {
                    return Err(MunaError::Prediction("Invalid embedding usage".into()));
                };
                serde_json::from_value(serde_json::Value::Object(usage))?
            }
            None => EmbeddingUsage {
                prompt_tokens: 0,
                total_tokens: 0,
            },
        };
        let data = (0..rows)
            .map(|index| {
                let vector = &values[index * columns..(index + 1) * columns];
                let embedding = match options.encoding_format {
                    EncodingFormat::Float => EmbeddingData::Float(vector.to_vec()),
                    // OpenAI expects raw little-endian float32 bytes, not an NPZ archive.
                    EncodingFormat::Base64 => EmbeddingData::Base64(
                        BASE64.encode(
                            vector
                                .iter()
                                .flat_map(|value| value.to_le_bytes())
                                .collect::<Vec<_>>(),
                        ),
                    ),
                };
                Embedding {
                    object: "embedding".into(),
                    embedding,
                    index,
                }
            })
            .collect();
        Ok(EmbeddingCreateResponse {
            object: "list".into(),
            model: prediction.tag,
            data,
            usage,
        })
    }
}
