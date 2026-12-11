/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use muna::beta::adapters::Extra;
use muna::beta::anthropic::MessageCreateParams;
use muna::beta::openai::{
    ImageCreateParams, SpeechCreateParams, SpeechResponseFormat, TranscriptionCreateParams,
};
use muna::{Tensor, TensorData, Value};

use super::*;

#[derive(Clone, Copy, Debug)]
enum Api {
    Chat(bool),
    Messages(bool),
    Embeddings,
    Speech,
    Transcriptions,
    Generate,
    Edit,
    Depth,
    Model3D,
}

const APIS: &[Api] = &[
    Api::Chat(false),
    Api::Chat(true),
    Api::Messages(false),
    Api::Messages(true),
    Api::Embeddings,
    Api::Speech,
    Api::Transcriptions,
    Api::Generate,
    Api::Edit,
    Api::Depth,
    Api::Model3D,
];

impl Api {
    fn fixture(self) -> Arc<Transport> {
        let samples = |shape| {
            Value::Tensor(Tensor {
                data: TensorData::Float32(vec![0.0, 0.5]),
                shape,
            })
        };
        let (mut inputs, output, value) = match self {
            Self::Chat(_) | Self::Messages(_) => (
                json!([{"name":"conversation", "dtype":"list", "denotation":"openai.chat.completions.messages"}]),
                json!({"name":"chunk", "dtype":"dict", "schema":{"title":"ChatCompletionChunk"}}),
                chunk(
                    json!({"content":"Hello"}),
                    json!({"prompt_tokens":1, "completion_tokens":1, "total_tokens":2}),
                ),
            ),
            Self::Embeddings => (
                json!([{"name":"texts", "dtype":"list", "denotation":"openai.embeddings.texts"}]),
                json!({"name":"vectors", "dtype":"float32", "denotation":"embedding"}),
                samples(vec![1, 2]),
            ),
            Self::Speech => (
                json!([{"name":"text", "dtype":"string", "denotation":"openai.audio.speech.input"}]),
                json!({"name":"audio", "dtype":"float32", "denotation":"audio", "sampleRate":24000}),
                samples(vec![2]),
            ),
            Self::Transcriptions => (
                json!([{"name":"samples", "dtype":"float32", "denotation":"audio", "sampleRate":16000}]),
                json!({"name":"text", "dtype":"string"}),
                Value::String("Hello".into()),
            ),
            Self::Generate | Self::Edit | Self::Depth | Self::Model3D => {
                let mut inputs = json!([{"name":"caption", "dtype":"string", "denotation":"openai.images.prompt"}]);
                if !matches!(self, Self::Generate) {
                    inputs.as_array_mut().unwrap().push(json!({"name":"references", "dtype":"image_list", "denotation":"openai.chat.completions.images"}));
                }
                let (output, value) = match self {
                    Self::Depth => (json!({"name":"depth", "dtype":"array_list", "denotation":"depth_map"}),
                        Value::ArrayList(vec![Tensor {data:TensorData::Float32(vec![0.0, 0.5]), shape:vec![1,2]}])),
                    Self::Model3D => (json!({"name":"asset", "dtype":"binary", "denotation":"3d"}),
                        Value::Binary(b"ply\nformat binary_little_endian 1.0\nend_header\n".to_vec())),
                    _ => (json!({"name":"pictures", "dtype":"image_list"}), Value::Remote(serde_json::from_value(json!({
                        "dtype":"image_list", "data":[{"dtype":"image", "data":"data:image/png;base64,YWJj"}]
                    })).unwrap())),
                };
                (inputs, output, value)
            }
        };
        inputs
            .as_array_mut()
            .unwrap()
            .push(json!({"name":"custom_budget", "dtype":"int32", "min":1, "max":2047}));
        Transport::new(signature(inputs, json!([output])), vec![value])
    }

    async fn invoke(self, muna: &Muna, extra_body: Option<Extra>) -> Result<()> {
        let acceleration = Some(Acceleration::RemoteAuto);
        match self {
            Self::Chat(stream) => {
                let params = ChatCompletionCreateParams {
                    model: "@test/model".into(),
                    acceleration,
                    extra_body,
                    messages: serde_json::from_value(json!([{"role":"user", "content":"Hello"}]))
                        .unwrap(),
                    ..Default::default()
                };
                if stream {
                    let mut chunks = muna.beta.openai.chat.completions.stream(params).await?;
                    while let Some(chunk) = chunks.next().await {
                        chunk?;
                    }
                } else {
                    muna.beta.openai.chat.completions.create(params).await?;
                }
            }
            Self::Messages(stream) => {
                let params = MessageCreateParams {
                    model: "@test/model".into(),
                    acceleration,
                    extra_body,
                    max_tokens: 8,
                    messages: serde_json::from_value(json!([{"role":"user", "content":"Hello"}]))
                        .unwrap(),
                    ..Default::default()
                };
                if stream {
                    let mut events = muna.beta.anthropic.messages.stream(params).await?;
                    while let Some(event) = events.next().await {
                        event?;
                    }
                } else {
                    muna.beta.anthropic.messages.create(params).await?;
                }
            }
            Self::Embeddings => {
                muna.beta
                    .openai
                    .embeddings
                    .create(
                        vec!["Hello".into()],
                        "@test/model",
                        None,
                        None,
                        acceleration,
                        None,
                        extra_body.as_ref(),
                    )
                    .await?;
            }
            Self::Speech => {
                muna.beta
                    .openai
                    .audio
                    .speech
                    .create(SpeechCreateParams {
                        input: "Hello".into(),
                        model: "@test/model".into(),
                        acceleration,
                        extra_body,
                        response_format: Some(SpeechResponseFormat::Pcm),
                        ..Default::default()
                    })
                    .await?;
            }
            Self::Transcriptions => {
                muna.beta
                    .openai
                    .audio
                    .transcriptions
                    .create(TranscriptionCreateParams {
                        file: adapters::Audio {
                            samples: Tensor {
                                data: TensorData::Float32(vec![0.0; 16]),
                                shape: vec![16],
                            },
                            sample_rate: 16000,
                        }
                        .into(),
                        model: "@test/model".into(),
                        acceleration,
                        extra_body,
                        ..Default::default()
                    })
                    .await?;
            }
            Self::Generate => {
                muna.beta
                    .openai
                    .images
                    .generate(ImageCreateParams {
                        prompt: "Hello".into(),
                        model: "@test/model".into(),
                        acceleration,
                        extra_body,
                        ..Default::default()
                    })
                    .await?;
            }
            Self::Edit | Self::Depth | Self::Model3D => {
                muna.beta
                    .openai
                    .images
                    .edit(ImageEditParams {
                        image: vec![adapters::ImageInput::Encoded(vec![1, 2, 3])],
                        prompt: Some("Hello".into()),
                        model: "@test/model".into(),
                        acceleration,
                        extra_body,
                        ..Default::default()
                    })
                    .await?;
            }
        }
        Ok(())
    }
}

#[tokio::test]
async fn extra_body_reaches_every_beta_client_prediction_and_is_not_cached() {
    use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
    for api in APIS {
        let client = api.fixture();
        let muna = Muna::with_client(client.clone());
        for budget in [512, 777] {
            let extra = Extra::from_iter([("custom_budget".into(), json!(budget))]);
            api.invoke(&muna, Some(extra))
                .await
                .unwrap_or_else(|error| panic!("{api:?}: {error}"));
        }
        let requests = client.requests.lock().unwrap();
        assert_eq!(
            requests
                .iter()
                .filter(|r| r.path.starts_with("/predictors/"))
                .count(),
            1,
            "{api:?}"
        );
        let predictions: Vec<_> = requests
            .iter()
            .filter(|r| !r.path.starts_with("/predictors/"))
            .collect();
        assert_eq!(predictions.len(), 2, "{api:?}");
        for (request, expected) in predictions.iter().zip([512, 777]) {
            let body = request.body.as_ref().unwrap();
            assert!(body.get("extra_body").is_none());
            assert!(body["inputs"].get("extra_body").is_none());
            let argument = &body["inputs"]["custom_budget"];
            assert_eq!(argument["dtype"], "int32", "{api:?}");
            let (_, payload) = argument["data"].as_str().unwrap().split_once(',').unwrap();
            let encoded = BASE64.decode(payload).unwrap();
            let decoded = muna::c::Value::from_bytes(&encoded, "application/vnd.muna.tensor")
                .unwrap()
                .to_object()
                .unwrap();
            assert!(
                matches!(decoded, Value::Int(value) if value == expected),
                "{api:?}"
            );
        }
    }
}

#[tokio::test]
async fn invalid_extra_body_is_rejected_before_every_beta_client_prediction() {
    for api in APIS {
        let client = api.fixture();
        let muna = Muna::with_client(client.clone());
        for extra in [
            Json::Null,
            json!({}),
            json!({"custom_budget":2048}),
            json!({"custom_budget":true}),
            json!({"custom_budget":512, "unknown":1}),
            json!({"custom_budget":512, "model":"override"}),
        ] {
            let extra_body = extra.as_object().cloned();
            assert!(
                matches!(
                    api.invoke(&muna, extra_body).await,
                    Err(muna::MunaError::InvalidInput(_))
                ),
                "{api:?}"
            );
        }
        let requests = client.requests.lock().unwrap();
        assert_eq!(requests.len(), 1, "{api:?}");
        assert!(requests[0].path.starts_with("/predictors/"));
    }
}

#[tokio::test]
async fn absent_extra_body_preserves_optional_defaults_in_every_beta_client() {
    for api in APIS {
        let mut client = api.fixture();
        Arc::get_mut(&mut client)
            .unwrap()
            .signature
            .inputs
            .last_mut()
            .unwrap()
            .optional = Some(true);
        let muna = Muna::with_client(client.clone());
        api.invoke(&muna, None)
            .await
            .unwrap_or_else(|error| panic!("{api:?}: {error}"));
        let requests = client.requests.lock().unwrap();
        assert_eq!(requests.len(), 2, "{api:?}");
        assert!(requests[1].body.as_ref().unwrap()["inputs"]
            .get("custom_budget")
            .is_none());
    }
}
