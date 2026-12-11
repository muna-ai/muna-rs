/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use std::collections::HashMap;

use muna::beta::adapters::chat::ChatInputs;
use muna::beta::adapters::*;
use muna::{Image, MunaError, Signature, Tensor, TensorData, Value};
use serde_json::json;

use super::common::signature;

type Prepared = muna::client::Result<HashMap<String, Value>>;

fn check_extra(mut signature: Signature, prepare: impl Fn(&Signature, Option<&Extra>) -> Prepared) {
    signature.inputs.extend(
        serde_json::from_value::<Vec<_>>(json!([
            {"name":"custom_budget", "dtype":"int32", "min":1, "max":2047},
            {"name":"custom_flag", "dtype":"bool", "optional":true}
        ]))
        .unwrap(),
    );
    assert!(
        matches!(prepare(&signature, None), Err(MunaError::InvalidInput(message)) if message.contains("custom_budget"))
    );
    let mut extra = json!({"custom_budget":512}).as_object().unwrap().clone();
    let output = prepare(&signature, Some(&extra)).unwrap();
    assert!(
        matches!(&output["custom_budget"], Value::Tensor(Tensor {data: TensorData::Int32(values), shape}) if values == &[512] && shape.is_empty())
    );
    assert!(!output.contains_key("custom_flag"));
    extra.insert("custom_flag".into(), json!(false));
    assert!(matches!(
        prepare(&signature, Some(&extra)).unwrap()["custom_flag"],
        Value::Bool(false)
    ));
    for invalid in [
        "unknown",
        signature.inputs[0].name.as_str(),
        "model",
        "devices",
    ] {
        extra.insert(invalid.into(), json!("override"));
        assert!(
            matches!(
                prepare(&signature, Some(&extra)),
                Err(MunaError::InvalidInput(_))
            ),
            "{invalid}"
        );
        extra.remove(invalid);
    }
}

fn image() -> ImageInput {
    ImageInput::Pixels(Image {
        data: vec![0; 3],
        width: 1,
        height: 1,
        channels: 3,
    })
}

#[test]
fn extras_work_across_all_ten_adapters_and_both_chat_binding_apis() {
    let chat = signature(
        json!([{"name":"conversation", "dtype":"list", "denotation":"openai.chat.completions.messages"}]),
        json!([{"name":"chunk", "dtype":"dict", "schema":{"title":"ChatCompletionChunk"}}]),
    );
    check_extra(chat.clone(), |s, extra| {
        let params = serde_json::from_value(
            json!({"model":"@test/model", "messages":[{"role":"user", "content":"Hello"}]}),
        )
        .unwrap();
        OpenAICompletionsAdapter::from_signature(s)
            .unwrap()
            .inputs(&params, extra)
    });
    check_extra(chat.clone(), |s, extra| {
        let params = serde_json::from_value(json!({"model":"@test/model", "max_tokens":8, "messages":[{"role":"user", "content":"Hello"}]})).unwrap();
        AnthropicMessagesAdapter::from_signature(s)
            .unwrap()
            .inputs(&params, extra)
    });
    check_extra(chat.clone(), |s, extra| {
        OpenAICompletionsAdapter::from_signature(s)
            .unwrap()
            .bind_inputs(
                ChatInputs {
                    messages: vec![json!({"role":"user", "content":"Hello"})],
                    ..Default::default()
                },
                extra,
            )
    });
    check_extra(chat, |s, extra| {
        AnthropicMessagesAdapter::from_signature(s)
            .unwrap()
            .bind_inputs(
                ChatInputs {
                    messages: vec![json!({"role":"user", "content":"Hello"})],
                    ..Default::default()
                },
                extra,
            )
    });
    check_extra(
        signature(
            json!([{"name":"texts", "dtype":"list", "denotation":"openai.embeddings.texts"}]),
            json!([{"name":"vectors", "dtype":"float32", "denotation":"embedding"}]),
        ),
        |s, extra| {
            OpenAIEmbeddingsAdapter::from_signature(s).unwrap().inputs(
                vec!["Hello".into()],
                None,
                extra,
            )
        },
    );
    let generation = signature(
        json!([{"name":"caption", "dtype":"string", "denotation":"openai.images.prompt"}]),
        json!([{"name":"pictures", "dtype":"image_list"}]),
    );
    check_extra(generation.clone(), |s, extra| {
        OpenAIImageGenerationAdapter::from_signature(s)
            .unwrap()
            .inputs("Hello".into(), None, None, None, extra)
    });
    let mut editing = generation;
    editing.inputs.push(serde_json::from_value(json!({"name":"references", "dtype":"image_list", "denotation":"openai.chat.completions.images"})).unwrap());
    check_extra(editing.clone(), |s, extra| {
        OpenAIImageEditAdapter::from_signature(s).unwrap().inputs(
            vec![image()],
            Some("Hello".into()),
            None,
            None,
            None,
            extra,
        )
    });
    let mut depth = editing.clone();
    depth.outputs = serde_json::from_value(
        json!([{"name":"depth", "dtype":"array_list", "denotation":"depth_map"}]),
    )
    .unwrap();
    check_extra(depth, |s, extra| {
        OpenAIDepthAdapter::from_signature(s).unwrap().inputs(
            vec![image()],
            Some("Hello".into()),
            None,
            None,
            None,
            extra,
        )
    });
    editing.outputs =
        serde_json::from_value(json!([{"name":"asset", "dtype":"binary", "denotation":"3d"}]))
            .unwrap();
    check_extra(editing, |s, extra| {
        OpenAIModel3DAdapter::from_signature(s).unwrap().inputs(
            vec![image()],
            Some("Hello".into()),
            None,
            None,
            None,
            extra,
        )
    });
    check_extra(
        signature(
            json!([{"name":"text", "dtype":"string", "denotation":"openai.audio.speech.input"}]),
            json!([{"name":"audio", "dtype":"float32", "denotation":"audio", "sampleRate":24000}]),
        ),
        |s, extra| {
            OpenAISpeechAdapter::from_signature(s).unwrap().inputs(
                "Hello".into(),
                None,
                None,
                None,
                extra,
            )
        },
    );
    check_extra(
        signature(
            json!([{"name":"samples", "dtype":"float32", "denotation":"audio", "sampleRate":16000}]),
            json!([{"name":"text", "dtype":"string"}]),
        ),
        |s, extra| {
            OpenAITranscriptionsAdapter::from_signature(s)
                .unwrap()
                .inputs(
                    Audio {
                        samples: Tensor {
                            data: TensorData::Float32(vec![0.; 16]),
                            shape: vec![16],
                        },
                        sample_rate: 16000,
                    }
                    .into(),
                    None,
                    None,
                    None,
                    extra,
                )
        },
    );
    check_extra(
        signature(
            json!([{"name":"context", "dtype":"list", "denotation":"typesafe.systemone.state"},
               {"name":"questions", "dtype":"dict", "denotation":"typesafe.systemone.questions"}]),
            json!([{"name":"response", "dtype":"dict", "schema":{"title":"SystemOneResponse"}}]),
        ),
        |s, extra| {
            TypeSafeSystemOneAdapter::from_signature(s).unwrap().inputs(
                json!("Hello"),
                &serde_json::from_value(json!({"ready":{"type":"noul", "instructions":"Ready?"}}))
                    .unwrap(),
                extra,
            )
        },
    );
}

#[test]
fn omitted_protocol_aliases_cannot_be_bound_through_extra() {
    let signature = signature(
        json!([
            {"name":"text", "dtype":"string", "denotation":"openai.audio.speech.input"},
            {"name":"delivery", "dtype":"string", "optional":true, "denotation":"openai.audio.speech.instructions"}
        ]),
        json!([{"name":"audio", "dtype":"float32", "denotation":"audio", "sampleRate":24000}]),
    );
    let adapter = OpenAISpeechAdapter::from_signature(&signature).unwrap();
    for name in ["delivery", "input", "voice", "speed", "instructions"] {
        let extra = Extra::from_iter([(name.into(), json!("override"))]);
        assert!(adapter
            .inputs("Hello".into(), None, None, None, Some(&extra))
            .is_err());
    }
}
