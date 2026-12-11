/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use muna::beta::adapters::*;
use muna::{Dtype, Tensor, TensorData, Value};
use serde_json::json;

use super::common::*;

fn transcription_signature(dtype: &str, usage: bool) -> muna::Signature {
    let mut outputs = vec![json!({"name":"text", "dtype":"string"})];
    if usage {
        outputs.push(json!({
            "name": "usage",
            "dtype": "dict",
            "schema": {
                "title": "Usage"
            }
        }));
    }
    signature(
        json!([
            {
                "name": "samples",
                "dtype": dtype,
                "denotation": "audio",
                "sampleRate": 16000
            },
            {
                "name": "hint",
                "dtype": "string",
                "optional": true,
                "denotation": "openai.audio.transcriptions.prompt"
            }
        ]),
        json!(outputs),
    )
}

#[test]
fn transcription_duration_counts_frames_for_both_input_shapes() {
    for dtype in ["float32", "array_list"] {
        let adapter =
            OpenAITranscriptionsAdapter::from_signature(&transcription_signature(dtype, false))
                .unwrap();
        let inputs = adapter
            .inputs(
                Audio {
                    samples: Tensor {
                        data: TensorData::Float32(vec![0.; 48000]),
                        shape: vec![24000, 2],
                    },
                    sample_rate: 16000,
                }
                .into(),
                None,
                Some("hint".into()),
                None,
                None,
            )
            .unwrap();
        assert_eq!(adapter.duration(&inputs).unwrap(), 1.5);
        assert!(matches!(&inputs["hint"], Value::String(value) if value == "hint"));
        if dtype == "array_list" {
            assert!(matches!(&inputs["samples"], Value::ArrayList(values) if values.len() == 1));
        }
    }
}

#[tokio::test]
async fn transcription_prefers_returned_usage_over_duration_or_latency() {
    let adapter =
        OpenAITranscriptionsAdapter::from_signature(&transcription_signature("float32", true))
            .unwrap();
    for usage in [
        json!({"type":"duration", "seconds":12.5}),
        json!({
            "type": "tokens",
            "input_tokens": 20,
            "output_tokens": 2,
            "total_tokens": 22,
            "input_token_details": {
                "audio_tokens": 18,
                "text_tokens": 2
            }
        }),
    ] {
        let mut prediction = prediction(vec![
            Value::String("Hello".into()),
            remote(Dtype::Dict, usage.clone()),
        ]);
        prediction.latency = Some(9999.);
        let response = adapter
            .adapt(
                prediction,
                Some(OpenAITranscriptionsOptions { duration: Some(1.) }),
            )
            .await
            .unwrap();
        assert_eq!(serde_json::to_value(response.usage).unwrap(), usage);
    }
}

#[tokio::test]
async fn transcription_without_usage_requires_valid_input_duration() {
    let adapter =
        OpenAITranscriptionsAdapter::from_signature(&transcription_signature("array_list", false))
            .unwrap();
    let response = adapter
        .adapt(
            prediction(vec![Value::String("Hello".into())]),
            Some(OpenAITranscriptionsOptions {
                duration: Some(2.5),
            }),
        )
        .await
        .unwrap();
    assert_eq!(
        response.usage,
        TranscriptionUsage::Duration { seconds: 2.5 }
    );
    assert!(adapter
        .adapt(prediction(vec![Value::String("Hello".into())]), None)
        .await
        .is_err());
    for duration in [f64::NAN, -1., f64::INFINITY] {
        assert!(adapter
            .adapt(
                prediction(vec![Value::String("Hello".into())]),
                Some(OpenAITranscriptionsOptions {
                    duration: Some(duration)
                })
            )
            .await
            .is_err());
    }
}

#[tokio::test]
async fn speech_binds_annotated_roles_and_encodes_pcm_and_wav() {
    let signature = signature(
        json!([
            {
                "name": "speaker",
                "dtype": "string",
                "denotation": "openai.audio.speech.voice"
            },
            {
                "name": "text",
                "dtype": "string",
                "denotation": "openai.audio.speech.input"
            },
            {
                "name": "speed",
                "dtype": "float64",
                "optional": true,
                "denotation": "openai.audio.speech.speed"
            }
        ]),
        json!([
            {
                "name": "metadata",
                "dtype": "dict"
            },
            {
                "name": "audio",
                "dtype": "float32",
                "denotation": "audio",
                "sampleRate": 16000
            }
        ]),
    );
    let adapter = OpenAISpeechAdapter::from_signature(&signature).unwrap();
    let inputs = adapter
        .inputs("Hello".into(), Some("alloy".into()), None, None, None)
        .unwrap();
    assert!(matches!(&inputs["text"], Value::String(text) if text == "Hello"));
    assert!(matches!(&inputs["speaker"], Value::String(text) if text == "alloy"));
    assert!(matches!(&inputs["speed"], Value::Double(1.)));
    for response_format in [SpeechResponseFormat::Pcm, SpeechResponseFormat::Wav] {
        let result = Value::Tensor(Tensor {
            shape: vec![2, 2],
            data: TensorData::Float32(vec![0., 0.5, -0.5, 1.]),
        });
        let mut prediction = prediction(vec![Value::Null, result]);
        prediction.latency = Some(250.0);
        let response = adapter
            .adapt(
                prediction,
                Some(OpenAISpeechOptions {
                    response_format,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let SpeechAdapterResponse {
            content,
            mime,
            duration,
            latency,
        } = response;
        assert_eq!(duration, 2.0 / 16000.0);
        assert_eq!(latency, Some(250.0));
        if response_format == SpeechResponseFormat::Pcm {
            assert_eq!(content.len(), 16);
            assert_eq!(
                mime,
                "audio/pcm;rate=16000;channels=2;encoding=float;bits=32"
            );
        } else {
            assert!(content.starts_with(b"RIFF"));
            assert_eq!(mime, "audio/wav;rate=16000");
        }
    }
}

#[test]
fn audio_signatures_reject_ambiguous_and_missing_sample_rates() {
    let mut signature = transcription_signature("float32", false);
    signature.inputs[0].sample_rate = None;
    assert!(OpenAITranscriptionsAdapter::from_signature(&signature).is_none());
    signature.inputs[0].sample_rate = Some(16000);
    signature.outputs.push(signature.outputs[0].clone());
    assert!(OpenAITranscriptionsAdapter::from_signature(&signature).is_none());
}

fn speech_signature() -> muna::Signature {
    signature(
        json!([
            {"name":"utterance", "dtype":"string", "denotation":"openai.audio.speech.input"},
            {"name":"speaker", "dtype":"string", "optional":true, "denotation":"openai.audio.speech.voice"},
            {"name":"rate", "dtype":"float32", "optional":true, "denotation":"openai.audio.speech.speed"},
            {"name":"delivery", "dtype":"string", "optional":true, "denotation":"openai.audio.speech.instructions"}
        ]),
        json!([{"name":"waveform", "dtype":"float32", "denotation":"audio", "sampleRate":24000}]),
    )
}

#[test]
fn speech_maps_explicit_roles_and_retains_optional_defaults() {
    let signature = speech_signature();
    let original = serde_json::to_value(&signature).unwrap();
    let adapter = OpenAISpeechAdapter::from_signature(&signature).unwrap();
    let inputs = adapter
        .inputs(
            "Hello".into(),
            Some("S0".into()),
            Some(1.25),
            Some("Speak calmly.".into()),
            None,
        )
        .unwrap();
    assert!(matches!(&inputs["utterance"], Value::String(value) if value == "Hello"));
    assert!(matches!(&inputs["speaker"], Value::String(value) if value == "S0"));
    assert!(matches!(&inputs["rate"], Value::Float(value) if *value == 1.25));
    assert!(matches!(&inputs["delivery"], Value::String(value) if value == "Speak calmly."));
    let defaults = adapter
        .inputs("Hello".into(), None, None, None, None)
        .unwrap();
    assert!(!defaults.contains_key("speaker"));
    assert!(!defaults.contains_key("delivery"));
    assert!(matches!(&defaults["rate"], Value::Float(value) if *value == 1.));
    assert_eq!(serde_json::to_value(&signature).unwrap(), original);
}

#[test]
fn speech_requires_opt_in_and_rejects_unsupported_required_inputs() {
    let mut signature = speech_signature();
    signature.inputs[0].denotation = None;
    assert!(OpenAISpeechAdapter::from_signature(&signature).is_none());
    let mut signature = speech_signature();
    signature
        .inputs
        .push(serde_json::from_value(json!({"name":"reference_audio", "dtype":"binary"})).unwrap());
    assert!(OpenAISpeechAdapter::from_signature(&signature).is_none());
}

#[test]
fn speech_rejects_optional_duplicate_roles_and_wrong_types() {
    for index in 0..4 {
        let mut duplicate = speech_signature();
        let mut parameter = duplicate.inputs[index].clone();
        parameter.name = "duplicate".into();
        parameter.optional = Some(true);
        duplicate.inputs.push(parameter);
        assert!(OpenAISpeechAdapter::from_signature(&duplicate).is_none());
        let mut wrong_type = speech_signature();
        wrong_type.inputs[index].dtype = Some(Dtype::Bool);
        wrong_type.inputs[index].optional = Some(true);
        assert!(OpenAISpeechAdapter::from_signature(&wrong_type).is_none());
    }
}

#[test]
fn speech_supports_fixed_voices_and_rejects_unsupported_instructions() {
    let mut signature = speech_signature();
    signature.inputs.truncate(1);
    let adapter = OpenAISpeechAdapter::from_signature(&signature).unwrap();
    assert!(adapter.voice.is_none());
    let inputs = adapter
        .inputs("Hello".into(), None, None, None, None)
        .unwrap();
    assert_eq!(inputs.len(), 1);
    for instructions in ["", "   "] {
        assert!(adapter
            .inputs("Hello".into(), None, None, Some(instructions.into()), None)
            .is_ok());
    }
    assert!(matches!(
        adapter.inputs("Hello".into(), None, None, Some("Speak calmly.".into()), None),
        Err(muna::MunaError::InvalidInput(message)) if message.contains("does not support instructions")
    ));
}

#[test]
fn speech_requires_values_for_declared_required_controls() {
    for index in [1, 3] {
        let mut signature = speech_signature();
        signature.inputs[index].optional = Some(false);
        let adapter = OpenAISpeechAdapter::from_signature(&signature).unwrap();
        assert!(matches!(
            adapter.inputs("Hello".into(), None, None, None, None),
            Err(muna::MunaError::InvalidInput(_))
        ));
        assert!(adapter
            .inputs(
                "Hello".into(),
                Some("S0".into()),
                None,
                Some("Speak calmly.".into()),
                None,
            )
            .is_ok());
    }
}

#[tokio::test]
async fn speech_observer_uses_decoded_frames_and_native_latency() {
    use muna::beta::observers::{Observer, OpenAISpeechObserver, Outcome};
    use std::time::Duration;

    for sample_rate in [8000, 16000] {
        for channels in [1, 2] {
            let signature = signature(
                json!([{"name":"text", "dtype":"string", "denotation":"openai.audio.speech.input"}]),
                json!([{"name":"audio", "dtype":"float32", "denotation":"audio", "sampleRate":sample_rate}]),
            );
            let adapter = OpenAISpeechAdapter::from_signature(&signature).unwrap();
            let mut prediction = prediction(vec![Value::Tensor(Tensor {
                shape: if channels == 1 {
                    vec![8000]
                } else {
                    vec![8000, 2]
                },
                data: TensorData::Float32(vec![0.0; 8000 * channels]),
            })]);
            prediction.latency = Some(250.0);
            let response = adapter
                .adapt(
                    prediction,
                    Some(OpenAISpeechOptions {
                        response_format: SpeechResponseFormat::Pcm,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            let observation = OpenAISpeechObserver::default()
                .observe(&response, Duration::from_secs(1))
                .finish(Duration::from_secs(2), Outcome::Completed);
            let duration = 8000.0 / sample_rate as f64;
            assert_eq!(observation.duration_seconds, Some(duration));
            assert_eq!(observation.native_latency_ms, Some(250.0));
            assert_eq!(observation.elapsed_ms, 2000.0);
            assert_eq!(observation.rtf, Some(0.25 / duration));
            assert_eq!(observation.audio_seconds_per_second, Some(duration / 0.25));
        }
    }
}
