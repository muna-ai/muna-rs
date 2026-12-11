/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use serde_json::json;

use super::*;

fn parameter(value: Json) -> Parameter {
    serde_json::from_value(value).unwrap()
}

#[test]
fn numeric_extras_preserve_dtype_through_native_bridge() {
    for (dtype, value) in [
        (Dtype::Int8, json!(i8::MIN)),
        (Dtype::Int16, json!(i16::MIN)),
        (Dtype::Int32, json!(i32::MAX)),
        (Dtype::Int64, json!(i64::MIN)),
        (Dtype::Uint8, json!(u8::MAX)),
        (Dtype::Uint16, json!(u16::MAX)),
        (Dtype::Uint32, json!(u32::MAX)),
        (Dtype::Uint64, json!(u64::MAX)),
        (Dtype::Float16, json!(0.5)),
        (Dtype::Float32, json!(0.5)),
        (Dtype::Float64, json!(0.5)),
    ] {
        let parameter = parameter(json!({"name":"setting", "dtype":dtype}));
        let value = convert(&parameter, &value).unwrap();
        let Value::Tensor(tensor) = &value else {
            panic!("Expected a typed scalar");
        };
        assert_eq!(tensor.data.dtype(), dtype);
        assert_eq!(tensor.data.len(), 1);
        assert!(tensor.shape.is_empty());
        let native = crate::c::Value::from_object(&value).unwrap();
        assert_eq!(native.dtype().unwrap(), dtype);
        let decoded = native.to_object().unwrap();
        if let Value::Tensor(decoded) = decoded {
            assert_eq!(decoded.data.dtype(), dtype);
            if let TensorData::Float16(values) = decoded.data {
                assert_eq!(values, [0x3800]);
            }
        }
    }
    let setting = parameter(json!({"name":"setting", "dtype":"uint64"}));
    assert!(matches!(convert(&setting, &json!(u64::MAX)).unwrap(),
        Value::Tensor(Tensor {data: TensorData::Uint64(values), ..}) if values == [u64::MAX]));
}

#[test]
fn extras_validate_scalar_types_overflow_and_inclusive_bounds() {
    let budget = parameter(json!({"name":"budget", "dtype":"int32", "min":1, "max":2047}));
    for valid in [json!(1), json!(2047)] {
        assert!(convert(&budget, &valid).is_ok());
    }
    for invalid in [
        json!(0),
        json!(2048),
        json!(true),
        json!(1.0),
        json!("512"),
        Json::Null,
    ] {
        assert!(
            matches!(convert(&budget, &invalid), Err(MunaError::InvalidInput(_))),
            "{invalid}"
        );
    }
    for (dtype, value) in [
        ("int8", json!(-129)),
        ("uint8", json!(256)),
        ("uint64", json!(-1)),
        ("int64", json!(u64::MAX)),
        ("float16", json!(65505)),
        ("float32", json!(1e100)),
        ("float64", json!(true)),
        ("float32", json!("0.5")),
        ("bool", json!(1)),
        ("string", json!(123)),
        ("list", json!({})),
        ("dict", json!([])),
        ("null", json!("null")),
    ] {
        let setting = parameter(json!({"name":"setting", "dtype":dtype}));
        assert!(convert(&setting, &value).is_err(), "{dtype}: {value}");
    }
    let probability =
        parameter(json!({"name":"probability", "dtype":"float32", "min":0.25, "max":0.75}));
    for valid in [0.25, 0.75] {
        assert!(convert(&probability, &json!(valid)).is_ok());
    }
    for invalid in [0.0, 1.0] {
        assert!(convert(&probability, &json!(invalid)).is_err());
    }
}

#[test]
fn integer_bounds_do_not_round_through_f64() {
    let setting = parameter(json!({"name":"setting", "dtype":"uint64", "max":9007199254740992u64}));
    assert!(convert(&setting, &json!(9007199254740992u64)).is_ok());
    assert!(convert(&setting, &json!(9007199254740993u64)).is_err());
    let setting =
        parameter(json!({"name":"setting", "dtype":"uint64", "min":18446744073709551616.0}));
    assert!(convert(&setting, &json!(u64::MAX)).is_err());
    let setting = parameter(json!({"name":"setting", "dtype":"int64", "min":-9007199254740992i64}));
    assert!(convert(&setting, &json!(-9007199254740993i64)).is_err());
}

#[test]
fn extras_preserve_json_values_and_validate_enums_and_nulls() {
    for (dtype, value) in [
        ("bool", json!(true)),
        ("string", json!("calm")),
        ("list", json!([1, "hello", null])),
        ("dict", json!({"nested":[false, 0.5]})),
        ("null", Json::Null),
    ] {
        let setting = parameter(json!({"name":"setting", "dtype":dtype}));
        let converted = convert(&setting, &value).unwrap();
        match converted {
            Value::Bool(value) => assert!(value),
            Value::String(text) => assert_eq!(text, value.as_str().unwrap()),
            Value::List(items) => assert_eq!(&items, value.as_array().unwrap()),
            Value::Dict(object) => assert_eq!(&object, value.as_object().unwrap()),
            Value::Null => assert!(value.is_null()),
            _ => panic!("Unexpected conversion"),
        }
    }
    let optional = parameter(json!({"name":"seed", "dtype":"int32", "optional":true}));
    assert!(matches!(convert(&optional, &Json::Null), Ok(Value::Null)));
    for (dtype, valid, invalid) in [
        ("string", json!("calm"), json!("loud")),
        ("int32", json!(2), json!(3)),
        ("float32", json!(2.0), json!(3.0)),
    ] {
        let setting = parameter(json!({"name":"style", "dtype":dtype,
            "enumeration":[{"name":"Allowed", "value":if dtype == "string" {json!("calm")} else {json!(2)}}]}));
        assert!(convert(&setting, &valid).is_ok());
        assert!(convert(&setting, &invalid).is_err());
    }
    // An integer enum must never accept a JSON boolean as the integer one.
    let setting = parameter(
        json!({"name":"flag", "dtype":"bool", "enumeration":[{"name":"One", "value":1}]}),
    );
    assert!(convert(&setting, &json!(true)).is_err());
}

#[test]
fn signature_metadata_preserves_roles_reserved_names_and_duplicates() {
    let bound = parameter(json!({"name":"text", "dtype":"string", "denotation":"speech.input"}));
    let bindings = [
        ("speech.input", Some(&bound)),
        ("speech.instructions", None),
    ];
    let signature = |inputs| Signature {
        inputs,
        outputs: vec![],
    };
    let mut original = signature(vec![
        bound.clone(),
        parameter(json!({"name":"budget", "dtype":"int32"})),
    ]);
    let additional = extra_parameters(&original, &bindings, &["input"]).unwrap();
    assert_eq!(additional.len(), 1);
    original.inputs[1].max = Some(1.0);
    assert!(additional["budget"].max.is_none());
    original.inputs.push(original.inputs[1].clone());
    assert!(extra_parameters(&original, &bindings, &[]).is_none());
    for invalid in [
        json!({"name":"other", "dtype":"bool", "denotation":"speech.instructions"}),
        json!({"name":"model", "dtype":"string"}),
        json!({"name":"input", "dtype":"string"}),
        json!({"name":"other", "dtype":"binary"}),
        json!({"name":"other", "dtype":"image"}),
        json!({"name":"other", "dtype":"bfloat16"}),
        json!({"name":"other", "dtype":"complex64"}),
        json!({"name":"other"}),
    ] {
        let mut invalid = parameter(invalid);
        assert!(extra_parameters(
            &signature(vec![bound.clone(), invalid.clone()]),
            &bindings,
            &["input"]
        )
        .is_none());
        invalid.optional = Some(true);
        assert!(extra_parameters(
            &signature(vec![bound.clone(), invalid]),
            &bindings,
            &["input"]
        )
        .unwrap()
        .is_empty());
    }
}

#[test]
fn extra_binding_enforces_required_inputs_and_preserves_defaults_and_caller_data() {
    let parameters = [
        parameter(json!({"name":"budget", "dtype":"int32"})),
        parameter(json!({"name":"options", "dtype":"dict", "optional":true})),
        parameter(json!({"name":"seed", "dtype":"int64", "optional":true})),
    ]
    .into_iter()
    .map(|parameter| (parameter.name.clone(), parameter))
    .collect();
    assert!(bind_extra_inputs(HashMap::new(), None, &parameters).is_err());
    let mut extra = json!({"budget":512, "options":{"nested":[true]}})
        .as_object()
        .unwrap()
        .clone();
    let original = extra.clone();
    let inputs = HashMap::from([("text".into(), Value::String("Hello".into()))]);
    let mut output = bind_extra_inputs(inputs.clone(), Some(&extra), &parameters).unwrap();
    assert!(!output.contains_key("seed"));
    assert_eq!(inputs.len(), 1);
    if let Some(Value::Dict(options)) = output.get_mut("options") {
        options.insert("changed".into(), json!(true));
    }
    assert_eq!(extra, original);
    for name in [
        "unknown",
        "text",
        "model",
        "stream",
        "stream_format",
        "response_format",
        "devices",
        "device_ids",
        "acceleration",
    ] {
        extra.insert(name.into(), json!("override"));
        assert!(
            matches!(
                bind_extra_inputs(inputs.clone(), Some(&extra), &parameters),
                Err(MunaError::InvalidInput(_))
            ),
            "{name}"
        );
        extra.remove(name);
    }
}
