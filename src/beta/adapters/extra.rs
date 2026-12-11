/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use serde_json::Value as Json;

use crate::client::{MunaError, Result};
use crate::types::{Dtype, EnumerationValue, Parameter, Signature, Tensor, TensorData, Value};

use super::utils::INTEGERS;

/// Additional predictor arguments, keyed by predictor parameter name.
/// Standard API inputs and execution controls cannot be overridden here.
pub type Extra = serde_json::Map<String, Json>;

pub(super) fn extra_parameters(
    signature: &Signature,
    bindings: &[(&str, Option<&Parameter>)],
    reserved: &[&str],
) -> Option<HashMap<String, Parameter>> {
    let mut names = HashSet::new();
    let mut additional = HashMap::new();
    for parameter in &signature.inputs {
        if !names.insert(&parameter.name) {
            return None;
        }
        if bindings
            .iter()
            .any(|(_, bound)| bound.is_some_and(|bound| bound.name == parameter.name))
        {
            continue;
        }
        // Unbound recognized roles are ambiguous or have an unsupported dtype;
        // optional roles keep their omission behavior and cannot bypass it via extra.
        if bindings
            .iter()
            .any(|(role, _)| parameter.denotation.as_deref() == Some(*role))
            || RESERVED.contains(&parameter.name.as_str())
            || reserved.contains(&parameter.name.as_str())
            || !parameter.dtype.is_some_and(json_dtype)
        {
            if parameter.optional != Some(true) {
                return None;
            }
            continue;
        }
        additional.insert(parameter.name.clone(), parameter.clone());
    }
    Some(additional)
}

pub(super) fn bind_extra_inputs(
    mut inputs: HashMap<String, Value>,
    extra: Option<&Extra>,
    parameters: &HashMap<String, Parameter>,
) -> Result<HashMap<String, Value>> {
    for (name, value) in extra.into_iter().flatten() {
        if inputs.contains_key(name) {
            return Err(MunaError::InvalidInput(format!(
                "Extra argument `{name}` cannot override an adapted input"
            )));
        }
        let parameter = parameters
            .get(name)
            .filter(|_| !RESERVED.contains(&name.as_str()))
            .ok_or_else(|| {
                MunaError::InvalidInput(format!("Unsupported predictor argument: {name}"))
            })?;
        inputs.insert(name.clone(), convert(parameter, value)?);
    }
    for (name, parameter) in parameters {
        if parameter.optional != Some(true) && !inputs.contains_key(name) {
            return Err(MunaError::InvalidInput(format!(
                "Missing required predictor argument: {name}"
            )));
        }
    }
    Ok(inputs)
}

fn json_dtype(dtype: Dtype) -> bool {
    INTEGERS.contains(&dtype)
        || matches!(
            dtype,
            Dtype::Null
                | Dtype::Bool
                | Dtype::String
                | Dtype::List
                | Dtype::Dict
                | Dtype::Float16
                | Dtype::Float32
                | Dtype::Float64
        )
}

fn convert(parameter: &Parameter, value: &Json) -> Result<Value> {
    let name = &parameter.name;
    let dtype = parameter.dtype.ok_or_else(|| {
        MunaError::InvalidInput(format!(
            "Predictor argument `{name}` has no supported dtype"
        ))
    })?;
    if value.is_null() {
        return if dtype == Dtype::Null || parameter.optional == Some(true) {
            Ok(Value::Null)
        } else {
            Err(MunaError::InvalidInput(format!(
                "Predictor argument `{name}` cannot be null"
            )))
        };
    }
    let type_error = || {
        MunaError::InvalidInput(format!(
            "Predictor argument `{name}` must have type {dtype:?} without overflow"
        ))
    };
    macro_rules! integer {
        ($method:ident, $type:ty, $variant:ident) => {
            TensorData::$variant(vec![value
                .$method()
                .and_then(|value| <$type>::try_from(value).ok())
                .ok_or_else(type_error)?])
        };
    }
    let scalar = |data| {
        Value::Tensor(Tensor {
            data,
            shape: vec![],
        })
    };
    let converted = match dtype {
        Dtype::Int8 => scalar(integer!(as_i64, i8, Int8)),
        Dtype::Int16 => scalar(integer!(as_i64, i16, Int16)),
        Dtype::Int32 => scalar(integer!(as_i64, i32, Int32)),
        Dtype::Int64 => scalar(integer!(as_i64, i64, Int64)),
        Dtype::Uint8 => scalar(integer!(as_u64, u8, Uint8)),
        Dtype::Uint16 => scalar(integer!(as_u64, u16, Uint16)),
        Dtype::Uint32 => scalar(integer!(as_u64, u32, Uint32)),
        Dtype::Uint64 => scalar(integer!(as_u64, u64, Uint64)),
        Dtype::Float16 | Dtype::Float32 | Dtype::Float64 => {
            let value = value.as_f64().ok_or_else(type_error)?;
            let limit = match dtype {
                Dtype::Float16 => half::f16::MAX.to_f64(),
                Dtype::Float32 => f32::MAX as f64,
                _ => f64::MAX,
            };
            if !value.is_finite() || value.abs() > limit {
                return Err(type_error());
            }
            scalar(match dtype {
                Dtype::Float16 => TensorData::Float16(vec![half::f16::from_f64(value).to_bits()]),
                Dtype::Float32 => TensorData::Float32(vec![value as f32]),
                _ => TensorData::Float64(vec![value]),
            })
        }
        Dtype::Bool => Value::Bool(value.as_bool().ok_or_else(type_error)?),
        Dtype::String => Value::String(value.as_str().ok_or_else(type_error)?.to_owned()),
        Dtype::List => Value::List(value.as_array().ok_or_else(type_error)?.clone()),
        Dtype::Dict => Value::Dict(value.as_object().ok_or_else(type_error)?.clone()),
        _ => return Err(type_error()),
    };
    if INTEGERS.contains(&dtype)
        || matches!(dtype, Dtype::Float16 | Dtype::Float32 | Dtype::Float64)
    {
        if let Some(min) = parameter
            .min
            .filter(|min| compare_number(value, *min) == Some(Ordering::Less))
        {
            return Err(MunaError::InvalidInput(format!(
                "Predictor argument `{name}` must be at least {min}"
            )));
        }
        if let Some(max) = parameter
            .max
            .filter(|max| compare_number(value, *max) == Some(Ordering::Greater))
        {
            return Err(MunaError::InvalidInput(format!(
                "Predictor argument `{name}` must be at most {max}"
            )));
        }
    }
    if parameter.enumeration.as_ref().is_some_and(|members| {
        !members.iter().any(|member| match &member.value {
            EnumerationValue::String(expected) => value.as_str() == Some(expected),
            EnumerationValue::Int(expected) => match value {
                Json::Number(number) if number.is_f64() => number.as_f64().is_some_and(|number| {
                    number.fract() == 0.0
                        && number >= i64::MIN as f64
                        && number < -(i64::MIN as f64)
                        && number as i64 == *expected
                }),
                _ => value.as_i64() == Some(*expected),
            },
        })
    }) {
        return Err(MunaError::InvalidInput(format!(
            "Predictor argument `{name}` must match a declared enumeration value"
        )));
    }
    Ok(converted)
}

fn compare_number(value: &Json, bound: f64) -> Option<Ordering> {
    let ordering = value.as_f64()?.partial_cmp(&bound)?;
    if ordering != Ordering::Equal {
        return Some(ordering);
    }
    // Equal float conversions can hide an integer outside the bound above 2^53.
    // JSON integers fit in i128, as do bounds equal to their float conversions.
    if let Some(integer) = value.as_i64() {
        Some((integer as i128).cmp(&(bound as i128)))
    } else if let Some(integer) = value.as_u64() {
        Some((integer as i128).cmp(&(bound as i128)))
    } else {
        Some(ordering)
    }
}

const RESERVED: &[&str] = &[
    "model",
    "stream",
    "stream_format",
    "response_format",
    "devices",
    "device_ids",
    "acceleration",
];

#[cfg(test)]
#[path = "tests/extra.rs"]
mod tests;
