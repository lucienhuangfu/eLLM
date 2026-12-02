use std::collections::HashMap;

use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct YarnScaling {
    pub(super) factor: f32,
    pub(super) original_max_position_embeddings: usize,
    pub(super) attention_factor: f32,
    pub(super) beta_fast: f32,
    pub(super) beta_slow: f32,
}

pub(super) fn parse_rope_scaling(
    rope_scaling: Option<&HashMap<String, Value>>,
    default_original_max_position_embeddings: usize,
) -> Option<YarnScaling> {
    let rope_scaling = rope_scaling?;

    let rope_type = rope_scaling
        .get("rope_type")
        .or_else(|| rope_scaling.get("type"))?
        .as_str()?
        .to_ascii_lowercase();

    if rope_type != "yarn" {
        return None;
    }

    let factor = rope_scaling
        .get("factor")
        .and_then(value_to_f32)
        .filter(|factor| *factor > 0.0)
        .unwrap_or(1.0);

    let original_max_position_embeddings = rope_scaling
        .get("original_max_position_embeddings")
        .and_then(value_to_usize)
        .unwrap_or(default_original_max_position_embeddings);

    let beta_fast = rope_scaling
        .get("beta_fast")
        .and_then(value_to_f32)
        .unwrap_or(32.0);

    let beta_slow = rope_scaling
        .get("beta_slow")
        .and_then(value_to_f32)
        .unwrap_or(1.0);

    let attention_factor = rope_scaling
        .get("attention_factor")
        .or_else(|| rope_scaling.get("attn_factor"))
        .and_then(value_to_f32)
        .unwrap_or_else(|| 0.1 * factor.ln() + 1.0);

    Some(YarnScaling {
        factor,
        original_max_position_embeddings,
        attention_factor,
        beta_fast,
        beta_slow,
    })
}

fn value_to_f32(value: &Value) -> Option<f32> {
    match value {
        Value::Number(number) => number.as_f64().map(|v| v as f32),
        Value::String(text) => text.parse::<f32>().ok(),
        _ => None,
    }
}

fn value_to_usize(value: &Value) -> Option<usize> {
    match value {
        Value::Number(number) => number.as_u64().map(|v| v as usize),
        Value::String(text) => text.parse::<usize>().ok(),
        _ => None,
    }
}

pub(super) fn apply_yarn_scaling(
    inv_freqs: &mut [f32],
    rotary_dim: usize,
    theta: f32,
    yarn: &YarnScaling,
) {
    if yarn.factor <= 1.0 {
        return;
    }

    let rotary_pairs = rotary_dim / 2;
    if rotary_pairs == 0 {
        return;
    }

    let low_rot = yarn.beta_fast.max(1.0).round() as usize;
    let high_rot = yarn.beta_slow.max(1.0).round() as usize;
    let (low, high) = yarn_find_correction_range(
        low_rot,
        high_rot,
        rotary_dim,
        theta,
        yarn.original_max_position_embeddings,
    );
    let ramp = yarn_linear_ramp_mask(low as f32, high as f32, rotary_pairs);
    let inv_freq_extrapolation = inv_freqs.to_vec();
    let inv_freq_interpolation: Vec<f32> = inv_freq_extrapolation
        .iter()
        .map(|freq| *freq / yarn.factor)
        .collect();

    for i in 0..rotary_pairs {
        let inv_freq_mask = 1.0 - ramp[i];
        inv_freqs[i] = inv_freq_interpolation[i] * (1.0 - inv_freq_mask)
            + inv_freq_extrapolation[i] * inv_freq_mask;
    }
}

fn yarn_find_correction_dim(
    num_rotations: usize,
    dim: usize,
    base: f32,
    max_position_embeddings: usize,
) -> f32 {
    (dim as f32
        * ((max_position_embeddings as f32) / (num_rotations as f32 * 2.0 * core::f32::consts::PI))
            .ln())
        / (2.0 * base.ln())
}

fn yarn_find_correction_range(
    low_rot: usize,
    high_rot: usize,
    dim: usize,
    base: f32,
    max_position_embeddings: usize,
) -> (usize, usize) {
    let low = yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings).floor();
    let high = yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings).ceil();
    let low = low.max(0.0) as usize;
    let high = high.min((dim.saturating_sub(1)) as f32) as usize;
    (low, high)
}

fn yarn_linear_ramp_mask(low: f32, high: f32, dim: usize) -> Vec<f32> {
    let high = if (low - high).abs() < f32::EPSILON {
        high + 0.001
    } else {
        high
    };

    (0..dim)
        .map(|i| {
            let linear = (i as f32 - low) / (high - low);
            linear.clamp(0.0, 1.0)
        })
        .collect()
}
