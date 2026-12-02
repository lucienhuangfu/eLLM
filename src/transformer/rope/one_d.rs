use std::collections::HashMap;

use super::yarn::{apply_yarn_scaling, parse_rope_scaling, YarnScaling};
use crate::num_traits::FromNumber;
use serde_json::Value;

#[inline]
fn inv_freqs(dim: usize, theta: f32) -> Vec<f32> {
    debug_assert!(dim % 2 == 0, "RoPE head_dim must be even");
    (0..dim)
        .step_by(2)
        .map(|i| {
            let p = i as f32 / dim as f32;
            theta.powf(p).recip()
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotaryEmbedding {
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub max_sequence_length: usize,
    pub theta: f32,
    pub attention_scaling: f32,
    yarn_scaling: Option<YarnScaling>,
}

impl RotaryEmbedding {
    pub fn new(
        head_dim: usize,
        rotary_dim: usize,
        max_sequence_length: usize,
        theta: f32,
        rope_scaling: Option<HashMap<String, Value>>,
    ) -> Self {
        let yarn = parse_rope_scaling(rope_scaling.as_ref(), max_sequence_length);
        let attention_scaling = yarn.map(|y| y.attention_factor).unwrap_or(1.0);
        Self {
            head_dim,
            rotary_dim: rotary_dim.min(head_dim),
            max_sequence_length,
            theta,
            attention_scaling,
            yarn_scaling: yarn,
        }
    }

    pub fn forward<T: FromNumber>(&self) -> Vec<T> {
        debug_assert!(self.head_dim % 2 == 0, "RoPE head_dim must be even");
        debug_assert!(
            self.rotary_dim <= self.head_dim,
            "rotary_dim must not exceed head_dim"
        );
        debug_assert!(self.rotary_dim % 2 == 0, "RoPE rotary_dim must be even");

        let rotary_pairs = self.rotary_dim / 2;
        let mut inv = inv_freqs(self.rotary_dim, self.theta);
        if let Some(yarn) = &self.yarn_scaling {
            apply_yarn_scaling(&mut inv, self.rotary_dim, self.theta, &yarn);
        }
        let mut out = Vec::with_capacity(self.max_sequence_length * self.head_dim);

        for pos in 0..self.max_sequence_length {
            let t = pos as f32;

            for &inv_f in &inv {
                let angle = t * inv_f;
                out.push(T::from_f32(angle.cos() * self.attention_scaling));
                out.push(T::from_f32(angle.sin() * self.attention_scaling));
            }

            for _ in rotary_pairs..(self.head_dim / 2) {
                out.push(T::from_f32(1.0));
                out.push(T::from_f32(0.0));
            }
        }

        out
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_freqs() {
        let rope = RotaryEmbedding::new(64, 64, 512, 10000.0, None);
        let freqs = rope.forward::<f32>();
        let dim = 64;
        let max_len = 512;
        assert_eq!(freqs.len(), dim * max_len);
        // position 0 should be cos=1, sin=0 for all pairs
        for i in (0..dim).step_by(2) {
            assert!((freqs[i] - 1.0).abs() < 1e-6);
            assert!(freqs[i + 1].abs() < 1e-6);
        }
    }

    #[test]
    fn test_partial_rotary_embedding_identity_tail() {
        let rope = RotaryEmbedding::new(8, 4, 2, 10_000.0, None);
        let freqs = rope.forward::<f32>();

        assert_eq!(freqs.len(), 16);

        assert!((freqs[0] - 1.0).abs() < 1e-6);
        assert!(freqs[1].abs() < 1e-6);
        assert!((freqs[2] - 1.0).abs() < 1e-6);
        assert!(freqs[3].abs() < 1e-6);

        assert!((freqs[4] - 1.0).abs() < 1e-6);
        assert!(freqs[5].abs() < 1e-6);
        assert!((freqs[6] - 1.0).abs() < 1e-6);
        assert!(freqs[7].abs() < 1e-6);

        let pos1 = 8;
        assert!((freqs[pos1] - 1.0f32.cos()).abs() < 1e-6);
        assert!((freqs[pos1 + 1] - 1.0f32.sin()).abs() < 1e-6);
        assert!((freqs[pos1 + 2] - 0.01f32.cos()).abs() < 1e-6);
        assert!((freqs[pos1 + 3] - 0.01f32.sin()).abs() < 1e-6);
        assert!((freqs[pos1 + 4] - 1.0).abs() < 1e-6);
        assert!((freqs[pos1 + 5] - 0.0).abs() < 1e-6);
        assert!((freqs[pos1 + 6] - 1.0).abs() < 1e-6);
        assert!((freqs[pos1 + 7] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_yarn_scaling_uses_attention_factor() {
        let mut rope_scaling = HashMap::new();
        rope_scaling.insert("rope_type".to_string(), json!("yarn"));
        rope_scaling.insert("factor".to_string(), json!(4.0));
        rope_scaling.insert(
            "original_max_position_embeddings".to_string(),
            json!(2usize),
        );
        rope_scaling.insert("attention_factor".to_string(), json!(1.25));

        let rope = RotaryEmbedding::new(8, 8, 16, 10_000.0, Some(rope_scaling));
        assert!((rope.attention_scaling - 1.25).abs() < 1e-6);

        let freqs = rope.forward::<f32>();
        let base = RotaryEmbedding::new(8, 8, 16, 10_000.0, None).forward::<f32>();

        assert_eq!(freqs.len(), base.len());
        assert!((freqs[0] - 1.25).abs() < 1e-6);
        assert!(freqs
            .iter()
            .zip(base.iter())
            .any(|(lhs, rhs)| (lhs - rhs).abs() > 1e-6));
    }
}
