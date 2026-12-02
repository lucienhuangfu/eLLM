//! Shared axis-table core for multi-dimensional RoPE variants (axial_2d / mrope_3d).
//!
//! All variants share the same mechanism: a per-axis coordinate table of interleaved
//! (cos, sin) pairs, a pair->axis selection map, a gather that builds per-position rows,
//! and an in-place rotate-half apply. Only the map construction and position planning
//! differ per variant, so the mechanism lives here once (yarn.rs precedent: shared
//! dimension-agnostic free functions, no base struct / alias trait).

use std::collections::HashMap;

use super::one_d::RotaryEmbedding;
use crate::num_traits::FromNumber;
use serde_json::Value;

/// Build the shared per-axis coordinate table `[max_pos, dim]` (interleaved cos/sin pairs, fp32).
///
/// Isomorphic delegation to one_d: every axis uses the same inv_freq set, and with
/// `rotary_dim == head_dim == dim` the partial-rotary tail loop is empty, so one_d's
/// forward output is exactly the axis table. Trig happens once here at construction;
/// request-time table building is a pure gather (see [`gather_table`]).
pub fn build_axis_table(
    dim: usize,
    max_pos: usize,
    theta: f32,
    rope_scaling: Option<HashMap<String, Value>>,
) -> Vec<f32> {
    debug_assert!(dim % 2 == 0, "axis table dim must be even");
    RotaryEmbedding::new(dim, dim, max_pos, theta, rope_scaling).forward::<f32>()
}

/// Gather per-position rope rows `[positions.len(), head_dim]` from the shared axis table.
///
/// Layout matches one_d::forward: per position one row of head_dim elements, pair j
/// stored as (cos, sin) at [2j, 2j+1], consumed by rotate-half pairing (x[j], x[j+half]).
/// `pair_axis[j]` selects which coordinate axis (index into `[t, h, w]`) feeds pair j;
/// the within-axis frequency index is `j % (dim/2)`: mrope has exactly dim/2 pairs so the
/// index passes through (py recomposition overwrites at the same index), axial stacks
/// per-axis blocks of dim/2 pairs so the index wraps per block. Tail pairs
/// `pair_axis.len()..head_dim/2` are identity (1, 0) for partial rotary.
pub fn gather_table<T: FromNumber>(
    axis_table: &[f32],
    dim: usize,
    head_dim: usize,
    pair_axis: &[u8],
    positions: &[[usize; 3]],
) -> Vec<T> {
    debug_assert!(dim % 2 == 0 && head_dim % 2 == 0);
    debug_assert!(pair_axis.len() * 2 <= head_dim);
    debug_assert_eq!(axis_table.len() % dim, 0);
    let max_pos = axis_table.len() / dim;
    let rotary_pairs = pair_axis.len();

    let mut out = Vec::with_capacity(positions.len() * head_dim);
    for pos in positions {
        for j in 0..rotary_pairs {
            let axis = pair_axis[j] as usize;
            debug_assert!(axis < 3, "pair_axis must index into [t, h, w]");
            let coord = pos[axis];
            debug_assert!(
                coord < max_pos,
                "coordinate {coord} exceeds axis table max_pos {max_pos}"
            );
            let within = j % (dim / 2);
            let src = coord * dim + 2 * within;
            out.push(T::from_f32(axis_table[src]));
            out.push(T::from_f32(axis_table[src + 1]));
        }
        for _ in rotary_pairs..head_dim / 2 {
            out.push(T::from_f32(1.0));
            out.push(T::from_f32(0.0));
        }
    }
    out
}

/// In-place rotate-half RoPE apply with fp32 intermediate precision, zero allocation.
///
/// `rope_row` is one interleaved (cos, sin) row produced by [`gather_table`].
/// Pair i rotates (head[i], head[i+half]) by (rope_row[2i], rope_row[2i+1]):
/// out[i] = x1*cos - x2*sin, out[i+half] = x2*cos + x1*sin. Read-before-write per
/// pair keeps the in-place update safe without any intermediate buffer. Mirrors
/// modeling_qwen3_5.py apply_rotary_pos_emb_vision (float round-trip, L987-L998).
pub fn apply_rotate_half<T: FromNumber + Copy + Into<f32>>(head: &mut [T], rope_row: &[T]) {
    let len = head.len();
    debug_assert!(len % 2 == 0, "head length must be even");
    debug_assert_eq!(rope_row.len(), len);
    let half = len / 2;
    for i in 0..half {
        let x1: f32 = head[i].into();
        let x2: f32 = head[i + half].into();
        let cos: f32 = rope_row[2 * i].into();
        let sin: f32 = rope_row[2 * i + 1].into();
        head[i] = T::from_f32(x1 * cos - x2 * sin);
        head[i + half] = T::from_f32(x2 * cos + x1 * sin);
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_build_axis_table_matches_manual_inv_freqs() {
        let dim = 8;
        let max_pos = 4;
        let theta = 10000.0f32;
        let table = build_axis_table(dim, max_pos, theta, None);
        assert_eq!(table.len(), dim * max_pos);
        for pos in 0..max_pos {
            for j in 0..dim / 2 {
                let inv = theta.powf((2 * j) as f32 / dim as f32).recip();
                let angle = pos as f32 * inv;
                let base = pos * dim + 2 * j;
                assert!((table[base] - angle.cos()).abs() < 1e-6);
                assert!((table[base + 1] - angle.sin()).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_gather_table_manual_small_case_with_partial_tail() {
        // dim=4 (2 pairs), head_dim=8 (2 identity tail pairs), pair_axis=[0,1].
        let table = build_axis_table(4, 4, 10000.0, None);
        let positions = [[1usize, 2, 0]];
        let row = gather_table::<f32>(&table, 4, 8, &[0, 1], &positions);
        assert_eq!(row.len(), 8);
        // pair 0 from axis 0 (t=1), pair 1 from axis 1 (h=2)
        assert_eq!(row[0], table[1 * 4 + 0]);
        assert_eq!(row[1], table[1 * 4 + 1]);
        assert_eq!(row[2], table[2 * 4 + 2]);
        assert_eq!(row[3], table[2 * 4 + 3]);
        // identity tail
        assert_eq!(&row[4..], &[1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn test_gather_table_zero_coordinate_is_identity() {
        let table = build_axis_table(4, 4, 10000.0, None);
        let row = gather_table::<f32>(&table, 4, 4, &[0, 1], &[[0, 0, 0]]);
        assert_eq!(row, vec![1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn test_apply_rotate_half_matches_reference_f32() {
        let len = 8;
        let half = len / 2;
        let mut head = [0.3f32, -1.2, 0.7, 2.0, -0.5, 1.1, 0.9, -0.2];
        let rope = [0.9f32, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4];
        let orig = head;
        apply_rotate_half(&mut head, &rope);
        for i in 0..half {
            let (x1, x2) = (orig[i], orig[i + half]);
            let (cos, sin) = (rope[2 * i], rope[2 * i + 1]);
            assert!((head[i] - (x1 * cos - x2 * sin)).abs() < 1e-6);
            assert!((head[i + half] - (x2 * cos + x1 * sin)).abs() < 1e-6);
        }
    }

    #[test]
    fn test_apply_rotate_half_f16_fp32_roundtrip() {
        use std::f16;
        // f16 inputs, fp32 intermediate, rounded back — same pipeline as py float round-trip.
        let mut head = [
            f16::from_f32(0.3),
            f16::from_f32(-1.2),
            f16::from_f32(0.7),
            f16::from_f32(2.0),
        ];
        let rope = [
            f16::from_f32(0.9),
            f16::from_f32(0.1),
            f16::from_f32(0.8),
            f16::from_f32(0.2),
        ];
        let orig: Vec<f32> = head.iter().map(|&v| v.into()).collect();
        let rope_f32: Vec<f32> = rope.iter().map(|&v| v.into()).collect();
        apply_rotate_half(&mut head, &rope);
        let half = 2;
        for i in 0..half {
            let (x1, x2) = (orig[i], orig[i + half]);
            let (cos, sin) = (rope_f32[2 * i], rope_f32[2 * i + 1]);
            let expect1 = f16::from_f32(x1 * cos - x2 * sin);
            let expect2 = f16::from_f32(x2 * cos + x1 * sin);
            assert_eq!(head[i], expect1);
            assert_eq!(head[i + half], expect2);
        }
    }

    #[test]
    #[should_panic(expected = "exceeds axis table max_pos")]
    fn test_gather_table_coordinate_out_of_bounds_panics() {
        let table = build_axis_table(4, 2, 10000.0, None);
        gather_table::<f32>(&table, 4, 4, &[0, 1], &[[2, 0, 0]]);
    }

    #[test]
    fn test_apply_rotate_half_random_vectors_match_py_formula() {
        // deterministic LCG pseudo-random vectors, py rotate_half formula as reference
        let mut state = 0x12345678u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 0xFFFFFF as f32 * 2.0 - 1.0
        };
        for len in [2usize, 8, 72, 256] {
            let mut head: Vec<f32> = (0..len).map(|_| next()).collect();
            let rope: Vec<f32> = (0..len).map(|_| next()).collect();
            let orig = head.clone();
            apply_rotate_half(&mut head, &rope);
            let half = len / 2;
            for i in 0..half {
                let (x1, x2) = (orig[i], orig[i + half]);
                let (cos, sin) = (rope[2 * i], rope[2 * i + 1]);
                assert!((head[i] - (x1 * cos - x2 * sin)).abs() < 1e-5);
                assert!((head[i + half] - (x2 * cos + x1 * sin)).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_apply_rotate_half_identity_tail_leaves_values_unchanged() {
        let mut head = [0.3f32, -1.2, 0.7, 2.0];
        let rope = [1.0f32, 0.0, 1.0, 0.0];
        let orig = head;
        apply_rotate_half(&mut head, &rope);
        assert_eq!(head, orig);
    }
}
