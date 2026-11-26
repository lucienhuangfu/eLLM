//! Compare the production AVX-512 residual projection with a packed AMX prototype.

use std::f16;
use std::sync::Barrier;
use std::time::Instant;

use crate::kernel::common::matmul_params::MatMulParams;
use crate::operators::{matmul::matmul_add::MatMulAdd, Operator};

use super::matmul_vnni2::available;
use super::prefill_projection::{PrefillProjection, MIN_ROWS};
use super::tile::request_amx_permission;

const K: usize = 4096;
const N: usize = 2048;
const REPEATS: usize = 49;

fn values(len: usize, mut state: u32, scale: f32) -> Vec<f16> {
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (((state >> 16) as f32 / 32768.0 - 1.0) * scale) as f16
        })
        .collect()
}

fn benchmark(rows: usize, threads: usize, weight: &[f16]) {
    // The production AVX path pads active rows to its three-row microtile.
    let storage_rows = rows.div_ceil(3) * 3;
    let input = values(storage_rows * K, 27, 0.5);
    let residual = values(storage_rows * N, 369, 0.5);
    let mut avx = vec![0.0; storage_rows * N];
    let mut amx = vec![0.0f16; storage_rows * N];
    let make_operator = |out: *mut f16| unsafe {
        MatMulAdd::new(
            input.as_ptr(),
            weight.as_ptr(),
            residual.as_ptr(),
            out,
            MatMulParams {
                a_row_step_macro: 3,
                b_row_step_macro: 256,
                column_step_macro: 128,
                a_row_step_micro: 3,
                b_row_step_micro: 32,
            },
            storage_rows,
            N,
            K,
            false,
        )
    };
    let avx_op = Operator::MatMulAdd(make_operator(avx.as_mut_ptr()));
    let amx_op = Operator::MatMulAdd(unsafe { make_operator(amx.as_mut_ptr()).with_amx_prefill() });
    let single_row = (rows == 1).then(|| PrefillProjection::new(weight, N, K).unwrap());
    let (input_ptr, residual_ptr, amx_ptr) = (
        input.as_ptr().expose_provenance(),
        residual.as_ptr().expose_provenance(),
        amx.as_mut_ptr().expose_provenance(),
    );
    let barrier = Barrier::new(threads + 1);
    let mut samples = [Vec::new(), Vec::new()];
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for worker in 0..threads {
            let (barrier, avx_op, amx_op) = (&barrier, &avx_op, &amx_op);
            let single_row = single_row.as_ref();
            workers.push(scope.spawn(move || {
                let ready = unsafe { request_amx_permission() };
                let mut slots = Vec::new();
                for step in 0..2 * (REPEATS + 1) {
                    barrier.wait();
                    if step % 2 == 0 {
                        let (prefill, decode) = if rows == 1 { (0, 1) } else { (rows, 0) };
                        avx_op.run(
                            prefill,
                            decode,
                            rows,
                            rows,
                            threads,
                            worker,
                            &[],
                            &mut slots,
                        );
                    } else if ready {
                        if let Some(projection) = single_row {
                            unsafe {
                                projection.run_avx(
                                    input_ptr as *const f16,
                                    residual_ptr as *const f16,
                                    amx_ptr as *mut f16,
                                    rows,
                                    threads,
                                    worker,
                                );
                            }
                        } else {
                            amx_op.run(rows, 0, rows, rows, threads, worker, &[], &mut slots);
                        }
                    }
                    barrier.wait();
                }
                ready
            }));
        }
        for step in 0..2 * (REPEATS + 1) {
            let start = Instant::now();
            barrier.wait();
            barrier.wait();
            if step >= 2 {
                samples[step % 2].push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        for worker in workers {
            assert!(worker.join().unwrap(), "worker lacks AMX tile permission");
        }
    });
    if rows == 1 {
        assert!(avx[..N]
            .iter()
            .zip(&amx[..N])
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    for (row, col) in [(0, 0), (rows - 1, N - 1), (rows / 2, N / 2)] {
        let expected = (0..K).fold(residual[row * N + col] as f32, |acc, k| {
            acc + input[row * K + k] as f32 * weight[col * K + k] as f32
        });
        if rows > 1 {
            assert!((amx[row * N + col] as f32 - expected).abs() < 0.001);
        }
    }
    let mut error = 0.0;
    let mut norm = 0.0;
    for (&baseline, &candidate) in avx[..rows * N].iter().zip(&amx[..rows * N]) {
        assert!(baseline.is_finite() && candidate.is_finite());
        error += (baseline as f64 - candidate as f64).powi(2);
        norm += (candidate as f64).powi(2);
    }
    let relative_l2 = (error / norm).sqrt();
    assert!(relative_l2 < 0.05);
    let [avx_ms, amx_ms] = samples.map(|mut times| {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    });
    let candidate = if rows == 1 { "avx_vnni2" } else { "amx" };
    println!("projection rows={rows} threads={threads} avx_ms={avx_ms:.4} {candidate}_ms={amx_ms:.4} speedup={:.2}x relative_l2={relative_l2:.5}", avx_ms / amx_ms);
}

#[test]
#[ignore = "requires AMX-FP16 and an optimized build"]
fn benchmark_matmul_add_prefill() {
    assert!(available() && std::is_x86_feature_detected!("amx-fp16"));
    let weights = values(N * K, 157, 0.025);
    for threads in [1, 12] {
        for rows in [8, 32, 128] {
            benchmark(rows, threads, &weights);
        }
    }
}

#[test]
#[ignore = "requires AMX-FP16 and an optimized build"]
fn benchmark_matmul_add_single_row_vnni2() {
    assert!(available() && std::is_x86_feature_detected!("amx-fp16"));
    assert!(std::is_x86_feature_detected!("avx512fp16"));
    let weights = values(N * K, 157, 0.025);
    for threads in [1, 12] {
        benchmark(1, threads, &weights);
    }
}

#[test]
fn amx_prefill_projection_preserves_short_decode_and_mixed_rounds() {
    if !available() || !std::is_x86_feature_detected!("amx-fp16") {
        return;
    }
    const ROWS: usize = 9;
    const COLS: usize = 64;
    const DEPTH: usize = 128;
    let input = values(ROWS * DEPTH, 27, 0.5);
    let weight = values(COLS * DEPTH, 157, 0.025);
    let residual = values(ROWS * COLS, 369, 0.5);

    for (prefill, decode) in [(7, 0), (0, 1), (8, 1)] {
        let mut avx = vec![42.0f16; ROWS * COLS];
        let mut candidate = avx.clone();
        let make = |output: *mut f16| unsafe {
            MatMulAdd::new(
                input.as_ptr(),
                weight.as_ptr(),
                residual.as_ptr(),
                output,
                MatMulParams {
                    a_row_step_macro: 3,
                    b_row_step_macro: 256,
                    column_step_macro: 128,
                    a_row_step_micro: 3,
                    b_row_step_micro: 32,
                },
                ROWS,
                COLS,
                DEPTH,
                false,
            )
        };
        for operator in [make(avx.as_mut_ptr()), unsafe {
            make(candidate.as_mut_ptr()).with_amx_prefill()
        }] {
            operator.run(prefill, decode, prefill + decode, 0, 1, 0);
        }
        assert_eq!(candidate, avx, "prefill={prefill} decode={decode}");
    }
}

#[test]
fn shared_projection_matches_dual_layout_and_keeps_inactive_rows() {
    if !available()
        || !std::is_x86_feature_detected!("amx-fp16")
        || !std::is_x86_feature_detected!("avx512fp16")
    {
        return;
    }
    const ROWS: usize = 12;
    const COLS: usize = 128;
    const DEPTH: usize = 128;
    let input = values(ROWS * DEPTH, 27, 0.5);
    let weight = values(COLS * DEPTH, 157, 0.025);
    let residual = values(ROWS * COLS, 369, 0.5);
    for (prefill, decode, lift, decode_only) in [
        (8, 0, 0, false),
        (7, 0, 0, false),
        (8, 1, 0, false),
        (0, 1, 1, true),
    ] {
        let mut baseline = vec![42.0f16; ROWS * COLS];
        let mut shared = baseline.clone();
        let make = |out: *mut f16, mode| unsafe {
            MatMulAdd::new_with_projection(
                input.as_ptr(),
                weight.as_ptr(),
                residual.as_ptr(),
                out,
                MatMulParams {
                    a_row_step_macro: 3,
                    b_row_step_macro: 256,
                    column_step_macro: 128,
                    a_row_step_micro: 3,
                    b_row_step_micro: 32,
                },
                ROWS,
                COLS,
                DEPTH,
                decode_only,
                Some(mode),
            )
        };
        let baseline_op = make(baseline.as_mut_ptr(), "1");
        let shared_op = make(shared.as_mut_ptr(), "shared");
        for worker in 0..2 {
            baseline_op.run(prefill, decode, prefill + decode, lift, 2, worker);
            shared_op.run(prefill, decode, prefill + decode, lift, 2, worker);
        }
        assert_eq!(baseline, shared, "prefill={prefill} decode={decode}");
        assert!(shared[(prefill + decode) * COLS..]
            .iter()
            .all(|&v| v == 42.0));
        assert!(shared[..COLS].iter().any(|&v| v != 42.0));
    }
}

fn measure_variants(
    threads: usize,
    repeats: usize,
    run: impl Fn(usize, usize) + Sync,
) -> ([f64; 2], usize) {
    measure_paths(threads, repeats, run)
}

fn measure_paths<const PATHS: usize>(
    threads: usize,
    repeats: usize,
    run: impl Fn(usize, usize) + Sync,
) -> ([f64; PATHS], usize) {
    let barrier = Barrier::new(threads + 1);
    let mut samples = std::array::from_fn::<_, PATHS, _>(|_| Vec::new());
    let mut amx_workers = 0;
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for worker in 0..threads {
            let (run, barrier) = (&run, &barrier);
            workers.push(scope.spawn(move || {
                let amx = PrefillProjection::amx_ready();
                for step in 0..PATHS * (repeats + 1) {
                    barrier.wait();
                    run(step % PATHS, worker);
                    barrier.wait();
                }
                usize::from(amx)
            }));
        }
        for step in 0..PATHS * (repeats + 1) {
            let start = Instant::now();
            barrier.wait();
            barrier.wait();
            if step >= PATHS {
                samples[step % PATHS].push(start.elapsed().as_secs_f64() * 1e6);
            }
        }
        for worker in workers {
            amx_workers += worker.join().unwrap();
        }
    });

    let medians = samples.map(|mut samples| {
        samples.sort_by(f64::total_cmp);
        samples[samples.len() / 2]
    });
    (medians, amx_workers)
}

fn projection_case(
    name: &str,
    n: usize,
    k: usize,
    prefill: usize,
    decode: usize,
    threads: usize,
    repeats: usize,
) {
    use crate::operators::matmul::matmul::MatMul;

    let rows = prefill + decode;
    let capacity = (rows.next_multiple_of(3) + 3).max(9);
    let weight = values(n * k, 157, 0.025);
    let input = values(capacity * k, 27, 0.5);
    let residual = values(capacity * n, 369, 0.5);
    let params = MatMulParams {
        a_row_step_macro: 3,
        b_row_step_macro: 128,
        column_step_macro: 64,
        a_row_step_micro: 3,
        b_row_step_micro: 32,
    };
    let mut baseline = vec![42.0f16; capacity * n];
    let mut shared = baseline.clone();
    let make = |out: *mut f16, shared: bool| unsafe {
        if name == "dense_down" {
            Operator::MatMulAdd(MatMulAdd::new_with_projection(
                input.as_ptr(),
                weight.as_ptr(),
                residual.as_ptr(),
                out,
                params,
                capacity,
                n,
                k,
                false,
                shared.then_some("shared-mixed"),
            ))
        } else {
            Operator::MatMul(MatMul::new_with_projection(
                input.as_ptr(),
                weight.as_ptr(),
                out,
                false,
                params,
                capacity,
                n,
                k,
                false,
                shared,
            ))
        }
    };
    let ops = [
        make(baseline.as_mut_ptr(), false),
        make(shared.as_mut_ptr(), true),
    ];
    let ([legacy_us, shared_us], amx_workers) =
        measure_variants(threads, repeats, |variant, worker| {
            ops[variant].run(
                prefill,
                decode,
                0,
                rows,
                threads,
                worker,
                &[],
                &mut Vec::new(),
            );
        });

    let uses_amx = amx_workers != 0 && prefill >= 8;
    if uses_amx {
        assert_eq!(amx_workers, threads, "inconsistent tile permissions");
        for (row, col) in [(0, 0), (prefill / 2, n / 2), (prefill - 1, n - 1)] {
            let dot: f32 = (0..k)
                .map(|i| input[row * k + i] as f32 * weight[col * k + i] as f32)
                .sum();
            let expected = if name == "dense_down" {
                dot + residual[row * n + col] as f32
            } else {
                dot
            };
            assert!(
                (shared[row * n + col] as f32 - expected).abs() < 0.001,
                "{name} row={row} col={col} got={} expected={expected}",
                shared[row * n + col] as f32
            );
        }
    }
    let avx_begin = if uses_amx { prefill * n } else { 0 };
    assert!(
        baseline[avx_begin..]
            .iter()
            .zip(&shared[avx_begin..])
            .all(|(old, new)| old.to_bits() == new.to_bits()),
        "{name} prefill={prefill} decode={decode}",
    );
    assert!(shared[rows * n..].iter().all(|&value| value == 42.0));

    println!(
        "{name} k={k} n={n} prefill={prefill} decode={decode} threads={threads} amx={uses_amx} legacy_us={legacy_us:.2} shared_us={shared_us:.2}"
    );
}

#[test]
fn shared_dense_projections_match_legacy_in_mixed_and_decode() {
    if !available() || !std::is_x86_feature_detected!("avx512fp16") {
        return;
    }
    for name in ["router", "dense_gate", "dense_up", "dense_down"] {
        for (prefill, decode) in [(0, 1), (0, 3), (0, 8), (7, 0), (8, 1), (32, 3), (9, 0)] {
            projection_case(name, 192, 128, prefill, decode, 2, 1);
        }
    }
}

#[test]
#[ignore = "use an optimized build for timing"]
fn benchmark_shared_dense_projections() {
    if !available() || !std::is_x86_feature_detected!("avx512fp16") {
        return;
    }
    for (name, n, k) in [
        ("router", 128, 2048),
        ("dense_gate", 6144, 2048),
        ("dense_up", 6144, 2048),
        ("dense_down", 2048, 6144),
    ] {
        for threads in [1, 12] {
            for (prefill, decode) in [(0, 1), (0, 3), (8, 1), (32, 3), (32, 0)] {
                projection_case(name, n, k, prefill, decode, threads, 49);
            }
        }
    }
}

#[test]
fn packed_projection_fp32_epilogues_match_reference() {
    if !available() {
        return;
    }
    let (rows, n, k) = (131, 128, 128);
    let input = values(rows * k, 27, 0.5);
    let weight = values(n * k, 157, 0.025);
    let residual = values(rows * n, 369, 0.5);
    let projection = PrefillProjection::pack(&weight, n, k).unwrap();
    let mut output = vec![42.0f16; (rows + 1) * n];
    for add in [false, true] {
        for worker in 0..3 {
            unsafe {
                projection.run_packed(
                    input.as_ptr(),
                    add.then_some(residual.as_ptr()),
                    output.as_mut_ptr(),
                    rows,
                    3,
                    worker,
                );
            }
        }
        for row in 0..rows {
            for col in 0..n {
                let dot: f32 = (0..k)
                    .map(|i| input[row * k + i] as f32 * weight[col * k + i] as f32)
                    .sum();
                let expected = if add {
                    dot + residual[row * n + col] as f32
                } else {
                    dot
                };
                assert!((output[row * n + col] as f32 - expected).abs() < 0.0003);
            }
        }
        assert!(output[rows * n..].iter().all(|&value| value == 42.0));
    }
}

fn qkv_case(
    prefill: usize,
    decode: usize,
    threads: usize,
    repeats: usize,
    depth: usize,
    kv: usize,
    groups: usize,
) {
    use crate::operators::matmul::matmul3::MatMul3;
    use crate::runtime::SequenceSlice;

    let width = 128;
    let rows = prefill + decode;
    let capacity = rows.max(9);
    let batch = decode + 1;
    let sequence = prefill + 5;
    let nq = kv * groups * width;
    let nkv = kv * width;
    let input = values(capacity * depth, 27, 0.5);
    let wq = values(nq * depth, 157, 0.025);
    let wk = values(nkv * depth, 193, 0.025);
    let wv = values(nkv * depth, 221, 0.025);
    let norm = vec![1.0f16; width];
    let rope: Vec<_> = (0..sequence)
        .flat_map(|pos| {
            (0..width / 2).flat_map(move |lane| {
                let angle = (pos * (lane + 1)) as f32 / width as f32;
                let (sin, cos) = angle.sin_cos();
                [cos as f16, sin as f16]
            })
        })
        .collect();
    let mut baseline = [
        vec![42.0f16; capacity * nq],
        vec![42.0f16; batch * sequence * nkv],
        vec![42.0f16; batch * sequence * nkv],
    ];
    let mut shared = baseline.clone();
    let make = |output: &mut [Vec<f16>; 3], shared| {
        Operator::MatMul3(MatMul3::new_with_projection(
            input.as_ptr(),
            wq.as_ptr(),
            output[0].as_mut_ptr(),
            wk.as_ptr(),
            output[1].as_mut_ptr(),
            wv.as_ptr(),
            output[2].as_mut_ptr(),
            norm.as_ptr(),
            norm.as_ptr(),
            rope.as_ptr(),
            sequence,
            batch,
            kv,
            groups,
            width,
            true,
            capacity,
            depth,
            3,
            128,
            64,
            3,
            32,
            shared,
        ))
    };
    let ops = [make(&mut baseline, false), make(&mut shared, true)];
    let slices: Vec<_> = (0..batch)
        .filter(|&slot| slot != 0 || prefill != 0)
        .map(|slot| SequenceSlice {
            batch_index: slot,
            next_sequence_index: if slot == 0 { 0 } else { 3 },
            token_start_index: if slot == 0 { 0 } else { prefill + slot - 1 },
            length: if slot == 0 { prefill } else { 1 },
            last_token_flag: true,
            lift_index: slot,
        })
        .collect();
    let ([legacy_us, shared_us], amx_workers) =
        measure_variants(threads, repeats, |variant, worker| {
            ops[variant].run(
                prefill,
                decode,
                0,
                rows,
                threads,
                worker,
                &slices,
                &mut Vec::new(),
            );
        });
    assert_eq!(amx_workers, threads);
    let mut error = 0.0;
    let mut norm = 0.0;
    for (projection, (old, new)) in baseline.iter().zip(&shared).enumerate() {
        let cols = if projection == 0 { nq } else { nkv };
        for (row, (old, new)) in old
            .chunks_exact(cols)
            .zip(new.chunks_exact(cols))
            .enumerate()
        {
            let is_prefill = if projection == 0 {
                row < prefill
            } else {
                row % batch == 0 && row / batch < prefill
            };
            if is_prefill && prefill >= 8 {
                for (&a, &b) in old.iter().zip(new) {
                    assert!(a.is_finite() && b.is_finite() && b != 42.0);
                    error += (a as f64 - b as f64).powi(2);
                    norm += (a as f64).powi(2);
                }
            } else {
                assert!(old.iter().zip(new).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
    let relative_l2 = if norm == 0.0 {
        0.0
    } else {
        (error / norm).sqrt()
    };
    assert!(relative_l2 < 0.03);
    println!(
        "qkv k={depth} n={} prefill={prefill} decode={decode} threads={threads} amx={} legacy_us={legacy_us:.2} shared_us={shared_us:.2} relative_l2={relative_l2:.5}",
        nq + 2 * nkv, prefill >= 8,
    );
}

#[test]
fn shared_qkv_mixed_and_decode_match_reference() {
    if !PrefillProjection::amx_ready() || !std::is_x86_feature_detected!("avx512fp16") {
        return;
    }
    for (prefill, decode) in [(0, 1), (0, 3), (7, 1), (8, 1), (32, 3), (33, 0)] {
        qkv_case(prefill, decode, 3, 1, 128, 2, 2);
    }
}

#[test]
#[ignore = "use an optimized build for timing"]
fn benchmark_shared_qkv() {
    if !PrefillProjection::amx_ready() || !std::is_x86_feature_detected!("avx512fp16") {
        return;
    }
    for threads in [1, 12] {
        for (prefill, decode) in [(0, 1), (0, 3), (8, 1), (32, 3), (32, 0)] {
            qkv_case(prefill, decode, threads, 49, 2048, 4, 8);
        }
    }
}

#[test]
#[ignore = "use an optimized build for large projection timings"]
fn benchmark_shared_large_projections() {
    assert!(PrefillProjection::amx_ready() && std::is_x86_feature_detected!("avx512fp16"));
    for (prefill, decode) in [(0, 8), (64, 8), (128, 8), (128, 0)] {
        for (name, n, k) in [
            ("router", 256, 4096),
            ("dense_gate", 11008, 4096),
            ("dense_up", 11008, 4096),
            ("dense_down", 4096, 11008),
        ] {
            projection_case(name, n, k, prefill, decode, 12, 21);
        }
        qkv_case(prefill, decode, 12, 21, 4096, 8, 4);
    }
}

#[target_feature(enable = "avx512fp16")]
unsafe fn reference_expert_sigmoid(input: f16) -> f16 {
    use std::arch::x86_64::{_mm512_set1_ph, _mm512_storeu_ph};
    let mut lanes = [0.0f16; 32];
    let sigmoid = crate::kernel::x86_64::f16_512::activation::sigmoid512(_mm512_set1_ph(input));
    _mm512_storeu_ph(lanes.as_mut_ptr(), sigmoid);
    lanes[0]
}

fn expert_projection_case(
    gate_up: bool,
    prefill: usize,
    decode: usize,
    experts: usize,
    hidden: usize,
    intermediate: usize,
    workers: usize,
    repeats: usize,
    interleave: bool,
) {
    use std::sync::atomic::AtomicUsize;

    use crate::operators::expert::expert_routing::ExpertRouting;
    use crate::operators::expert::{ExpertMatMulDown, ExpertMatMulSilu};
    use crate::operators::send_sync_ptr::MutPtr;

    let tokens = prefill + decode;
    let capacity = tokens.max(8);
    let topk = experts.min(8);
    let active_routes = tokens * topk;
    let mut queues = vec![Vec::new(); experts];
    let mut topk_indices = vec![0; capacity * topk];
    for token in 0..tokens {
        for slot in 0..topk {
            let expert = (token * topk + slot) % experts;
            queues[expert].push((token, slot));
            topk_indices[token * topk + slot] = expert;
        }
    }
    if interleave {
        for queue in &mut queues {
            if let Some(first_decode) = queue.iter().position(|&(token, _)| token >= prefill) {
                if first_decode != 0 {
                    queue.swap(first_decode, first_decode / 2);
                }
            }
        }
    }

    let mut indices = vec![0; experts * capacity];
    let mut scores = vec![0.0f16; experts * capacity];
    let mut compact = vec![0; capacity * topk + experts];
    let mut counts: Vec<_> = queues
        .iter()
        .map(|queue| AtomicUsize::new(queue.len()))
        .collect();
    let mut ordered_routes = Vec::new();
    for (expert, queue) in queues.iter().enumerate() {
        compact[capacity * topk + expert] = ordered_routes.len();
        for (offset, &(token, slot)) in queue.iter().enumerate() {
            let index = expert * capacity + offset;
            let score = ((token % 7 + 1) as f32 / 32.0) as f16;
            indices[index] = token;
            scores[index] = score;
            compact[token * topk + slot] = ordered_routes.len();
            ordered_routes.push((expert, token, score));
        }
    }
    let routing = ExpertRouting {
        expert_counts: MutPtr {
            ptr: counts.as_mut_ptr(),
        },
        index_tensor: MutPtr {
            ptr: indices.as_mut_ptr(),
        },
        score_tensor: MutPtr {
            ptr: scores.as_mut_ptr(),
        },
        topk_indices: MutPtr {
            ptr: topk_indices.as_mut_ptr(),
        },
        compact_rows: Some(MutPtr {
            ptr: compact.as_mut_ptr(),
        }),
        num_experts: experts,
        num_tokens: capacity,
        num_topk: topk,
        capacity_per_expert: capacity,
    };
    let (cols, depth, input_rows) = if gate_up {
        (intermediate, hidden, capacity)
    } else {
        (hidden, intermediate, capacity * topk)
    };
    let input = values(input_rows * depth, 27, 0.5);
    let weight = values(experts * cols * depth, 157, 0.025);
    let up_weight = if gate_up {
        values(weight.len(), 241, 0.025)
    } else {
        Vec::new()
    };
    let params = MatMulParams {
        a_row_step_macro: 3,
        b_row_step_macro: 128,
        column_step_macro: depth.min(128),
        a_row_step_micro: 3,
        b_row_step_micro: 32,
    };
    let mut legacy = vec![42.0f16; (capacity * topk + 1) * cols];
    let mut shared = legacy.clone();
    let make = |output: *mut f16, amx| unsafe {
        if gate_up {
            Operator::ExpertMatMulSilu(ExpertMatMulSilu::new_with_amx(
                input.as_ptr(),
                weight.as_ptr(),
                up_weight.as_ptr(),
                routing,
                output,
                capacity,
                cols,
                depth,
                experts,
                params.a_row_step_macro,
                params.b_row_step_macro,
                params.column_step_macro,
                params.a_row_step_micro,
                params.b_row_step_micro,
                false,
                amx,
            ))
        } else {
            Operator::ExpertMatMulDown(ExpertMatMulDown::new_with_amx(
                input.as_ptr(),
                weight.as_ptr(),
                routing,
                output,
                experts,
                capacity,
                intermediate,
                hidden,
                topk,
                params,
                false,
                amx,
            ))
        }
    };
    let operators = [
        make(legacy.as_mut_ptr(), false),
        make(shared.as_mut_ptr(), true),
    ];
    let ([legacy_us, shared_us], amx_workers) =
        measure_variants(workers, repeats, |variant, worker| {
            operators[variant].run(
                prefill,
                decode,
                0,
                tokens,
                workers,
                worker,
                &[],
                &mut Vec::new(),
            );
        });
    assert_eq!(amx_workers, workers);
    let uses_amx: Vec<_> = queues
        .iter()
        .flat_map(|queue| queue.chunks(32))
        .flat_map(|block| block.chunk_by(|a, b| (a.0 < prefill) == (b.0 < prefill)))
        .flat_map(|run| std::iter::repeat_n(run[0].0 < prefill && run.len() >= 8, run.len()))
        .collect();
    let amx_rows = uses_amx.iter().filter(|&&eligible| eligible).count();
    for (row, &(expert, token, score)) in ordered_routes.iter().enumerate() {
        let old = &legacy[row * cols..(row + 1) * cols];
        let new = &shared[row * cols..(row + 1) * cols];
        if !uses_amx[row] {
            assert!(
                old.iter().zip(new).all(|(a, b)| a.to_bits() == b.to_bits()),
                "AVX512 route row {row}, gate_up={gate_up}, token={token}"
            );
        } else {
            for col in [0, cols / 2, cols - 1] {
                let input_row = if gate_up { token } else { row };
                let dot = |weight: &[f16]| -> f32 {
                    (0..depth)
                        .map(|k| {
                            input[input_row * depth + k] as f32
                                * weight[(expert * cols + col) * depth + k] as f32
                        })
                        .sum()
                };
                let gate = dot(&weight) as f16;
                let expected = if gate_up {
                    (gate * unsafe { reference_expert_sigmoid(gate) } * dot(&up_weight) as f16)
                        as f32
                } else {
                    (gate * score) as f32
                };
                assert!(
                    (new[col] as f32 - expected).abs() < 0.002,
                    "gate_up={gate_up} row={row} col={col} got={} expected={expected}",
                    new[col] as f32
                );
            }
        }
    }
    assert!(shared[active_routes * cols..]
        .iter()
        .all(|&value| value == 42.0));
    let name = if gate_up {
        "expert_gate_up"
    } else {
        "expert_down"
    };
    println!("{name} experts={experts} k={depth} n={cols} prefill={prefill} decode={decode} workers={workers} amx_rows={amx_rows} legacy_us={legacy_us:.2} shared_us={shared_us:.2}");
}

#[test]
fn shared_expert_projections_preserve_mixed_decode_routes() {
    if !PrefillProjection::amx_ready() || !std::is_x86_feature_detected!("avx512fp16") {
        return;
    }
    for (prefill, decode, interleave) in
        [(0, 1, false), (0, 12, false), (8, 1, false), (35, 3, true)]
    {
        for gate_up in [false, true] {
            expert_projection_case(gate_up, prefill, decode, 4, 128, 128, 3, 1, interleave);
        }
    }
}

#[test]
#[ignore = "use an optimized build for MoE operator timings"]
fn benchmark_shared_expert_projections() {
    assert!(PrefillProjection::amx_ready() && std::is_x86_feature_detected!("avx512fp16"));
    for (prefill, decode) in [(0, 1), (0, 8), (64, 8), (128, 8), (256, 8), (256, 0)] {
        for gate_up in [false, true] {
            expert_projection_case(gate_up, prefill, decode, 128, 2048, 768, 12, 21, false);
        }
    }
}

fn o_projection_case(
    n: usize,
    k: usize,
    prefill: usize,
    decode: usize,
    lifted: bool,
    threads: usize,
    repeats: usize,
) {
    let rows = if lifted { decode } else { prefill + decode };
    let capacity = (prefill + decode + 1).next_multiple_of(3);
    let input = values(capacity * k, 27, 0.5);
    let residual = values(capacity * n, 369, 0.5);
    let weight = values(n * k, 157, 0.025);
    let params = MatMulParams {
        a_row_step_macro: 3,
        b_row_step_macro: 256,
        column_step_macro: 128,
        a_row_step_micro: 3,
        b_row_step_micro: 32,
    };
    let mut outputs: [Vec<f16>; 5] = std::array::from_fn(|_| vec![42.0; capacity * n]);
    let modes = [
        None,
        Some("shared"),
        Some("shared-mixed"),
        Some("shared-fused"),
        None,
    ];
    let ops = outputs
        .each_mut()
        .into_iter()
        .zip(modes)
        .enumerate()
        .map(|(variant, (out, mode))| unsafe {
            let mut params = params;
            if variant == 4 {
                params.b_row_step_macro = 64;
            }
            Operator::MatMulAdd(MatMulAdd::new_with_projection(
                input.as_ptr(),
                weight.as_ptr(),
                residual.as_ptr(),
                out.as_mut_ptr(),
                params,
                capacity,
                n,
                k,
                lifted,
                mode,
            ))
        })
        .collect::<Vec<_>>();
    let ([legacy, shared, split, fused, legacy64], amx_workers) =
        measure_paths(threads, repeats, |mode, worker| {
            ops[mode].run(
                prefill,
                decode,
                decode,
                prefill + decode,
                threads,
                worker,
                &[],
                &mut Vec::new(),
            );
        });
    assert_eq!(amx_workers, threads);
    let mut decode_differences = 0;
    for row in 0..rows {
        let output_range = row * n..(row + 1) * n;
        let amx = !lifted && prefill > 0 && rows >= MIN_ROWS;
        if !amx {
            for variant in &outputs[1..] {
                assert!(outputs[0][output_range.clone()]
                    .iter()
                    .zip(&variant[output_range.clone()])
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        } else {
            for col in [0, n / 2, n - 1] {
                let dot: f32 = (0..k)
                    .map(|i| input[row * k + i] as f32 * weight[col * k + i] as f32)
                    .sum();
                let expected = dot + residual[row * n + col] as f32;
                assert!((outputs[3][row * n + col] as f32 - expected).abs() < 0.002);
            }
            if row >= prefill {
                decode_differences += outputs[1][output_range.clone()]
                    .iter()
                    .zip(&outputs[3][output_range])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
        }
    }
    for out in &outputs {
        assert!(out[rows * n..].iter().all(|&value| value == 42.0));
    }
    if !lifted && prefill > 0 && decode > 0 && rows >= MIN_ROWS {
        assert!(decode_differences > 0);
    }
    println!("oproj prefill={prefill} decode={decode} lifted={lifted} threads={threads} legacy_us={legacy:.2} shared_us={shared:.2} split_us={split:.2} fused_us={fused:.2} legacy64_us={legacy64:.2} decode_differences={decode_differences}");
}

#[test]
fn o_projection_fused_mixed_preserves_decode_only_and_lifted_rows() {
    if !PrefillProjection::amx_ready() || !std::is_x86_feature_detected!("avx512fp16") {
        return;
    }
    for (prefill, decode, lifted) in [
        (0, 1, false),
        (0, 8, false),
        (7, 1, false),
        (8, 1, false),
        (6, 1, false),
        (32, 3, false),
        (32, 1, true),
    ] {
        o_projection_case(128, 128, prefill, decode, lifted, 2, 1);
    }
}

#[test]
#[ignore = "use an optimized build for O projection timings"]
fn benchmark_o_projection_fused_mixed() {
    assert!(PrefillProjection::amx_ready() && std::is_x86_feature_detected!("avx512fp16"));
    for threads in [1, 12] {
        for (prefill, decode) in [(0, 1), (0, 3), (0, 8), (7, 1), (8, 1), (32, 3), (128, 8)] {
            o_projection_case(N, K, prefill, decode, false, threads, 49);
        }
    }
}
