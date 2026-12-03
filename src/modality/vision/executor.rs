//! 图片自建简单 executor pool：仿 `ExecutorPool` 的常驻线程 SPMD 回放，
//! 但刻意从简——无 Scheduler/SlotState/ScheduleTask，**一个 AtomicUsize
//! （pending）即全部调度状态**：提交=置 patch 行数，完成=tid0 归零。
//!
//! 主线程 `run(paths)` 直接 for 循环图片名 list，逐图：单线程解码+填表
//! （`processor.update_path`，图外零入队）→ `pending.store(total)` →
//! AdaptiveWait 等归零 → 拷贝活跃行隐藏态。视觉图恒 prefill、slices 恒空。
//!
//! 线程组常驻不停（serving/tests/test_utils.rs 起池不收尾先例），无
//! stop/join/Drop 负担；与主 ExecutorPool 并存互不干扰。后续并入主池时
//! 本驱动替换为 submit_vision 通道即可，算子与 processor 不动。

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::feature::FeatureMeta;
use crate::operator::Operator;
use crate::runtime::executor::sync::{AdaptiveWait, SpinBarrier};

use super::processor::VisionProcessor;

pub struct VisionExecutor {
    processor: VisionProcessor,
    thread_num: usize,
    /// 唯一调度原子：0=空闲，>0=待重放 patch 行数。
    pending: Arc<AtomicUsize>,
}

/// 单图回放输出：元信息 + 活跃行隐藏态（`[total_patches, hidden_size]`
/// 行主序拷贝；padding 行永不消费）。
pub struct VisionOutput {
    pub meta: FeatureMeta,
    pub hidden: Vec<f32>,
}

impl VisionExecutor {
    /// 起 thread_num 常驻 worker（仿 ExecutorPool::start，不停不 join）。
    pub fn new(processor: VisionProcessor) -> Self {
        let thread_num = processor.thread_num();
        let pending = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(SpinBarrier::new(thread_num));
        let operators = Arc::clone(processor.operators());

        for thread_id in 0..thread_num {
            let ops = Arc::clone(&operators);
            let barrier = Arc::clone(&barrier);
            let pending = Arc::clone(&pending);

            std::thread::Builder::new()
                .name(format!("vision-worker-{thread_id}"))
                .spawn(move || {
                    Self::run_worker(ops, &barrier, pending, thread_num, thread_id);
                })
                .expect("failed to spawn vision worker thread");
        }

        Self {
            processor,
            thread_num,
            pending,
        }
    }

    /// run_worker / execute_operators 极简同构：AdaptiveWait 唤醒 +
    /// 起始屏障 + 逐算子 SPMD + 每算子后屏障 + tid0 复位。
    fn run_worker(
        ops: Arc<[Operator<f32>]>,
        barrier: &SpinBarrier,
        pending: Arc<AtomicUsize>,
        thread_num: usize,
        thread_id: usize,
    ) {
        let mut wait = AdaptiveWait::default();
        let mut slots = Vec::new();
        loop {
            wait.wait(|| pending.load(Ordering::Acquire) > 0);
            barrier.wait();
            // total 必须在起始屏障之后读：末屏障后 tid0 归零前，快 worker
            // 可能以陈旧行数再次醒来并提前进入下一轮起始屏障；屏障放行
            // 意味着 tid0 已见到新提交，此时 pending 恒为新值直到本轮
            // 末屏障，全体 worker 读到一致的行数。
            let total = pending.load(Ordering::Acquire);
            for op in ops.iter() {
                op.run(0, 0, 0, total, thread_num, thread_id, &[], &mut slots);
                barrier.wait();
            }
            // tid0 只在末屏障（全体算子完成）后归零；其余 worker 复位后
            // 只读 pending 不触缓冲，主线程见零才写下一图侧缓冲，无竞态。
            if thread_id == 0 {
                pending.store(0, Ordering::Release);
            }
        }
    }

    /// 主线程驱动：for 循环图片名 list，逐图提交-等待-收集。
    /// 坏路径 Err 传播时 pending 未被污染，后续 run 可继续。
    pub fn run<P: AsRef<Path>>(&mut self, paths: &[P]) -> anyhow::Result<Vec<VisionOutput>> {
        let mut outputs = Vec::with_capacity(paths.len());
        let mut wait = AdaptiveWait::default();
        for path in paths {
            self.processor.update_path(path)?;
            let total = self.processor.total_patches();
            self.pending.store(total, Ordering::Release);
            wait.wait(|| self.pending.load(Ordering::Acquire) == 0);

            let meta = self.processor.meta().expect("meta set by update_path");
            let hidden_size = self.processor.output().shape[1];
            let hidden = unsafe {
                std::slice::from_raw_parts(self.processor.output().data, total * hidden_size)
            }
            .to_vec();
            outputs.push(VisionOutput { meta, hidden });
        }
        Ok(outputs)
    }

    pub fn processor(&self) -> &VisionProcessor {
        &self.processor
    }

    pub fn thread_num(&self) -> usize {
        self.thread_num
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::VisionConfig;
    use crate::feature::kernel::{fill_pixel_values, plan_batch as feature_plan_batch};
    use crate::feature::{PreprocessConfig, RgbImage};
    use crate::mem_mgr::mem_pool::GlobalMemPool;
    use crate::tensor::GlobalOperatorQueue;
    use crate::transformer::tensor_name::VISUAL_SCOPE;
    use rand::RngExt;
    use std::collections::HashMap;

    use super::super::plan_batch as vision_plan_batch;

    fn init_weights(vision: &VisionConfig) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let hidden = vision.hidden_size;
        let patch_dim =
            vision.in_channels * vision.temporal_patch_size * vision.patch_size * vision.patch_size;
        let weight: Vec<f32> = (0..hidden * patch_dim)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 2500.0)
            .collect();
        let bias: Vec<f32> = (0..hidden)
            .map(|j| ((j * 13) % 29) as f32 / 100.0 - 0.14)
            .collect();
        let pos: Vec<f32> = (0..vision.num_position_embeddings * hidden)
            .map(|i| (((i * 31) % 89) as f32 - 44.0) / 400.0)
            .collect();
        let mut parameters = HashMap::new();
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.weight"),
            weight.clone(),
        );
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.bias"),
            bias.clone(),
        );
        parameters.insert(format!("{VISUAL_SCOPE}.pos_embed.weight"), pos.clone());
        f32::init_global(parameters);
        f32::init_operator_queue();
        (weight, bias, pos)
    }

    fn small_budget() -> PreprocessConfig {
        PreprocessConfig {
            max_pixels: Some(64 * 64),
            ..Default::default()
        }
    }

    fn make_processor(vision: &VisionConfig, thread_num: usize) -> VisionProcessor {
        VisionProcessor::new(small_budget(), vision, thread_num, VISUAL_SCOPE)
    }

    /// 写测试 PNG，返回 (path, 原始 RGB 字节)。
    fn write_png(dir: &Path, name: &str, w: usize, h: usize, data: &[u8]) -> std::path::PathBuf {
        let path = dir.join(name);
        let mut buf = image::RgbImage::new(w as u32, h as u32);
        for (px, chunk) in buf.pixels_mut().zip(data.chunks_exact(3)) {
            *px = image::Rgb([chunk[0], chunk[1], chunk[2]]);
        }
        buf.save(&path).unwrap();
        path
    }

    fn random_image(w: usize, h: usize) -> Vec<u8> {
        let mut rng = rand::rng();
        (0..w * h * 3)
            .map(|_| rng.random_range(0..=255u8))
            .collect()
    }

    /// 独立单线程参考：kernel 直算像素 + 朴素 GEMM + bias + 插值 pos。
    fn reference_hidden(
        data: &[u8],
        w: usize,
        h: usize,
        vision: &VisionConfig,
        weight: &[f32],
        bias: &[f32],
        pos: &[f32],
    ) -> Vec<f32> {
        let cfg = small_budget();
        let img = RgbImage::new(w, h, data);
        let (plans, total) = feature_plan_batch(&[img], &cfg).unwrap();
        let patch_dim = cfg.patch_dim();
        let mut pixels = vec![0.0f32; total * patch_dim];
        fill_pixel_values(&img, &plans[0], &cfg, &mut pixels);

        let plan = vision_plan_batch(&[plans[0].grid], vision);
        let hidden_size = vision.hidden_size;
        let mut out = vec![0.0f32; total * hidden_size];
        for r in 0..total {
            for j in 0..hidden_size {
                let mut acc = bias[j];
                for k in 0..4 {
                    acc += plan.interp_weights[r][k]
                        * pos[plan.interp_indices[r][k] * hidden_size + j];
                }
                for k in 0..patch_dim {
                    acc += pixels[r * patch_dim + k] * weight[j * patch_dim + k];
                }
                out[r * hidden_size + j] = acc;
            }
        }
        out
    }

    fn assert_close(got: &[f32], expect: &[f32]) {
        assert_eq!(got.len(), expect.len());
        for (i, (&a, &b)) in got.iter().zip(expect.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-3 * b.abs().max(1.0),
                "elem {i}: got {a}, expect {b}"
            );
        }
    }

    /// 1/2/4 线程逐位等价门禁 + 顺序 PNG list 各图对独立单线程参考。
    #[test]
    fn thread_counts_bitwise_equivalent_and_match_reference() {
        let vision = VisionConfig::default();
        let (weight, bias, pos) = init_weights(&vision);
        let dir = tempfile::tempdir().unwrap();
        let da = random_image(64, 64); // 16 行
        let db = random_image(96, 64); // 超预算缩小 → 8 行
        let pa = write_png(dir.path(), "a.png", 64, 64, &da);
        let pb = write_png(dir.path(), "b.png", 96, 64, &db);

        let expect_a = reference_hidden(&da, 64, 64, &vision, &weight, &bias, &pos);
        let expect_b = reference_hidden(&db, 96, 64, &vision, &weight, &bias, &pos);

        let mut baseline: Option<Vec<Vec<f32>>> = None;
        for thread_num in [1usize, 2, 4] {
            let mut executor = VisionExecutor::new(make_processor(&vision, thread_num));
            let outs = executor.run(&[&pa, &pb]).unwrap();
            assert_eq!(outs.len(), 2);
            assert_eq!(outs[0].meta.total_patches, 16);
            assert_eq!(outs[0].meta.grid_thw, [1, 4, 4]);
            assert_eq!(outs[1].meta.total_patches, 8);
            assert_eq!(outs[1].meta.grid_thw, [1, 2, 4]);
            assert_close(&outs[0].hidden, &expect_a);
            assert_close(&outs[1].hidden, &expect_b);

            let hiddens: Vec<Vec<f32>> = outs.into_iter().map(|o| o.hidden).collect();
            if let Some(base) = &baseline {
                assert_eq!(&hiddens, base, "thread_num {thread_num} differs bitwise");
            } else {
                baseline = Some(hiddens);
            }
        }
    }

    /// 坏路径 Err 传播且后续 run 可继续（pending 未被污染）。
    #[test]
    fn bad_path_err_then_next_run_recovers() {
        let vision = VisionConfig::default();
        let (weight, bias, pos) = init_weights(&vision);
        let dir = tempfile::tempdir().unwrap();
        let data = random_image(64, 64);
        let good = write_png(dir.path(), "good.png", 64, 64, &data);
        let bad = dir.path().join("nope.png");

        let mut executor = VisionExecutor::new(make_processor(&vision, 2));
        assert!(executor.run(&[&bad]).is_err());

        let outs = executor.run(&[&good]).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].meta.total_patches, 16);
        assert_close(
            &outs[0].hidden,
            &reference_hidden(&data, 64, 64, &vision, &weight, &bias, &pos),
        );
    }

    /// 同一 executor 连续多轮 run：图不重建，跨请求缓冲复用无残留。
    #[test]
    fn repeated_runs_reuse_graph() {
        let vision = VisionConfig::default();
        let (weight, bias, pos) = init_weights(&vision);
        let dir = tempfile::tempdir().unwrap();
        let mut executor = VisionExecutor::new(make_processor(&vision, 4));

        for round in 0..3 {
            let data = random_image(64, 64);
            let path = write_png(dir.path(), &format!("r{round}.png"), 64, 64, &data);
            let outs = executor.run(&[&path]).unwrap();
            assert_eq!(outs[0].meta.total_patches, 16);
            assert_close(
                &outs[0].hidden,
                &reference_hidden(&data, 64, 64, &vision, &weight, &bias, &pos),
            );
        }
    }
}
