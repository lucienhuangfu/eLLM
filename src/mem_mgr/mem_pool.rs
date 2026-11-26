use once_cell::sync::Lazy;
use regex::{Regex, RegexSet};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::allocator::AlignedBox;

static REGEX_SET: Lazy<RegexSet> = Lazy::new(|| {
    RegexSet::new(&[
        r"model\.layers\.\d+\.self_attn\.(k_position|v_position|key_position|value)",
        r".*\.weight",
        r"model\.layers\.\d+\.(.*)",
        r"model.*\.output",
        r"model.*\.input_layernorm",
        r"model.*\.post_attention_layernorm",
        r"model.*\.(q|k|v|o)_proj\.output",
    ])
    .unwrap()
});

static LAYER_SHARED_REGEX: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"model\.layers\.\d+\.(.*)").unwrap());

#[derive(Debug, Clone)]
enum MemoryBlock<T> {
    Full(Arc<AlignedBox<T>>),
    Sub {
        parent: Arc<AlignedBox<T>>,
        offset: usize,
        size: usize,
    },
}

impl<T> MemoryBlock<T> {
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        match self {
            MemoryBlock::Full(boxed) => boxed.as_ptr(),
            MemoryBlock::Sub { parent, offset, .. } => parent.as_ptr_offset(*offset),
        }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        match self {
            MemoryBlock::Full(boxed) => boxed.as_mut_ptr(),
            MemoryBlock::Sub { parent, offset, .. } => parent.as_mut_ptr_offset(*offset),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            MemoryBlock::Full(boxed) => boxed.len(),
            MemoryBlock::Sub { size, .. } => *size,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        match self {
            MemoryBlock::Full(boxed) => boxed.as_slice(),
            MemoryBlock::Sub {
                parent,
                offset,
                size,
            } => unsafe { std::slice::from_raw_parts(parent.as_ptr().add(*offset), *size) },
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            MemoryBlock::Full(boxed) => unsafe {
                std::slice::from_raw_parts_mut(boxed.as_mut_ptr(), boxed.len())
            },
            MemoryBlock::Sub {
                parent,
                offset,
                size,
            } => unsafe {
                std::slice::from_raw_parts_mut(parent.as_mut_ptr_offset(*offset), *size)
            },
        }
    }
}

#[derive(Debug)]
pub struct MemPool<T> {
    blocks: HashMap<String, MemoryBlock<T>>,
    parameters: HashMap<String, Vec<T>>,
    aligned_parameters: HashMap<String, AlignedBox<T>>,
    strict_weights: bool,
}

#[derive(Debug, Default)]
pub struct ScratchPool<T> {
    blocks: HashMap<String, AlignedBox<T>>,
}

unsafe impl<T: Send> Send for MemPool<T> {}
unsafe impl<T: Sync> Sync for MemPool<T> {}

// 全局单例支持
static GLOBAL_MEM_POOL_F32: Lazy<Mutex<Option<MemPool<f32>>>> = Lazy::new(|| Mutex::new(None));
static GLOBAL_MEM_POOL_F16: Lazy<Mutex<Option<MemPool<f16>>>> = Lazy::new(|| Mutex::new(None));
static GLOBAL_SCRATCH_BOOL: Lazy<Mutex<ScratchPool<bool>>> =
    Lazy::new(|| Mutex::new(ScratchPool::new()));
static GLOBAL_SCRATCH_USIZE: Lazy<Mutex<ScratchPool<usize>>> =
    Lazy::new(|| Mutex::new(ScratchPool::new()));

pub trait GlobalMemPool {
    fn init_global(parameters: HashMap<String, Vec<Self>>)
    where
        Self: Sized + Default + Copy;
    fn init_global_strict(parameters: HashMap<String, Vec<Self>>)
    where
        Self: Sized + Default + Copy;
    fn init_global_strict_aligned(parameters: HashMap<String, AlignedBox<Self>>)
    where
        Self: Sized + Default + Copy;
    fn with_global<F, R>(f: F) -> R
    where
        Self: Sized + Default + Copy,
        F: FnOnce(&mut MemPool<Self>) -> R;
}

pub trait GlobalScratchPool: Copy + Default {
    fn with_scratch_pool<F, R>(f: F) -> R
    where
        F: FnOnce(&mut ScratchPool<Self>) -> R;
}

impl GlobalMemPool for f32 {
    fn init_global(parameters: HashMap<String, Vec<f32>>) {
        let mut pool = GLOBAL_MEM_POOL_F32
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *pool = Some(MemPool::new(parameters));
    }

    fn init_global_strict(parameters: HashMap<String, Vec<f32>>) {
        let mut pool = GLOBAL_MEM_POOL_F32
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *pool = Some(MemPool::new_strict(parameters));
    }

    fn init_global_strict_aligned(parameters: HashMap<String, AlignedBox<f32>>) {
        let mut pool = GLOBAL_MEM_POOL_F32
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *pool = Some(MemPool::new_strict_aligned(parameters));
    }

    fn with_global<F, R>(f: F) -> R
    where
        F: FnOnce(&mut MemPool<f32>) -> R,
    {
        let mut pool = GLOBAL_MEM_POOL_F32
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let pool = pool
            .as_mut()
            .expect("Global MemPool not initialized for f32");
        f(pool)
    }
}

impl GlobalMemPool for f16 {
    fn init_global(parameters: HashMap<String, Vec<f16>>) {
        let mut pool = GLOBAL_MEM_POOL_F16
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *pool = Some(MemPool::new(parameters));
    }

    fn init_global_strict(parameters: HashMap<String, Vec<f16>>) {
        let mut pool = GLOBAL_MEM_POOL_F16
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *pool = Some(MemPool::new_strict(parameters));
    }

    fn init_global_strict_aligned(parameters: HashMap<String, AlignedBox<f16>>) {
        let mut pool = GLOBAL_MEM_POOL_F16
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *pool = Some(MemPool::new_strict_aligned(parameters));
    }

    fn with_global<F, R>(f: F) -> R
    where
        F: FnOnce(&mut MemPool<f16>) -> R,
    {
        let mut pool = GLOBAL_MEM_POOL_F16
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let pool = pool
            .as_mut()
            .expect("Global MemPool not initialized for f16");
        f(pool)
    }
}

impl GlobalScratchPool for bool {
    fn with_scratch_pool<F, R>(f: F) -> R
    where
        F: FnOnce(&mut ScratchPool<bool>) -> R,
    {
        let mut pool = GLOBAL_SCRATCH_BOOL.lock().unwrap();
        f(&mut pool)
    }
}

impl GlobalScratchPool for usize {
    fn with_scratch_pool<F, R>(f: F) -> R
    where
        F: FnOnce(&mut ScratchPool<usize>) -> R,
    {
        let mut pool = GLOBAL_SCRATCH_USIZE.lock().unwrap();
        f(&mut pool)
    }
}

impl<T> ScratchPool<T>
where
    T: Copy + Default,
{
    pub fn new() -> Self {
        Self {
            blocks: HashMap::new(),
        }
    }

    pub fn get_init(&mut self, name: &str, len: usize, value: T) -> *mut T {
        assert!(len > 0, "Scratch allocation length must be greater than 0");

        let needs_alloc = self
            .blocks
            .get(name)
            .map_or(true, |block| block.len() < len);

        if needs_alloc {
            self.blocks
                .insert(name.to_string(), AlignedBox::allocate_init(len, value));
        } else {
            self.blocks.get_mut(name).unwrap().as_mut_slice()[..len].fill(value);
        }

        self.blocks.get_mut(name).unwrap().as_mut_ptr()
    }
}

impl<T> MemPool<T>
where
    T: Copy + Default,
{
    pub fn new(parameters: HashMap<String, Vec<T>>) -> Self {
        Self::build(parameters, false)
    }

    pub fn new_strict(parameters: HashMap<String, Vec<T>>) -> Self {
        Self::build(parameters, true)
    }

    fn build(parameters: HashMap<String, Vec<T>>, strict_weights: bool) -> Self {
        let mut pool = Self {
            blocks: HashMap::new(),
            parameters,
            aligned_parameters: HashMap::new(),
            strict_weights,
        };

        pool.merge_expert_parameters();
        pool
    }

    pub fn new_strict_aligned(parameters: HashMap<String, AlignedBox<T>>) -> Self {
        let mut pool = Self {
            blocks: HashMap::new(),
            parameters: HashMap::new(),
            aligned_parameters: parameters,
            strict_weights: true,
        };
        pool.merge_expert_parameters();
        pool
    }

    fn merge_expert_parameters(&mut self) {
        let mut expert_groups: HashMap<String, Vec<(usize, String)>> = HashMap::new();
        for key in self.parameters.keys().chain(self.aligned_parameters.keys()) {
            if key.contains("experts.") && key.ends_with("proj.weight") {
                if let Some((before_experts, after_experts)) = key.split_once("experts.") {
                    if let Some((idx_str, suffix)) = after_experts.split_once('.') {
                        if let Ok(expert_idx) = idx_str.parse::<usize>() {
                            let base_key = format!("{}experts.{}", before_experts, suffix);
                            expert_groups
                                .entry(base_key)
                                .or_default()
                                .push((expert_idx, key.clone()));
                        }
                    }
                }
            }
        }

        for (base_key, mut experts) in expert_groups {
            experts.sort_by_key(|(idx, _)| *idx);
            // Copy each expert's data directly into the AlignedBox, skipping
            // the intermediate Vec to avoid an extra copy.
            // 直接将每个 expert 的数据拷贝到 AlignedBox，省去中间 Vec 的额外拷贝。
            let total_len: usize = experts
                .iter()
                .filter_map(|(_, key)| {
                    self.parameters
                        .get(key)
                        .map(|v| v.len())
                        .or_else(|| self.aligned_parameters.get(key).map(|v| v.len()))
                })
                .sum();
            let mut base_box = AlignedBox::<T>::allocate(total_len);
            let mut expert_sizes = Vec::with_capacity(experts.len());
            let mut offset = 0usize;
            for (_, key) in &experts {
                if let Some(data) = self.parameters.remove(key) {
                    expert_sizes.push(data.len());
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            base_box.as_mut_ptr().add(offset),
                            data.len(),
                        );
                    }
                    offset += data.len();
                } else if let Some(data) = self.aligned_parameters.remove(key) {
                    expert_sizes.push(data.len());
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            base_box.as_mut_ptr().add(offset),
                            data.len(),
                        );
                    }
                    offset += data.len();
                }
            }
            debug_assert_eq!(offset, total_len);
            let parent_arc = Arc::new(base_box);

            self.blocks
                .insert(base_key.clone(), MemoryBlock::Full(parent_arc.clone()));

            let mut offset = 0usize;
            for ((_, key), &size) in experts.iter().zip(expert_sizes.iter()) {
                self.blocks.insert(
                    key.clone(),
                    MemoryBlock::Sub {
                        parent: parent_arc.clone(),
                        offset,
                        size,
                    },
                );
                offset += size;
            }
        }
    }

    pub fn get(&mut self, name: &str, shape: &[usize]) -> *mut T {
        self.get_block(name, shape).as_mut_ptr()
    }

    /// Copy an allocated tensor range without creating a missing block.
    ///
    /// # Safety
    /// The caller must ensure the selected range is initialized and no operator
    /// is accessing it concurrently.
    pub unsafe fn snapshot(&self, name: &str, start: usize, len: usize) -> Option<Vec<T>> {
        let block = self.blocks.get(name)?;
        let end = start.checked_add(len)?;
        if end > block.len() {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(block.as_ptr().add(start), len) }.to_vec())
    }

    pub fn get_scratch(&mut self, name: &str, len: usize, value: T) -> *mut T {
        self.get_or_allocate_full(name, len, Some(value))
            .as_mut_ptr()
    }

    fn block_has_capacity(block: &MemoryBlock<T>, size: usize) -> bool {
        match block {
            MemoryBlock::Full(boxed) => boxed.len() >= size,
            MemoryBlock::Sub {
                size: block_size, ..
            } => *block_size >= size,
        }
    }

    fn get_existing_if_valid(&mut self, name: &str, size: usize) -> Option<&mut MemoryBlock<T>> {
        if self
            .blocks
            .get(name)
            .map_or(false, |block| Self::block_has_capacity(block, size))
        {
            self.blocks.get_mut(name)
        } else {
            None
        }
    }

    fn insert_full_from_vec(&mut self, name: &str, data: Vec<T>) -> &mut MemoryBlock<T> {
        let len = data.len();
        let mut boxed = AlignedBox::allocate(len);
        boxed.as_mut_slice().copy_from_slice(&data);
        self.blocks
            .insert(name.to_string(), MemoryBlock::Full(Arc::new(boxed)));
        self.blocks.get_mut(name).unwrap()
    }

    /// Replace a weight entry with a pre-packed `AlignedBox`, freeing the
    /// original. Returns a pointer to the packed data (valid for the pool's
    /// lifetime). This eliminates the duplicate between the operator's
    /// Box<[T]> and the pool's original weight.
    /// 用预打包的 AlignedBox 替换权重条目，释放原始数据，消除双份存储。
    pub fn replace_weight(&mut self, name: &str, packed: AlignedBox<T>) -> *const T {
        let ptr = packed.as_ptr();
        self.blocks
            .insert(name.to_string(), MemoryBlock::Full(Arc::new(packed)));
        ptr
    }

    /// Remove a weight entry from the pool, freeing its memory.
    /// Use after packing: the operator's `Box<[T]>` holds the only copy.
    /// 从池中移除权重条目并释放内存。用于 pack 后消除双份存储。
    pub fn remove(&mut self, name: &str) {
        // Expert shards are represented as Sub blocks that share the same
        // parent allocation as the combined weight. Removing only the Full
        // entry leaves every shard's Arc alive and retains the entire original
        // tensor after an operator has produced its packed copy.
        let parent = match self.blocks.get(name) {
            Some(MemoryBlock::Full(parent)) => Some(Arc::clone(parent)),
            _ => None,
        };
        self.blocks.remove(name);
        if let Some(parent) = parent {
            self.blocks.retain(|_, block| {
                !matches!(block, MemoryBlock::Sub { parent: child_parent, .. }
                    if Arc::ptr_eq(child_parent, &parent))
            });
        }
    }

    fn get_or_allocate_full(
        &mut self,
        name: &str,
        size: usize,
        init: Option<T>,
    ) -> &mut MemoryBlock<T> {
        assert!(
            size > 0,
            "Memory pool allocation size must be greater than 0"
        );

        if self.get_existing_if_valid(name, size).is_none() {
            // Use allocate_zero (write_bytes) instead of allocate_init
            // (scalar loop) for the common zero-init path.
            let boxed = match init {
                Some(value) => AlignedBox::allocate_init(size, value),
                None => AlignedBox::allocate_zero(size),
            };
            self.blocks
                .insert(name.to_string(), MemoryBlock::Full(Arc::new(boxed)));
        } else if let Some(value) = init {
            self.blocks.get_mut(name).unwrap().as_mut_slice()[..size].fill(value);
        }

        self.blocks.get_mut(name).unwrap()
    }

    fn get_block(&mut self, name: &str, shape: &[usize]) -> &mut MemoryBlock<T> {
        let size: usize = shape.iter().product();

        if self.get_existing_if_valid(name, size).is_some() {
            return self.blocks.get_mut(name).unwrap();
        }

        for m in REGEX_SET.matches(name) {
            match m {
                0 | 3..=6 => {
                    return self.get_or_allocate_full(name, size, None);
                }
                1 => {
                    if self.blocks.contains_key(name) {
                        return self.blocks.get_mut(name).unwrap();
                    }

                    if let Some(data) = self.aligned_parameters.remove(name) {
                        if self.strict_weights {
                            assert_eq!(data.len(), size, "Strict weight shape mismatch for {name}");
                        }
                        self.blocks
                            .insert(name.to_string(), MemoryBlock::Full(Arc::new(data)));
                        return self.blocks.get_mut(name).unwrap();
                    } else if let Some(data) = self.parameters.remove(name) {
                        if self.strict_weights {
                            assert_eq!(
                                data.len(),
                                size,
                                "Strict weight shape mismatch for {name}: expected {size} values for shape {:?}, got {}",
                                shape,
                                data.len()
                            );
                        }
                        return self.insert_full_from_vec(name, data);
                    } else {
                        if self.strict_weights && !name.contains("position_embedding") {
                            panic!(
                                "Strict weight loading failed: missing parameter {name} for shape {:?} ({size} values)",
                                shape
                            );
                        }
                        // Non-strict mode keeps unit tests and synthetic operators lightweight.
                        return self.get_or_allocate_full(name, size, None);
                    }
                }
                2 => {
                    if let Some(captures) = LAYER_SHARED_REGEX.captures(name) {
                        let suffix = captures.get(1).unwrap().as_str();
                        // K/V projection outputs must be per-layer (KV cache persistence)
                        if suffix.contains("k_proj.output") || suffix.contains("v_proj.output") {
                            return self.get_or_allocate_full(name, size, None);
                        }
                        let key_name = suffix.to_string();
                        return self.get_or_allocate_full(&key_name, size, None);
                    } else {
                        return self.get_or_allocate_full(name, size, None);
                    }
                }
                _ => panic!(),
            }
        }

        panic!("No matching pattern found for tensor name: {}", name);
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_get() {
        let mut parameters = HashMap::new();
        parameters.insert(
            "model.layers.0.self_attn.v_proj.weight".to_string(),
            vec![1.0f32, 2.0f32],
        );
        parameters.insert(
            "model.embed_tokens.weight".to_string(),
            vec![3.0f32, 4.0f32],
        );

        let mut pool: MemPool<f32> = MemPool::new(parameters);

        let name1 = String::from("model.layers.0.self_attn.v_proj.weight");
        let name2 = String::from("model.embed_tokens.weight");
        let p1 = pool.get(&name1, &[2]);
        let p2 = pool.get(&name2, &[2]);
        assert_ne!(p1, p2);

        let k = String::from("model.layers.0.self_attn.k_proj.output");
        let v = String::from("model.layers.0.self_attn.v_proj.output");
        let p1 = pool.get(&k, &[2]);
        let p2 = pool.get(&v, &[2]);
        assert_ne!(p1, p2);

        let layer1 = String::from("model.layers.0.input_layernorm");
        let layer2 = String::from("model.layers.1.input_layernorm");
        let p1 = pool.get(&layer1, &[2]);
        let p2 = pool.get(&layer2, &[2]);
        assert_eq!(p1, p2);
    }

    #[test]
    fn test_get_missing_param() {
        let parameters = HashMap::new();
        let mut pool: MemPool<f32> = MemPool::new(parameters);

        // Test getting a .weight that's missing from params
        let name = "model.embed_tokens.weight".to_string();
        let p = pool.get(&name, &[10, 5]); // 10x5 = 50 elements
        assert!(!p.is_null());

        // Verify we can write to it without crashing
        unsafe {
            for i in 0..50 {
                *p.add(i) = i as f32;
            }
            // Read back to confirm
            for i in 0..50 {
                assert_eq!(*p.add(i), i as f32);
            }
        }
    }

    #[test]
    #[should_panic(expected = "Strict weight loading failed")]
    fn test_strict_get_missing_param_panics() {
        let parameters = HashMap::new();
        let mut pool: MemPool<f32> = MemPool::new_strict(parameters);

        let name = "model.embed_tokens.weight".to_string();
        let _ = pool.get(&name, &[10, 5]);
    }

    #[test]
    #[should_panic(expected = "Strict weight shape mismatch")]
    fn test_strict_get_wrong_sized_param_panics() {
        let mut parameters = HashMap::new();
        parameters.insert("model.embed_tokens.weight".to_string(), vec![1.0f32, 2.0]);
        let mut pool: MemPool<f32> = MemPool::new_strict(parameters);

        let name = "model.embed_tokens.weight".to_string();
        let _ = pool.get(&name, &[10, 5]);
    }

    #[test]
    fn test_moe_expert_subblocks() {
        let prefix = "model.layers.0.mlp.";
        let mut parameters = HashMap::new();

        parameters.insert(
            format!("{}experts.0.gate_proj.weight", prefix),
            vec![10.0f32, 20.0f32, 30.0f32],
        );
        parameters.insert(
            format!("{}experts.1.gate_proj.weight", prefix),
            vec![40.0f32, 50.0f32, 60.0f32],
        );

        let mut pool: MemPool<f32> = MemPool::new(parameters);

        let base = pool.get(&format!("{}experts.gate_proj.weight", prefix), &[6]);
        assert!(!base.is_null());

        let sub0 = pool.get(&format!("{}experts.0.gate_proj.weight", prefix), &[3]);
        let sub1 = pool.get(&format!("{}experts.1.gate_proj.weight", prefix), &[3]);

        assert_eq!(sub0, base);
        assert_eq!(sub1, unsafe { base.add(3) });

        unsafe {
            assert_eq!(*sub0.add(0), 10.0f32);
            assert_eq!(*sub0.add(2), 30.0f32);
            assert_eq!(*sub1.add(0), 40.0f32);
            assert_eq!(*sub1.add(2), 60.0f32);
        }
    }
}
