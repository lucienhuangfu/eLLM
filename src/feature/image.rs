//! 图像解码：磁盘文件 → 已解码 RGB 像素缓冲（HWC u8）。
//!
//! 对齐 HF 链路中 qwen-vl-utils / Processor 的"读取并转成数组"环节
//! （本仓库 `modeling_qwen3_5.py` 不含此段）。只做解码，不做任何像素数学；
//! resize / normalize / patchify 全部在 [`super::kernel`] 的融合内核中完成。

use std::path::Path;

/// 已解码的 RGB 图像借用视图（HWC，每像素 3 字节）。
/// `data.len()` 必须等于 `width * height * 3`。
#[derive(Debug, Clone, Copy)]
pub struct RgbImage<'a> {
    pub width: usize,
    pub height: usize,
    pub data: &'a [u8],
}

impl<'a> RgbImage<'a> {
    pub fn new(width: usize, height: usize, data: &'a [u8]) -> Self {
        Self {
            width,
            height,
            data,
        }
    }
}

/// 持有所有权的已解码 RGB 图像（HWC u8）。
#[derive(Debug, Clone)]
pub struct OwnedRgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl OwnedRgbImage {
    /// 借用视图，供 [`super::kernel`] 的预处理入口消费。
    pub fn as_rgb_image(&self) -> RgbImage<'_> {
        RgbImage::new(self.width, self.height, &self.data)
    }
}

/// 从磁盘解码图像（PNG/JPEG）为 RGB8。
pub fn load_image(path: impl AsRef<Path>) -> anyhow::Result<OwnedRgbImage> {
    let path = path.as_ref();
    let img = image::open(path)
        .map_err(|e| anyhow::anyhow!("unable to decode image {}: {e}", path.display()))?;
    let rgb = img.to_rgb8();
    let (width, height) = rgb.dimensions();
    Ok(OwnedRgbImage {
        width: width as usize,
        height: height as usize,
        data: rgb.into_raw(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_roundtrip_preserves_pixels() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("solid.png");
        let mut buf = image::RgbImage::new(8, 8);
        for px in buf.pixels_mut() {
            *px = image::Rgb([10, 20, 30]);
        }
        buf.save(&path).unwrap();

        let loaded = load_image(&path).unwrap();
        assert_eq!((loaded.width, loaded.height), (8, 8));
        assert_eq!(loaded.data.len(), 8 * 8 * 3);
        for px in loaded.data.chunks_exact(3) {
            assert_eq!(px, &[10, 20, 30]);
        }
        let view = loaded.as_rgb_image();
        assert_eq!(view.data, loaded.data.as_slice());
    }

    #[test]
    fn missing_path_is_err() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load_image(dir.path().join("nope.png")).is_err());
    }
}
