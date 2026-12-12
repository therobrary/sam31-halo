use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use image::{GrayImage, ImageEncoder};
use serde::Serialize;

#[derive(Serialize, Clone)]
pub struct RleMask {
    pub size: [u32; 2], // [height, width]
    pub counts: Vec<u32>,
}

#[derive(Serialize)]
#[serde(untagged)]
pub enum EncodedMask {
    Rle(RleMask),
    Png { png_base64: String, size: [u32; 2] },
}

struct RleAcc {
    counts: Vec<u32>,
    cur_val: u8,
    run: u32,
}

impl RleAcc {
    fn new() -> Self {
        Self {
            counts: Vec::with_capacity(256),
            cur_val: 0,
            run: 0,
        }
    }

    #[inline]
    fn push_run(&mut self, val: u8, len: u32) {
        if len == 0 {
            return;
        }
        if val == self.cur_val {
            self.run += len;
        } else {
            self.counts.push(self.run);
            self.cur_val = val;
            self.run = len;
        }
    }

    #[inline]
    fn push_slice(&mut self, row: &[u8]) {
        const ALL_ONES: u64 = 0x0101_0101_0101_0101;
        let mut chunks = row.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_ne_bytes(chunk.try_into().unwrap());
            if word == 0 {
                self.push_run(0, 8);
            } else if word == ALL_ONES {
                self.push_run(1, 8);
            } else {
                for &b in chunk {
                    let v = if b != 0 { 1 } else { 0 };
                    self.push_run(v, 1);
                }
            }
        }
        for &b in chunks.remainder() {
            let v = if b != 0 { 1 } else { 0 };
            self.push_run(v, 1);
        }
    }

    fn finish(mut self, width: u32, height: u32) -> RleMask {
        self.counts.push(self.run);
        RleMask {
            size: [height, width],
            counts: self.counts,
        }
    }
}

pub fn encode_rle(mask_u8: &[u8], width: u32, height: u32) -> RleMask {
    let mut acc = RleAcc::new();
    acc.push_slice(mask_u8);
    acc.finish(width, height)
}

pub fn encode_rle_crop(
    crop_u8: &[u8],
    crop_box: [i32; 4],
    full_w: u32,
    full_h: u32,
) -> RleMask {
    let [bx0, by0, bx1, by1] = crop_box;
    let mut acc = RleAcc::new();
    if bx1 <= bx0 || by1 <= by0 || crop_u8.is_empty() {
        acc.push_run(0, full_w * full_h);
        return acc.finish(full_w, full_h);
    }

    let x0 = bx0.max(0) as u32;
    let y0 = by0.max(0) as u32;
    let x1 = (bx1.min(full_w as i32)) as u32;
    let y1 = (by1.min(full_h as i32)) as u32;
    let bw = (x1 - x0) as usize;
    let bh = (y1 - y0) as usize;

    acc.push_run(0, y0 * full_w);
    let right_margin = full_w - x1;
    for r in 0..bh {
        acc.push_run(0, x0);
        acc.push_slice(&crop_u8[r * bw..(r + 1) * bw]);
        acc.push_run(0, right_margin);
    }
    acc.push_run(0, (full_h - y1) * full_w);
    acc.finish(full_w, full_h)
}

fn expand_crop_to_full(crop_u8: &[u8], crop_box: [i32; 4], full_w: u32, full_h: u32) -> Vec<u8> {
    let mut full = vec![0u8; (full_w as usize) * (full_h as usize)];
    let [bx0, by0, bx1, by1] = crop_box;
    if bx1 <= bx0 || by1 <= by0 || crop_u8.is_empty() {
        return full;
    }
    let bw = (bx1 - bx0) as usize;
    let bh = (by1 - by0) as usize;
    let x0 = bx0 as usize;
    let y0 = by0 as usize;
    let fw = full_w as usize;
    for r in 0..bh {
        let dst_off = (y0 + r) * fw + x0;
        full[dst_off..dst_off + bw].copy_from_slice(&crop_u8[r * bw..(r + 1) * bw]);
    }
    full
}

pub fn encode_png_b64(mask_u8: &[u8], width: u32, height: u32) -> Result<String, String> {
    let scaled: Vec<u8> = mask_u8.iter().map(|&v| if v != 0 { 255 } else { 0 }).collect();
    let img = GrayImage::from_raw(width, height, scaled)
        .ok_or_else(|| "GrayImage dimension mismatch".to_string())?;
    let mut bytes = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new(&mut bytes);
    encoder
        .write_image(img.as_raw(), width, height, image::ExtendedColorType::L8)
        .map_err(|e| format!("PNG encode failed: {e}"))?;
    Ok(STANDARD.encode(bytes))
}

pub fn encode_mask(mask_u8: &[u8], width: u32, height: u32, format: &str) -> Result<EncodedMask, String> {
    match format {
        "png" => Ok(EncodedMask::Png {
            png_base64: encode_png_b64(mask_u8, width, height)?,
            size: [height, width],
        }),
        _ => Ok(EncodedMask::Rle(encode_rle(mask_u8, width, height))),
    }
}

pub fn encode_mask_crop(
    crop_u8: &[u8],
    crop_box: [i32; 4],
    full_w: u32,
    full_h: u32,
    format: &str,
) -> Result<EncodedMask, String> {
    match format {
        "png" => {
            let full = expand_crop_to_full(crop_u8, crop_box, full_w, full_h);
            Ok(EncodedMask::Png {
                png_base64: encode_png_b64(&full, full_w, full_h)?,
                size: [full_h, full_w],
            })
        }
        _ => Ok(EncodedMask::Rle(encode_rle_crop(crop_u8, crop_box, full_w, full_h))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_rle(mask: &[u8]) -> Vec<u32> {
        let mut counts = Vec::new();
        let mut cur = 0u8;
        let mut run = 0u32;
        for &b in mask {
            let v = if b != 0 { 1 } else { 0 };
            if v == cur {
                run += 1;
            } else {
                counts.push(run);
                cur = v;
                run = 1;
            }
        }
        counts.push(run);
        counts
    }

    #[test]
    fn test_rle_crop_equivalence() {
        let cases: &[(u32, u32, [i32; 4])] = &[
            (64, 48, [0, 0, 0, 0]),
            (64, 48, [0, 0, 64, 48]),
            (67, 35, [3, 5, 59, 31]),
            (129, 73, [0, 10, 129, 73]),
            (17, 19, [16, 18, 17, 19]),
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for &(w, h, b) in cases {
            let bw = (b[2] - b[0]).max(0) as usize;
            let bh = (b[3] - b[1]).max(0) as usize;
            let mut crop = vec![0u8; bw * bh];
            for v in &mut crop {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = if ((state >> 61) & 1) == 1 { 1 } else { 0 };
            }
            let rle_crop = encode_rle_crop(&crop, b, w, h);
            let full = expand_crop_to_full(&crop, b, w, h);
            assert_eq!(rle_crop.size, [h, w]);
            assert_eq!(rle_crop.counts, naive_rle(&full));
            assert_eq!(rle_crop.counts.iter().map(|&c| c as u64).sum::<u64>(), (w as u64) * (h as u64));
        }
    }
}
