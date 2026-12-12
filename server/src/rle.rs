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

pub fn encode_rle(mask_u8: &[u8], width: u32, height: u32) -> RleMask {
    let mut counts = Vec::new();
    let mut cur_val = 0u8;
    let mut run = 0u32;
    for &b in mask_u8 {
        let v = if b != 0 { 1 } else { 0 };
        if v == cur_val {
            run += 1;
        } else {
            counts.push(run);
            cur_val = v;
            run = 1;
        }
    }
    counts.push(run);
    RleMask {
        size: [height, width],
        counts,
    }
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
