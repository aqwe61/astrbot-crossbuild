//! Image preprocessing: decode / convert / thumbnail.
//! Returns encoded bytes; Python side keeps its existing byte-level contract.

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::{DynamicImage, GenericImageView, ImageEncoder, ImageFormat};
use std::io::Cursor;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ImageError {
    #[error("decode error: {0}")]
    Decode(#[from] image::ImageError),
    #[error("unsupported output format: {0}")]
    Format(String),
}

/// Decode image bytes, resize to fit within `max_w x max_h` (preserving aspect),
/// and re-encode to `out_format` ("png" | "jpeg" | "webp").
pub fn thumbnail(
    data: &[u8],
    max_w: u32,
    max_h: u32,
    out_format: &str,
) -> Result<Vec<u8>, ImageError> {
    let img = image::load_from_memory(data)?;
    let (w, h) = img.dimensions();
    let scale = (max_w as f32 / w as f32).min(max_h as f32 / h as f32).min(1.0);
    let resized = if scale < 1.0 {
        img.resize_exact(
            (w as f32 * scale).max(1.0) as u32,
            (h as f32 * scale).max(1.0) as u32,
            image::imageops::FilterType::Lanczos3,
        )
    } else {
        img
    };
    encode(resized, out_format)
}

/// Convert image bytes to grayscale ("l") or RGB ("rgb").
pub fn convert(data: &[u8], mode: &str, out_format: &str) -> Result<Vec<u8>, ImageError> {
    let img = image::load_from_memory(data)?;
    let converted: DynamicImage = match mode {
        "l" | "L" | "gray" => DynamicImage::ImageLuma8(img.to_luma8()),
        "rgb" | "RGB" => DynamicImage::ImageRgb8(img.to_rgb8()),
        other => return Err(ImageError::Format(other.to_string())),
    };
    encode(converted, out_format)
}

fn encode(img: DynamicImage, out_format: &str) -> Result<Vec<u8>, ImageError> {
    let mut buf = Vec::new();
    match out_format.to_ascii_lowercase().as_str() {
        "png" => {
            PngEncoder::new(Cursor::new(&mut buf)).write_image(
                img.as_bytes(),
                img.width(),
                img.height(),
                img.color().into(),
            )?;
        }
        "jpeg" | "jpg" => {
            let rgb = img.to_rgb8();
            JpegEncoder::new_with_quality(Cursor::new(&mut buf), 85).write_image(
                rgb.as_raw(),
                rgb.width(),
                rgb.height(),
                image::ExtendedColorType::Rgb8,
            )?;
        }
        "webp" => {
            // image 0.25 has WebP encoder behind default features.
            let mut cursor = Cursor::new(&mut buf);
            image::codecs::webp::WebPEncoder::new_lossless(&mut cursor).write_image(
                img.as_bytes(),
                img.width(),
                img.height(),
                img.color().into(),
            )?;
        }
        other => return Err(ImageError::Format(other.to_string())),
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_png() -> Vec<u8> {
        let img = DynamicImage::ImageRgb8(image::RgbImage::from_fn(40, 30, |x, y| {
            image::Rgb([x as u8, y as u8, 128])
        }));
        let mut buf = Vec::new();
        PngEncoder::new(Cursor::new(&mut buf))
            .write_image(img.as_bytes(), 40, 30, img.color())
            .unwrap();
        buf
    }

    #[test]
    fn thumbnail_reduce() {
        let out = thumbnail(&sample_png(), 10, 10, "png").unwrap();
        let decoded = image::load_from_memory(&out).unwrap();
        assert!(decoded.width() <= 10 && decoded.height() <= 10);
    }

    #[test]
    fn convert_gray() {
        let out = convert(&sample_png(), "l", "png").unwrap();
        let decoded = image::load_from_memory(&out).unwrap();
        assert!(decoded.color() == image::ExtendedColorType::L8);
    }
}
