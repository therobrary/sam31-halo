# sam31-halo

Fast, standalone **Rust + custom `gfx1151` HIP** inference engine for Meta **SAM 3.1** on AMD Strix Halo (Radeon 8060S), built for high-resolution (2K/4K) clickable segmentation (PVS) and open-vocabulary text prompting (PCS).

## Architecture Overview

- **Engine (`src/`, `kernels/`):** Thin Rust (`axum`) REST + WebSocket service backed by a minimal static HIP kernel library (`gfx1151` wave32 `v_wmma_i32_16x16x16_iu4` ConvRot W4A4 GEMMs, fused LayerNorm/GELU/Hadamard/INT4 quantization, fused 2D-RoPE FlashAttention, and `hipBLASLt` for FP16 heads).
- **High-Res 2K/4K Coarse-to-Fine Pipeline:** Encodes global image pyramid once, serves sub-5 ms interactive click previews against cached features, and refines via native-resolution 2K/4K ROI crops + GPU edge snapping.
- **Quantization (`quantize/`):** Offline ConvRot (group-wise Regular Hadamard Transform) W4A4 / hybrid exporter producing modular hardware-neutral `.safetensors` checkpoints.
- **Benchmarks (`bench/`):** Reference FP16/BF16 baselines and Mask IoU parity evaluations.

## Licensing

Original engine code, HIP kernels, quantization tooling, and benchmarks in this repository are licensed under the [Apache-2.0 License](LICENSE). Model weights derived from `facebook/sam3.1` are distributed separately on Hugging Face under Meta's SAM License.
