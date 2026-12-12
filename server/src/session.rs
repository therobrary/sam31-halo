use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use uuid::Uuid;

use crate::ffi::{
    copy_dev_f32_to_host, postprocess_mask_dev_crop, upsample_288_threshold_dev_crop, DeviceBuf,
    GfCache, HaloVisionOutputs, PcsEngine, PvsCache, PvsEngine, VisionEngine,
};
use crate::rle::{encode_mask_crop, EncodedMask};
use crate::tokenizer::ClipTokenizer;

const PCS_FPN_BYTES: [usize; 3] = [
    256 * 288 * 288 * 2,
    256 * 144 * 144 * 2,
    256 * 72 * 72 * 2,
];
const MAX_IMAGE_DIM: u32 = 16384;
const MAX_TEXT_CACHE: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SessionMode {
    Pvs,
    Pcs,
    Both,
}

impl SessionMode {
    pub fn from_str_opt(s: Option<&str>) -> Result<Self, String> {
        match s.unwrap_or("both").to_ascii_lowercase().as_str() {
            "pvs" => Ok(Self::Pvs),
            "pcs" => Ok(Self::Pcs),
            "both" => Ok(Self::Both),
            other => Err(format!("Unsupported session mode '{other}' (expected pvs|pcs|both)")),
        }
    }

    pub fn need_pvs(self) -> bool {
        matches!(self, Self::Pvs | Self::Both)
    }

    pub fn need_pcs(self) -> bool {
        matches!(self, Self::Pcs | Self::Both)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CoordMode {
    Normalized,
    Pixel,
}

impl Default for CoordMode {
    fn default() -> Self {
        Self::Normalized
    }
}

pub struct SessionEntry {
    pub id: String,
    pub rgb_dev: DeviceBuf,
    pub width: i32,
    pub height: i32,
    pub pvs_cache: Option<PvsCache>,
    pub pcs_fpn_owned: Option<[DeviceBuf; 3]>,
    pub gf_cache: GfCache,
}

impl SessionEntry {
    fn pcs_outputs(&self) -> Option<HaloVisionOutputs> {
        self.pcs_fpn_owned.as_ref().map(|bufs| HaloVisionOutputs {
            pcs_fpn: [bufs[0].ptr, bufs[1].ptr, bufs[2].ptr],
            pvs_fpn: [std::ptr::null_mut(); 3],
        })
    }
}

#[derive(Debug, Deserialize, Default)]
pub struct SegmentParams {
    #[serde(default)]
    pub points: Vec<[f32; 2]>,
    #[serde(default)]
    pub labels: Option<Vec<i32>>,
    #[serde(default)]
    pub box_xyxy: Option<[f32; 4]>,
    #[serde(default)]
    pub coordinate_mode: CoordMode,
    #[serde(default)]
    pub multimask: Option<bool>,
    #[serde(default)]
    pub roi_refine: bool,
    #[serde(default)]
    pub guided_filter: Option<bool>,
    #[serde(default)]
    pub gf_radius: Option<i32>,
    #[serde(default)]
    pub gf_eps: Option<f32>,
    #[serde(default)]
    pub threshold: Option<f32>,
    #[serde(default)]
    pub mask_format: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct DetectParams {
    pub prompt: String,
    #[serde(default)]
    pub threshold: Option<f32>,
    #[serde(default)]
    pub max_dets: Option<usize>,
    #[serde(default)]
    pub guided_filter: Option<bool>,
    #[serde(default)]
    pub gf_radius: Option<i32>,
    #[serde(default)]
    pub gf_eps: Option<f32>,
    #[serde(default)]
    pub mask_threshold: Option<f32>,
    #[serde(default)]
    pub mask_format: Option<String>,
}

#[derive(Serialize)]
pub struct SessionInfoResponse {
    pub session_id: String,
    pub width: i32,
    pub height: i32,
    pub mode: SessionMode,
    pub encode_ms: f64,
}

#[derive(Serialize)]
pub struct SegmentMaskItem {
    pub score: f32,
    pub mask: EncodedMask,
}

#[derive(Serialize)]
pub struct SegmentResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub width: i32,
    pub height: i32,
    pub best_index: usize,
    pub scores: Vec<f32>,
    pub roi_refined: bool,
    pub roi_box_px: Option<[i32; 4]>,
    pub guided_filter_applied: bool,
    pub latency_ms: f64,
    pub masks: Vec<SegmentMaskItem>,
}

#[derive(Serialize)]
pub struct DetectionItem {
    pub box_xyxy_norm: [f32; 4],
    pub box_xyxy_px: [f32; 4],
    pub score: f32,
    pub mask: EncodedMask,
}

#[derive(Serialize)]
pub struct DetectResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub prompt: String,
    pub width: i32,
    pub height: i32,
    pub latency_ms: f64,
    pub detections: Vec<DetectionItem>,
}

#[derive(Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub vision_model: String,
    pub is_hybrid: bool,
    pub group_size: i32,
    pub pcs_enabled: bool,
    pub active_sessions: usize,
    pub max_sessions: usize,
}

pub struct GpuRuntime {
    pub vision: VisionEngine,
    pub pvs: PvsEngine,
    pub pcs: Option<PcsEngine>,
    pub tokenizer: Option<ClipTokenizer>,
    pub vision_model_name: String,
    pub sessions: VecDeque<SessionEntry>,
    pub max_sessions: usize,
    pub text_cache: HashMap<String, (DeviceBuf, DeviceBuf)>,
}

impl GpuRuntime {
    pub fn load(
        model_dir: &Path,
        vision_filename: &str,
        enable_pcs: bool,
        max_sessions: usize,
    ) -> Result<Self, String> {
        let vision_path = model_dir.join(vision_filename);
        let pvs_path = model_dir.join("sam3.1_pvs_fp16.safetensors");
        let pcs_path = model_dir.join("sam3.1_pcs_fp16.safetensors");
        let merges_path = model_dir.join("merges.txt");

        let vision = VisionEngine::load(&vision_path, false)?;
        let pvs = PvsEngine::load(&pvs_path, false)?;

        let (pcs, tokenizer) = if enable_pcs {
            if !pcs_path.exists() {
                return Err(format!("PCS weights missing: {}", pcs_path.display()));
            }
            if !merges_path.exists() {
                return Err(format!("CLIP BPE merges missing: {}", merges_path.display()));
            }
            (
                Some(PcsEngine::load(&pcs_path, false)?),
                Some(ClipTokenizer::from_merges_file(&merges_path)?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            vision,
            pvs,
            pcs,
            tokenizer,
            vision_model_name: vision_filename.to_string(),
            sessions: VecDeque::new(),
            max_sessions: max_sessions.max(1),
            text_cache: HashMap::new(),
        })
    }

    pub fn health(&self) -> HealthResponse {
        HealthResponse {
            status: "ok",
            vision_model: self.vision_model_name.clone(),
            is_hybrid: self.vision.is_hybrid(),
            group_size: self.vision.group_size(),
            pcs_enabled: self.pcs.is_some(),
            active_sessions: self.sessions.len(),
            max_sessions: self.max_sessions,
        }
    }

    fn build_session_entry(
        &mut self,
        id: String,
        rgb_u8: &[u8],
        w: i32,
        h: i32,
        mode: SessionMode,
    ) -> Result<SessionEntry, String> {
        if mode.need_pcs() && self.pcs.is_none() {
            return Err("PCS mode requested, but PCS is disabled on this server".to_string());
        }

        let rgb_dev = DeviceBuf::from_host_slice(rgb_u8);
        let vis_out = self.vision.encode_rgb_u8(
            rgb_dev.ptr as *const u8,
            w,
            h,
            [0, 0, w, h],
            mode.need_pcs(),
            mode.need_pvs(),
        )?;

        let pvs_cache = if mode.need_pvs() {
            let mut cache = PvsCache::new();
            self.pvs.prepare_image(&vis_out, &mut cache)?;
            Some(cache)
        } else {
            None
        };

        let pcs_fpn_owned = if mode.need_pcs() {
            let bufs = [
                DeviceBuf::alloc(PCS_FPN_BYTES[0]),
                DeviceBuf::alloc(PCS_FPN_BYTES[1]),
                DeviceBuf::alloc(PCS_FPN_BYTES[2]),
            ];
            for i in 0..3 {
                bufs[i].clone_from_dev(vis_out.pcs_fpn[i]);
            }
            Some(bufs)
        } else {
            None
        };

        Ok(SessionEntry {
            id,
            rgb_dev,
            width: w,
            height: h,
            pvs_cache,
            pcs_fpn_owned,
            gf_cache: GfCache::new(),
        })
    }

    pub fn create_session(
        &mut self,
        rgb_u8: &[u8],
        w: i32,
        h: i32,
        mode: SessionMode,
    ) -> Result<SessionInfoResponse, String> {
        let t0 = Instant::now();
        let id = Uuid::new_v4().to_string();
        let entry = self.build_session_entry(id.clone(), rgb_u8, w, h, mode)?;
        while self.sessions.len() >= self.max_sessions {
            self.sessions.pop_front();
        }
        self.sessions.push_back(entry);
        Ok(SessionInfoResponse {
            session_id: id,
            width: w,
            height: h,
            mode,
            encode_ms: round_ms(t0.elapsed().as_secs_f64() * 1000.0),
        })
    }

    pub fn delete_session(&mut self, id: &str) -> bool {
        if let Some(pos) = self.sessions.iter().position(|s| s.id == id) {
            self.sessions.remove(pos);
            true
        } else {
            false
        }
    }

    fn touch_and_take_session(&mut self, id: &str) -> Option<SessionEntry> {
        let pos = self.sessions.iter().position(|s| s.id == id)?;
        self.sessions.remove(pos)
    }

    fn ensure_pvs_for_entry(&mut self, entry: &mut SessionEntry) -> Result<(), String> {
        if entry.pvs_cache.is_some() {
            return Ok(());
        }
        let vis_out = self.vision.encode_rgb_u8(
            entry.rgb_dev.ptr as *const u8,
            entry.width,
            entry.height,
            [0, 0, entry.width, entry.height],
            false,
            true,
        )?;
        let mut cache = PvsCache::new();
        self.pvs.prepare_image(&vis_out, &mut cache)?;
        entry.pvs_cache = Some(cache);
        Ok(())
    }

    fn ensure_pcs_for_entry(&mut self, entry: &mut SessionEntry) -> Result<(), String> {
        if entry.pcs_fpn_owned.is_some() {
            return Ok(());
        }
        let vis_out = self.vision.encode_rgb_u8(
            entry.rgb_dev.ptr as *const u8,
            entry.width,
            entry.height,
            [0, 0, entry.width, entry.height],
            true,
            false,
        )?;
        let bufs = [
            DeviceBuf::alloc(PCS_FPN_BYTES[0]),
            DeviceBuf::alloc(PCS_FPN_BYTES[1]),
            DeviceBuf::alloc(PCS_FPN_BYTES[2]),
        ];
        for i in 0..3 {
            bufs[i].clone_from_dev(vis_out.pcs_fpn[i]);
        }
        entry.pcs_fpn_owned = Some(bufs);
        Ok(())
    }
}

pub struct SegmentRawWork {
    pub session_id: Option<String>,
    pub width: i32,
    pub height: i32,
    pub best_index: usize,
    pub scores: Vec<f32>,
    pub roi_refined: bool,
    pub roi_box_px: Option<[i32; 4]>,
    pub guided_filter_applied: bool,
    pub format: String,
    pub t0: Instant,
    pub crops: Vec<([i32; 4], Vec<u8>)>,
}

impl SegmentRawWork {
    pub fn finish(self) -> Result<SegmentResponse, String> {
        let mut masks = Vec::with_capacity(self.crops.len());
        for (i, (cbox, crop_u8)) in self.crops.into_iter().enumerate() {
            let enc = encode_mask_crop(
                &crop_u8,
                cbox,
                self.width as u32,
                self.height as u32,
                &self.format,
            )?;
            masks.push(SegmentMaskItem {
                score: self.scores[i],
                mask: enc,
            });
        }
        Ok(SegmentResponse {
            session_id: self.session_id,
            width: self.width,
            height: self.height,
            best_index: self.best_index,
            scores: self.scores,
            roi_refined: self.roi_refined,
            roi_box_px: self.roi_box_px,
            guided_filter_applied: self.guided_filter_applied,
            latency_ms: round_ms(self.t0.elapsed().as_secs_f64() * 1000.0),
            masks,
        })
    }
}

pub struct DetectRawWork {
    pub session_id: Option<String>,
    pub prompt: String,
    pub width: i32,
    pub height: i32,
    pub format: String,
    pub t0: Instant,
    pub items: Vec<([f32; 4], f32, [i32; 4], Vec<u8>)>,
}

impl DetectRawWork {
    pub fn finish(self) -> Result<DetectResponse, String> {
        let w = self.width as f32;
        let h = self.height as f32;
        let mut detections = Vec::with_capacity(self.items.len());
        for (b, score, cbox, crop_u8) in self.items {
            let enc = encode_mask_crop(
                &crop_u8,
                cbox,
                self.width as u32,
                self.height as u32,
                &self.format,
            )?;
            detections.push(DetectionItem {
                box_xyxy_norm: b,
                box_xyxy_px: [b[0] * w, b[1] * h, b[2] * w, b[3] * h],
                score,
                mask: enc,
            });
        }
        Ok(DetectResponse {
            session_id: self.session_id,
            prompt: self.prompt,
            width: self.width,
            height: self.height,
            latency_ms: round_ms(self.t0.elapsed().as_secs_f64() * 1000.0),
            detections,
        })
    }
}

impl GpuRuntime {
    fn segment_entry_gpu(
        &mut self,
        entry: &mut SessionEntry,
        params: &SegmentParams,
    ) -> Result<SegmentRawWork, String> {
        let t0 = Instant::now();
        self.ensure_pvs_for_entry(entry)?;
        let w = entry.width;
        let h = entry.height;

        let (pts_flat, labels, box_norm) = normalize_pvs_prompts(params, w, h)?;
        let multimask = params
            .multimask
            .unwrap_or_else(|| labels.len() == 1 && box_norm.is_none());
        let threshold = params.threshold.unwrap_or(0.0);
        let use_gf = params.guided_filter.unwrap_or(true);
        let gf_radius = params.gf_radius.unwrap_or(8);
        let gf_eps = params.gf_eps.unwrap_or(1e-4);
        let format = params.mask_format.as_deref().unwrap_or("rle").to_string();

        let cache = entry.pvs_cache.as_ref().unwrap();
        let (masks_288_dev, chosen_indices, scores) = self.pvs.decode_dev(
            cache,
            &pts_flat,
            &labels,
            box_norm,
            None,
            multimask,
        )?;
        if chosen_indices.is_empty() {
            return Err("PVS decode returned 0 masks".to_string());
        }

        let best_idx = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);

        // Optional 2-stage ROI refinement for 2K/4K detail
        if params.roi_refine {
            let best_ptr = unsafe { masks_288_dev.add(chosen_indices[best_idx] * 288 * 288) };
            let coarse_best = copy_dev_f32_to_host(best_ptr, 288 * 288);
            if let Some(crop_px) = compute_roi_box_from_288(&coarse_best, w, h, threshold) {
                let [cx0, cy0, cx1, cy1] = crop_px;
                let cw = (cx1 - cx0) as f32;
                let ch = (cy1 - cy0) as f32;
                if cw >= 16.0 && ch >= 16.0 {
                    let mask_in_288 = sample_mask_288_to_roi_288(&coarse_best, crop_px, w, h);

                    let mut roi_pts_flat = Vec::with_capacity(pts_flat.len());
                    for p in pts_flat.chunks_exact(2) {
                        roi_pts_flat.push(((p[0] * w as f32 - cx0 as f32) / cw).clamp(0.0, 1.0));
                        roi_pts_flat.push(((p[1] * h as f32 - cy0 as f32) / ch).clamp(0.0, 1.0));
                    }
                    let roi_box = box_norm.map(|b| {
                        [
                            ((b[0] * w as f32 - cx0 as f32) / cw).clamp(0.0, 1.0),
                            ((b[1] * h as f32 - cy0 as f32) / ch).clamp(0.0, 1.0),
                            ((b[2] * w as f32 - cx0 as f32) / cw).clamp(0.0, 1.0),
                            ((b[3] * h as f32 - cy0 as f32) / ch).clamp(0.0, 1.0),
                        ]
                    });

                    let vis_roi = self.vision.encode_rgb_u8(
                        entry.rgb_dev.ptr as *const u8,
                        w,
                        h,
                        crop_px,
                        false,
                        true,
                    )?;
                    let mut roi_cache = PvsCache::new();
                    self.pvs.prepare_image(&vis_roi, &mut roi_cache)?;
                    let (roi_masks_dev, roi_chosen, roi_scores) = self.pvs.decode_dev(
                        &roi_cache,
                        &roi_pts_flat,
                        &labels,
                        roi_box,
                        Some(&mask_in_288),
                        false,
                    )?;
                    if !roi_chosen.is_empty() {
                        let r_ptr = unsafe { roi_masks_dev.add(roi_chosen[0] * 288 * 288) };
                        let crop_u8 = upsample_288_threshold_dev_crop(
                            r_ptr,
                            cx1 - cx0,
                            cy1 - cy0,
                            threshold,
                        );
                        return Ok(SegmentRawWork {
                            session_id: None,
                            width: w,
                            height: h,
                            best_index: 0,
                            scores: roi_scores,
                            roi_refined: true,
                            roi_box_px: Some(crop_px),
                            guided_filter_applied: false,
                            format,
                            t0,
                            crops: vec![(crop_px, crop_u8)],
                        });
                    }
                }
            }
        }

        let mut crops = Vec::with_capacity(chosen_indices.len());
        let rgb_ptr = entry.rgb_dev.ptr as *const u8;
        for &slot in &chosen_indices {
            let m_ptr = unsafe { masks_288_dev.add(slot * 288 * 288) };
            let (cbox, crop_u8) = postprocess_mask_dev_crop(
                m_ptr,
                if use_gf { Some(&mut entry.gf_cache) } else { None },
                rgb_ptr,
                w,
                h,
                use_gf,
                gf_radius,
                gf_eps,
                threshold,
            );
            crops.push((cbox, crop_u8));
        }

        Ok(SegmentRawWork {
            session_id: None,
            width: w,
            height: h,
            best_index: best_idx,
            scores,
            roi_refined: false,
            roi_box_px: None,
            guided_filter_applied: use_gf,
            format,
            t0,
            crops,
        })
    }

    pub fn segment_session_gpu(
        &mut self,
        session_id: &str,
        params: &SegmentParams,
    ) -> Result<SegmentRawWork, String> {
        let mut entry = self
            .touch_and_take_session(session_id)
            .ok_or_else(|| format!("Session '{session_id}' not found"))?;
        let res = self.segment_entry_gpu(&mut entry, params);
        self.sessions.push_back(entry);
        let mut out = res?;
        out.session_id = Some(session_id.to_string());
        Ok(out)
    }

    pub fn segment_oneshot_gpu(
        &mut self,
        rgb_u8: &[u8],
        w: i32,
        h: i32,
        params: &SegmentParams,
    ) -> Result<SegmentRawWork, String> {
        let mut entry = self.build_session_entry("oneshot".to_string(), rgb_u8, w, h, SessionMode::Pvs)?;
        self.segment_entry_gpu(&mut entry, params)
    }

    fn get_or_encode_text(&mut self, prompt: &str) -> Result<(&DeviceBuf, &DeviceBuf), String> {
        let key = prompt.trim().to_string();
        if key.is_empty() {
            return Err("Detection prompt must be non-empty".to_string());
        }
        if !self.text_cache.contains_key(&key) {
            let tok = self
                .tokenizer
                .as_mut()
                .ok_or_else(|| "Tokenizer unavailable (PCS disabled)".to_string())?;
            let pcs = self
                .pcs
                .as_mut()
                .ok_or_else(|| "PCS engine disabled".to_string())?;
            let ids = tok.encode_32(&key);
            let bufs = pcs.encode_text(&ids)?;
            if self.text_cache.len() >= MAX_TEXT_CACHE {
                self.text_cache.clear();
            }
            self.text_cache.insert(key.clone(), bufs);
        }
        let (t, p) = self.text_cache.get(&key).unwrap();
        Ok((t, p))
    }

    fn detect_entry_gpu(
        &mut self,
        entry: &mut SessionEntry,
        params: &DetectParams,
    ) -> Result<DetectRawWork, String> {
        if self.pcs.is_none() {
            return Err("PCS engine is disabled on this server".to_string());
        }
        let t0 = Instant::now();
        self.ensure_pcs_for_entry(entry)?;
        let vis_out = entry.pcs_outputs().unwrap();
        let w = entry.width;
        let h = entry.height;

        let threshold = params.threshold.unwrap_or(0.5);
        let max_dets = params.max_dets.unwrap_or(100).min(200).max(1);
        let use_gf = params.guided_filter.unwrap_or(true);
        let gf_radius = params.gf_radius.unwrap_or(8);
        let gf_eps = params.gf_eps.unwrap_or(1e-4);
        let mask_threshold = params.mask_threshold.unwrap_or(0.0);
        let format = params.mask_format.as_deref().unwrap_or("rle").to_string();

        let prompt_key = params.prompt.trim().to_string();
        let _ = self.get_or_encode_text(&prompt_key)?;
        let (boxes, scores, masks_288_dev) = {
            let (text_dev, pad_dev) = self.text_cache.get(&prompt_key).unwrap();
            let pcs = self.pcs.as_mut().unwrap();
            pcs.decode_dev(&vis_out, text_dev, pad_dev, threshold, max_dets)?
        };

        let mut items = Vec::with_capacity(scores.len());
        let rgb_ptr = entry.rgb_dev.ptr as *const u8;
        for (i, &score) in scores.iter().enumerate() {
            let m_ptr = unsafe { masks_288_dev.add(i * 288 * 288) };
            let (cbox, crop_u8) = postprocess_mask_dev_crop(
                m_ptr,
                if use_gf { Some(&mut entry.gf_cache) } else { None },
                rgb_ptr,
                w,
                h,
                use_gf,
                gf_radius,
                gf_eps,
                mask_threshold,
            );
            items.push((boxes[i], score, cbox, crop_u8));
        }

        Ok(DetectRawWork {
            session_id: None,
            prompt: prompt_key,
            width: w,
            height: h,
            format,
            t0,
            items,
        })
    }

    pub fn detect_session_gpu(
        &mut self,
        session_id: &str,
        params: &DetectParams,
    ) -> Result<DetectRawWork, String> {
        let mut entry = self
            .touch_and_take_session(session_id)
            .ok_or_else(|| format!("Session '{session_id}' not found"))?;
        let res = self.detect_entry_gpu(&mut entry, params);
        self.sessions.push_back(entry);
        let mut out = res?;
        out.session_id = Some(session_id.to_string());
        Ok(out)
    }

    pub fn detect_oneshot_gpu(
        &mut self,
        rgb_u8: &[u8],
        w: i32,
        h: i32,
        params: &DetectParams,
    ) -> Result<DetectRawWork, String> {
        let mut entry = self.build_session_entry("oneshot".to_string(), rgb_u8, w, h, SessionMode::Pcs)?;
        self.detect_entry_gpu(&mut entry, params)
    }
}

pub fn segment_session_unlocked(rt: &SharedRuntime, id: &str, params: &SegmentParams) -> Result<SegmentResponse, String> {
    let raw = {
        let mut guard = rt.blocking_lock();
        guard.segment_session_gpu(id, params)?
    };
    raw.finish()
}

pub fn segment_oneshot_unlocked(rt: &SharedRuntime, rgb_u8: &[u8], w: i32, h: i32, params: &SegmentParams) -> Result<SegmentResponse, String> {
    let raw = {
        let mut guard = rt.blocking_lock();
        guard.segment_oneshot_gpu(rgb_u8, w, h, params)?
    };
    raw.finish()
}

pub fn detect_session_unlocked(rt: &SharedRuntime, id: &str, params: &DetectParams) -> Result<DetectResponse, String> {
    let raw = {
        let mut guard = rt.blocking_lock();
        guard.detect_session_gpu(id, params)?
    };
    raw.finish()
}

pub fn detect_oneshot_unlocked(rt: &SharedRuntime, rgb_u8: &[u8], w: i32, h: i32, params: &DetectParams) -> Result<DetectResponse, String> {
    let raw = {
        let mut guard = rt.blocking_lock();
        guard.detect_oneshot_gpu(rgb_u8, w, h, params)?
    };
    raw.finish()
}

pub type SharedRuntime = Arc<Mutex<GpuRuntime>>;

pub fn decode_rgb_u8(bytes: &[u8]) -> Result<(Vec<u8>, i32, i32), String> {
    if bytes.is_empty() {
        return Err("Empty image payload".to_string());
    }
    let img = image::load_from_memory(bytes).map_err(|e| format!("Image decode failed: {e}"))?;
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM {
        return Err(format!("Image dimensions {w}x{h} out of supported range"));
    }
    Ok((img.to_rgb8().into_raw(), w as i32, h as i32))
}

fn round_ms(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn normalize_pvs_prompts(
    params: &SegmentParams,
    w: i32,
    h: i32,
) -> Result<(Vec<f32>, Vec<i32>, Option<[f32; 4]>), String> {
    if params.points.is_empty() && params.box_xyxy.is_none() {
        return Err("Provide at least one point or box_xyxy".to_string());
    }
    let labels = match &params.labels {
        Some(l) => {
            if l.len() != params.points.len() {
                return Err(format!(
                    "labels length ({}) must match points length ({})",
                    l.len(),
                    params.points.len()
                ));
            }
            l.clone()
        }
        None => vec![1; params.points.len()],
    };

    let (sx, sy) = match params.coordinate_mode {
        CoordMode::Normalized => (1.0f32, 1.0f32),
        CoordMode::Pixel => (1.0f32 / (w as f32), 1.0f32 / (h as f32)),
    };

    let mut pts_flat = Vec::with_capacity(params.points.len() * 2);
    for &[x, y] in &params.points {
        pts_flat.push((x * sx).clamp(0.0, 1.0));
        pts_flat.push((y * sy).clamp(0.0, 1.0));
    }

    let box_norm = params.box_xyxy.map(|b| {
        [
            (b[0] * sx).clamp(0.0, 1.0),
            (b[1] * sy).clamp(0.0, 1.0),
            (b[2] * sx).clamp(0.0, 1.0),
            (b[3] * sy).clamp(0.0, 1.0),
        ]
    });

    Ok((pts_flat, labels, box_norm))
}

fn compute_roi_box_from_288(mask_288: &[f32], w: i32, h: i32, threshold: f32) -> Option<[i32; 4]> {
    let mut x0 = 288i32;
    let mut y0 = 288i32;
    let mut x1 = -1i32;
    let mut y1 = -1i32;
    for y in 0..288i32 {
        let row = &mask_288[(y as usize) * 288..((y + 1) as usize) * 288];
        for x in 0..288i32 {
            if row[x as usize] > threshold {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if x1 < x0 || y1 < y0 {
        return None;
    }
    let px0 = ((x0 as f32) * (w as f32) / 288.0).floor() as i32;
    let py0 = ((y0 as f32) * (h as f32) / 288.0).floor() as i32;
    let px1 = (((x1 + 1) as f32) * (w as f32) / 288.0).ceil() as i32 - 1;
    let py1 = (((y1 + 1) as f32) * (h as f32) / 288.0).ceil() as i32 - 1;
    let bw = (px1 - px0 + 1).max(1) as f32;
    let bh = (py1 - py0 + 1).max(1) as f32;

    let cx0 = ((px0 as f32) - bw * 0.20).floor().max(0.0) as i32;
    let cy0 = ((py0 as f32) - bh * 0.20).floor().max(0.0) as i32;
    let cx1 = ((px1 as f32) + bw * 0.20).ceil().min(w as f32) as i32;
    let cy1 = ((py1 as f32) + bh * 0.20).ceil().min(h as f32) as i32;
    if cx1 <= cx0 || cy1 <= cy0 {
        None
    } else {
        Some([cx0, cy0, cx1, cy1])
    }
}

#[inline]
fn bilinear_sample_288(src: &[f32], sx_288: f32, sy_288: f32) -> f32 {
    let x = sx_288.clamp(0.0, 287.0);
    let y = sy_288.clamp(0.0, 287.0);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(287);
    let y1 = (y0 + 1).min(287);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let v00 = src[y0 * 288 + x0];
    let v01 = src[y0 * 288 + x1];
    let v10 = src[y1 * 288 + x0];
    let v11 = src[y1 * 288 + x1];
    let top = v00 + (v01 - v00) * fx;
    let bot = v10 + (v11 - v10) * fx;
    top + (bot - top) * fy
}

fn sample_mask_288_to_roi_288(coarse_288: &[f32], crop_px: [i32; 4], w: i32, h: i32) -> Vec<f32> {
    let [cx0, cy0, cx1, cy1] = crop_px;
    let cw = (cx1 - cx0) as f32;
    let ch = (cy1 - cy0) as f32;
    let mut out = vec![0.0f32; 288 * 288];
    for dy in 0..288 {
        let img_y = cy0 as f32 + ((dy as f32 + 0.5) * ch / 288.0);
        let sy = (img_y * 288.0 / h as f32) - 0.5;
        let row_off = dy * 288;
        for dx in 0..288 {
            let img_x = cx0 as f32 + ((dx as f32 + 0.5) * cw / 288.0);
            let sx = (img_x * 288.0 / w as f32) - 0.5;
            out[row_off + dx] = bilinear_sample_288(coarse_288, sx, sy);
        }
    }
    out
}
