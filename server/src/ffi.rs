#![allow(dead_code)]

use std::ffi::{c_char, c_float, c_int, c_void, CString};
use std::path::Path;
use std::ptr;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HaloVisionOutputs {
    pub pcs_fpn: [*mut c_void; 3],
    pub pvs_fpn: [*mut c_void; 3],
}

impl Default for HaloVisionOutputs {
    fn default() -> Self {
        Self {
            pcs_fpn: [ptr::null_mut(); 3],
            pvs_fpn: [ptr::null_mut(); 3],
        }
    }
}

pub enum HaloSamVisionEngine {}
pub enum HaloSamPvsEngine {}
pub enum HaloPvsImageCache {}
pub enum HaloSamPcsEngine {}
pub enum HaloGfCache {}

extern "C" {
    fn halo_dev_malloc(bytes: usize) -> *mut c_void;
    fn halo_dev_free(ptr: *mut c_void);
    fn halo_memcpy_h2d(dst_dev: *mut c_void, src_host: *const c_void, bytes: usize, stream: *mut c_void);
    fn halo_memcpy_d2h(dst_host: *mut c_void, src_dev: *const c_void, bytes: usize, stream: *mut c_void);
    fn halo_memcpy_d2d(dst_dev: *mut c_void, src_dev: *const c_void, bytes: usize, stream: *mut c_void);
    fn halo_stream_sync(stream: *mut c_void);

    fn halo_vision_create(path: *const c_char, verbose: c_int) -> *mut HaloSamVisionEngine;
    fn halo_vision_destroy(eng: *mut HaloSamVisionEngine);
    fn halo_vision_is_hybrid(eng: *const HaloSamVisionEngine) -> c_int;
    fn halo_vision_group_size(eng: *const HaloSamVisionEngine) -> c_int;
    fn halo_vision_encode_rgb_u8(
        eng: *mut HaloSamVisionEngine,
        rgb_dev: *const u8,
        src_w: c_int,
        src_h: c_int,
        crop_x0: c_int,
        crop_y0: c_int,
        crop_x1: c_int,
        crop_y1: c_int,
        need_pcs: c_int,
        need_pvs: c_int,
        out: *mut HaloVisionOutputs,
        stream: *mut c_void,
    ) -> c_int;

    fn halo_pvs_create(path: *const c_char, verbose: c_int) -> *mut HaloSamPvsEngine;
    fn halo_pvs_destroy(eng: *mut HaloSamPvsEngine);
    fn halo_pvs_cache_create() -> *mut HaloPvsImageCache;
    fn halo_pvs_cache_destroy(cache: *mut HaloPvsImageCache);
    fn halo_pvs_prepare_image(
        eng: *mut HaloSamPvsEngine,
        vis: *const HaloVisionOutputs,
        cache: *mut HaloPvsImageCache,
        stream: *mut c_void,
    ) -> c_int;
    fn halo_pvs_decode(
        eng: *mut HaloSamPvsEngine,
        cache: *const HaloPvsImageCache,
        points_xy_norm: *const c_float,
        point_labels: *const c_int,
        num_points: c_int,
        box_xyxy_norm: *const c_float,
        mask_in_288_host: *const c_float,
        multimask_output: c_int,
        out_masks_288_host: *mut c_float,
        out_iou_scores_host: *mut c_float,
        out_num_masks: *mut c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn halo_pvs_postprocess_mask(
        mask_288_host: *const c_float,
        rgb_dev: *const u8,
        orig_w: c_int,
        orig_h: c_int,
        use_guided_filter: c_int,
        gf_radius: c_int,
        gf_eps: c_float,
        threshold: c_float,
        out_mask_u8_host: *mut u8,
        stream: *mut c_void,
    ) -> c_int;

    fn halo_pcs_create(path: *const c_char, verbose: c_int) -> *mut HaloSamPcsEngine;
    fn halo_pcs_destroy(eng: *mut HaloSamPcsEngine);
    fn halo_pcs_encode_text(
        eng: *mut HaloSamPcsEngine,
        token_ids_32: *const i32,
        out_text_32x256_dev: *mut c_void,
        out_pad_mask_32_dev: *mut u8,
        stream: *mut c_void,
    ) -> c_int;
    fn halo_pcs_decode(
        eng: *mut HaloSamPcsEngine,
        vis: *const HaloVisionOutputs,
        text_32x256_dev: *const c_void,
        pad_mask_32_dev: *const u8,
        score_threshold: c_float,
        max_dets: c_int,
        out_boxes_xyxy_norm_host: *mut c_float,
        out_scores_host: *mut c_float,
        out_masks_288_host: *mut c_float,
        out_num_dets: *mut c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn halo_pcs_decode_dev(
        eng: *mut HaloSamPcsEngine,
        vis: *const HaloVisionOutputs,
        text_32x256_dev: *const c_void,
        pad_mask_32_dev: *const u8,
        score_threshold: c_float,
        max_dets: c_int,
        out_boxes_xyxy_norm_host: *mut c_float,
        out_scores_host: *mut c_float,
        out_masks_288_dev: *mut *const c_float,
        out_num_dets: *mut c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn halo_pvs_decode_dev(
        eng: *mut HaloSamPvsEngine,
        cache: *const HaloPvsImageCache,
        points_xy_norm: *const c_float,
        point_labels: *const c_int,
        num_points: c_int,
        box_xyxy_norm: *const c_float,
        mask_in_288_host: *const c_float,
        multimask_output: c_int,
        out_masks_288_dev: *mut *const c_float,
        out_chosen_indices_host: *mut c_int,
        out_iou_scores_host: *mut c_float,
        out_num_masks: *mut c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn halo_gf_cache_create() -> *mut HaloGfCache;
    fn halo_gf_cache_destroy(cache: *mut HaloGfCache);
    fn halo_postprocess_mask_dev_crop(
        mask_288_dev: *const c_float,
        gf_cache_opt: *mut HaloGfCache,
        rgb_dev: *const u8,
        orig_w: c_int,
        orig_h: c_int,
        use_guided_filter: c_int,
        gf_radius: c_int,
        gf_eps: c_float,
        threshold: c_float,
        out_crop_u8_host: *mut u8,
        out_box_xyxy: *mut c_int,
        stream: *mut c_void,
    );
    fn halo_upsample_288_threshold_dev_crop(
        mask_288_dev: *const c_float,
        crop_w: c_int,
        crop_h: c_int,
        threshold: c_float,
        out_crop_u8_host: *mut u8,
        stream: *mut c_void,
    );
}

pub struct GfCache {
    pub(crate) ptr: *mut HaloGfCache,
}

unsafe impl Send for GfCache {}
unsafe impl Sync for GfCache {}

impl GfCache {
    pub fn new() -> Self {
        Self {
            ptr: unsafe { halo_gf_cache_create() },
        }
    }
}

impl Drop for GfCache {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_gf_cache_destroy(self.ptr) };
        }
    }
}

pub fn copy_dev_f32_to_host(src_dev: *const c_float, count: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; count];
    if count > 0 {
        unsafe {
            halo_memcpy_d2h(
                out.as_mut_ptr() as *mut c_void,
                src_dev as *const c_void,
                count * std::mem::size_of::<f32>(),
                ptr::null_mut(),
            );
            halo_stream_sync(ptr::null_mut());
        }
    }
    out
}

pub struct DeviceBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Self {
        let ptr = unsafe { halo_dev_malloc(bytes) };
        assert!(!ptr.is_null(), "halo_dev_malloc returned null");
        Self { ptr, bytes }
    }

    pub fn from_host_slice<T>(data: &[T]) -> Self {
        let bytes = std::mem::size_of_val(data);
        let buf = Self::alloc(bytes);
        unsafe {
            halo_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, bytes, ptr::null_mut());
            halo_stream_sync(ptr::null_mut());
        }
        buf
    }

    pub fn clone_from_dev(&self, src_dev: *const c_void) {
        unsafe {
            halo_memcpy_d2d(self.ptr, src_dev, self.bytes, ptr::null_mut());
            halo_stream_sync(ptr::null_mut());
        }
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_dev_free(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct VisionEngine {
    ptr: *mut HaloSamVisionEngine,
}

unsafe impl Send for VisionEngine {}
unsafe impl Sync for VisionEngine {}

impl VisionEngine {
    pub fn load(path: &Path, verbose: bool) -> Result<Self, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let ptr = unsafe { halo_vision_create(c.as_ptr(), if verbose { 1 } else { 0 }) };
        if ptr.is_null() {
            return Err(format!("Failed to load vision model: {}", path.display()));
        }
        Ok(Self { ptr })
    }

    pub fn is_hybrid(&self) -> bool {
        unsafe { halo_vision_is_hybrid(self.ptr) != 0 }
    }

    pub fn group_size(&self) -> i32 {
        unsafe { halo_vision_group_size(self.ptr) }
    }

    pub fn encode_rgb_u8(
        &mut self,
        rgb_dev: *const u8,
        src_w: i32,
        src_h: i32,
        crop: [i32; 4],
        need_pcs: bool,
        need_pvs: bool,
    ) -> Result<HaloVisionOutputs, String> {
        let mut out = HaloVisionOutputs::default();
        let rc = unsafe {
            let r = halo_vision_encode_rgb_u8(
                self.ptr,
                rgb_dev,
                src_w,
                src_h,
                crop[0],
                crop[1],
                crop[2],
                crop[3],
                if need_pcs { 1 } else { 0 },
                if need_pvs { 1 } else { 0 },
                &mut out,
                ptr::null_mut(),
            );
            halo_stream_sync(ptr::null_mut());
            r
        };
        if rc != 0 {
            return Err(format!("halo_vision_encode_rgb_u8 failed: {rc}"));
        }
        Ok(out)
    }
}

impl Drop for VisionEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_vision_destroy(self.ptr) };
        }
    }
}

pub struct PvsCache {
    pub(crate) ptr: *mut HaloPvsImageCache,
}

unsafe impl Send for PvsCache {}
unsafe impl Sync for PvsCache {}

impl PvsCache {
    pub fn new() -> Self {
        Self {
            ptr: unsafe { halo_pvs_cache_create() },
        }
    }
}

impl Drop for PvsCache {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_pvs_cache_destroy(self.ptr) };
        }
    }
}

pub struct PvsEngine {
    ptr: *mut HaloSamPvsEngine,
}

unsafe impl Send for PvsEngine {}
unsafe impl Sync for PvsEngine {}

impl PvsEngine {
    pub fn load(path: &Path, verbose: bool) -> Result<Self, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let ptr = unsafe { halo_pvs_create(c.as_ptr(), if verbose { 1 } else { 0 }) };
        if ptr.is_null() {
            return Err(format!("Failed to load PVS model: {}", path.display()));
        }
        Ok(Self { ptr })
    }

    pub fn prepare_image(&mut self, vis: &HaloVisionOutputs, cache: &mut PvsCache) -> Result<(), String> {
        let rc = unsafe {
            let r = halo_pvs_prepare_image(self.ptr, vis, cache.ptr, ptr::null_mut());
            halo_stream_sync(ptr::null_mut());
            r
        };
        if rc != 0 {
            return Err(format!("halo_pvs_prepare_image failed: {rc}"));
        }
        Ok(())
    }

    pub fn decode(
        &mut self,
        cache: &PvsCache,
        points_xy_norm: &[f32],
        point_labels: &[i32],
        box_xyxy_norm: Option<[f32; 4]>,
        mask_in_288: Option<&[f32]>,
        multimask: bool,
    ) -> Result<(Vec<f32>, Vec<f32>, usize), String> {
        let max_masks = if multimask { 3 } else { 1 };
        let mut masks = vec![0.0f32; max_masks * 288 * 288];
        let mut scores = vec![0.0f32; max_masks];
        let mut nm: c_int = 0;

        let pts_ptr = if points_xy_norm.is_empty() {
            ptr::null()
        } else {
            points_xy_norm.as_ptr()
        };
        let lbl_ptr = if point_labels.is_empty() {
            ptr::null()
        } else {
            point_labels.as_ptr()
        };
        let box_ptr = box_xyxy_norm
            .as_ref()
            .map(|b| b.as_ptr())
            .unwrap_or(ptr::null());
        let mask_ptr = mask_in_288
            .map(|m| m.as_ptr())
            .unwrap_or(ptr::null());

        let rc = unsafe {
            halo_pvs_decode(
                self.ptr,
                cache.ptr,
                pts_ptr,
                lbl_ptr,
                point_labels.len() as c_int,
                box_ptr,
                mask_ptr,
                if multimask { 1 } else { 0 },
                masks.as_mut_ptr(),
                scores.as_mut_ptr(),
                &mut nm,
                ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("halo_pvs_decode failed: {rc}"));
        }
        let n = nm.max(0) as usize;
        masks.truncate(n * 288 * 288);
        scores.truncate(n);
        Ok((masks, scores, n))
    }

    pub fn decode_dev(
        &mut self,
        cache: &PvsCache,
        points_xy_norm: &[f32],
        point_labels: &[i32],
        box_xyxy_norm: Option<[f32; 4]>,
        mask_in_288: Option<&[f32]>,
        multimask: bool,
    ) -> Result<(*const c_float, Vec<usize>, Vec<f32>), String> {
        let max_masks = if multimask { 3 } else { 1 };
        let mut chosen = vec![0 as c_int; max_masks];
        let mut scores = vec![0.0f32; max_masks];
        let mut nm: c_int = 0;
        let mut masks_dev: *const c_float = ptr::null();

        let pts_ptr = if points_xy_norm.is_empty() { ptr::null() } else { points_xy_norm.as_ptr() };
        let lbl_ptr = if point_labels.is_empty() { ptr::null() } else { point_labels.as_ptr() };
        let box_ptr = box_xyxy_norm.as_ref().map(|b| b.as_ptr()).unwrap_or(ptr::null());
        let mask_ptr = mask_in_288.map(|m| m.as_ptr()).unwrap_or(ptr::null());

        let rc = unsafe {
            halo_pvs_decode_dev(
                self.ptr,
                cache.ptr,
                pts_ptr,
                lbl_ptr,
                point_labels.len() as c_int,
                box_ptr,
                mask_ptr,
                if multimask { 1 } else { 0 },
                &mut masks_dev,
                chosen.as_mut_ptr(),
                scores.as_mut_ptr(),
                &mut nm,
                ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("halo_pvs_decode_dev failed: {rc}"));
        }
        let n = nm.max(0) as usize;
        scores.truncate(n);
        let chosen_idx = chosen[..n].iter().map(|&c| c as usize).collect();
        Ok((masks_dev, chosen_idx, scores))
    }
}

impl Drop for PvsEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_pvs_destroy(self.ptr) };
        }
    }
}

pub fn postprocess_mask(
    mask_288: &[f32],
    rgb_dev: *const u8,
    orig_w: i32,
    orig_h: i32,
    use_guided_filter: bool,
    gf_radius: i32,
    gf_eps: f32,
    threshold: f32,
) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; (orig_w as usize) * (orig_h as usize)];
    let rc = unsafe {
        halo_pvs_postprocess_mask(
            mask_288.as_ptr(),
            rgb_dev,
            orig_w,
            orig_h,
            if use_guided_filter { 1 } else { 0 },
            gf_radius,
            gf_eps,
            threshold,
            out.as_mut_ptr(),
            ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(format!("halo_pvs_postprocess_mask failed: {rc}"));
    }
    Ok(out)
}

pub fn postprocess_mask_dev_crop(
    mask_288_dev: *const c_float,
    gf_cache: Option<&mut GfCache>,
    rgb_dev: *const u8,
    orig_w: i32,
    orig_h: i32,
    use_guided_filter: bool,
    gf_radius: i32,
    gf_eps: f32,
    threshold: f32,
) -> ([i32; 4], Vec<u8>) {
    let mut box_xyxy = [0i32; 4];
    let mut out = vec![0u8; (orig_w as usize) * (orig_h as usize)];
    let gf_ptr = gf_cache.map(|c| c.ptr).unwrap_or(ptr::null_mut());
    unsafe {
        halo_postprocess_mask_dev_crop(
            mask_288_dev,
            gf_ptr,
            rgb_dev,
            orig_w,
            orig_h,
            if use_guided_filter { 1 } else { 0 },
            gf_radius,
            gf_eps,
            threshold,
            out.as_mut_ptr(),
            box_xyxy.as_mut_ptr(),
            ptr::null_mut(),
        );
    }
    let bw = (box_xyxy[2] - box_xyxy[0]).max(0) as usize;
    let bh = (box_xyxy[3] - box_xyxy[1]).max(0) as usize;
    out.truncate(bw * bh);
    (box_xyxy, out)
}

pub fn upsample_288_threshold_dev_crop(
    mask_288_dev: *const c_float,
    crop_w: i32,
    crop_h: i32,
    threshold: f32,
) -> Vec<u8> {
    let mut out = vec![0u8; (crop_w as usize) * (crop_h as usize)];
    unsafe {
        halo_upsample_288_threshold_dev_crop(
            mask_288_dev,
            crop_w,
            crop_h,
            threshold,
            out.as_mut_ptr(),
            ptr::null_mut(),
        );
    }
    out
}

pub struct PcsEngine {
    ptr: *mut HaloSamPcsEngine,
}

unsafe impl Send for PcsEngine {}
unsafe impl Sync for PcsEngine {}

impl PcsEngine {
    pub fn load(path: &Path, verbose: bool) -> Result<Self, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let ptr = unsafe { halo_pcs_create(c.as_ptr(), if verbose { 1 } else { 0 }) };
        if ptr.is_null() {
            return Err(format!("Failed to load PCS model: {}", path.display()));
        }
        Ok(Self { ptr })
    }

    pub fn encode_text(&mut self, token_ids: &[i32; 32]) -> Result<(DeviceBuf, DeviceBuf), String> {
        let text_dev = DeviceBuf::alloc(32 * 256 * 2);
        let pad_dev = DeviceBuf::alloc(32);
        let rc = unsafe {
            let r = halo_pcs_encode_text(
                self.ptr,
                token_ids.as_ptr(),
                text_dev.ptr,
                pad_dev.ptr as *mut u8,
                ptr::null_mut(),
            );
            halo_stream_sync(ptr::null_mut());
            r
        };
        if rc != 0 {
            return Err(format!("halo_pcs_encode_text failed: {rc}"));
        }
        Ok((text_dev, pad_dev))
    }

    pub fn decode(
        &mut self,
        vis: &HaloVisionOutputs,
        text_dev: &DeviceBuf,
        pad_dev: &DeviceBuf,
        threshold: f32,
        max_dets: usize,
    ) -> Result<(Vec<[f32; 4]>, Vec<f32>, Vec<f32>), String> {
        let cap = max_dets.min(200).max(1);
        let mut boxes_flat = vec![0.0f32; cap * 4];
        let mut scores = vec![0.0f32; cap];
        let mut masks = vec![0.0f32; cap * 288 * 288];
        let mut nd: c_int = 0;

        let rc = unsafe {
            halo_pcs_decode(
                self.ptr,
                vis,
                text_dev.ptr,
                pad_dev.ptr as *const u8,
                threshold,
                cap as c_int,
                boxes_flat.as_mut_ptr(),
                scores.as_mut_ptr(),
                masks.as_mut_ptr(),
                &mut nd,
                ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("halo_pcs_decode failed: {rc}"));
        }
        let n = (nd.max(0) as usize).min(cap);
        let boxes = (0..n)
            .map(|i| [boxes_flat[4 * i], boxes_flat[4 * i + 1], boxes_flat[4 * i + 2], boxes_flat[4 * i + 3]])
            .collect();
        scores.truncate(n);
        masks.truncate(n * 288 * 288);
        Ok((boxes, scores, masks))
    }

    pub fn decode_dev(
        &mut self,
        vis: &HaloVisionOutputs,
        text_dev: &DeviceBuf,
        pad_dev: &DeviceBuf,
        threshold: f32,
        max_dets: usize,
    ) -> Result<(Vec<[f32; 4]>, Vec<f32>, *const c_float), String> {
        let cap = max_dets.min(200).max(1);
        let mut boxes_flat = vec![0.0f32; cap * 4];
        let mut scores = vec![0.0f32; cap];
        let mut nd: c_int = 0;
        let mut masks_dev: *const c_float = ptr::null();

        let rc = unsafe {
            halo_pcs_decode_dev(
                self.ptr,
                vis,
                text_dev.ptr,
                pad_dev.ptr as *const u8,
                threshold,
                cap as c_int,
                boxes_flat.as_mut_ptr(),
                scores.as_mut_ptr(),
                &mut masks_dev,
                &mut nd,
                ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("halo_pcs_decode_dev failed: {rc}"));
        }
        let n = (nd.max(0) as usize).min(cap);
        let boxes = (0..n)
            .map(|i| [boxes_flat[4 * i], boxes_flat[4 * i + 1], boxes_flat[4 * i + 2], boxes_flat[4 * i + 3]])
            .collect();
        scores.truncate(n);
        Ok((boxes, scores, masks_dev))
    }
}

impl Drop for PcsEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_pcs_destroy(self.ptr) };
        }
    }
}
