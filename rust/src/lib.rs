//! Unified Huawei Ascend 910B (`dav-c220-vec`) AIV kernel suite for Rust engines
//! (`OminiX-DS4F-Ascend`, `OminiX-Mistral5-Ascend`, `OminiX-GLM53-Ascend`, `OminiX-Ascend`).
//!
//! Embeds the compiled 28-kernel `dav-c220-vec` ELF directly via `include_bytes!` and
//! provides typed, AclGraph-capturable `aclrtLaunchKernelWithHostArgs` launchers.

pub mod ffi;

use ffi::{
    aclrtBinaryGetFunction, aclrtBinaryLoadFromData, aclrtBinaryUnLoad,
    aclrtLaunchKernelWithHostArgs, AclError, AclrtBinHandle, AclrtBinaryLoadOption,
    AclrtBinaryLoadOptions, AclrtFuncHandle, AclrtStream, ACL_RT_BINARY_LOAD_OPT_MAGIC,
    ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE,
};
use libc::c_void;
use std::ffi::CString;
use std::fmt;
use std::ptr;

/// Embedded unified `dav-c220-vec` Ascend C AIV kernel ELF (28 shared operators).
pub const ELF_DAV_C220_VEC: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ominix_aiv_kernels.elf"));

// --- Flag constants matching `include/ominix_aiv.h` and `kernels/*.inl` ---

pub const NORM_BF16_ADD_RESIDUAL: i64 = 1 << 0;
pub const NORM_BF16_EMIT_BF16: i64 = 1 << 1;
pub const NORM_BF16_EMIT_I8: i64 = 1 << 2;
pub const NORM_BF16_ROUND_BEFORE_QUANT: i64 = 1 << 3;

pub const NORM_F16_ADD_RESIDUAL: i64 = 1 << 0;
pub const NORM_F16_DO_NORM: i64 = 1 << 1;
pub const NORM_F16_EMIT_F16: i64 = 1 << 2;
pub const NORM_F16_EMIT_I8: i64 = 1 << 3;
pub const NORM_F16_ROUND_BEFORE_QUANT: i64 = 1 << 4;

pub const ADALN_DO_GATE_RES: i64 = 1 << 0;
pub const ADALN_EMIT_FLOAT16: i64 = 1 << 1;
pub const ADALN_EMIT_I8: i64 = 1 << 2;
pub const ADALN_NO_ADALN: i64 = 1 << 3;

pub const SWIGLU_EMIT_I8: i64 = 1 << 0;
pub const SWIGLU_EMIT_FLOAT16: i64 = 1 << 1;
pub const SWIGLU_ROUND_BEFORE_QUANT: i64 = 1 << 2;

pub const GELU_ADD_BIAS: i64 = 1 << 0;
pub const GELU_TANH: i64 = 1 << 1;
pub const GELU_ERF: i64 = 1 << 2;

pub const ULYSSES_EMIT_I8: i64 = 1 << 0;
pub const ULYSSES_EMIT_F16: i64 = 1 << 1;

const MAX_BLOCKS: u32 = 48;

#[derive(Debug, Clone)]
pub struct AivError {
    pub op: String,
    pub code: AclError,
}

impl fmt::Display for AivError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ominix-aiv {} failed with ACL error {}", self.op, self.code)
    }
}

impl std::error::Error for AivError {}

#[inline]
fn check_acl(code: AclError, op: &str) -> Result<(), AivError> {
    if code == 0 {
        Ok(())
    } else {
        Err(AivError {
            op: op.to_string(),
            code,
        })
    }
}

#[inline]
fn choose_blocks(work: i64) -> u32 {
    work.clamp(1, MAX_BLOCKS as i64) as u32
}

/// Loaded handle to all 28 shared Ascend C (`dav-c220-vec`) AIV kernels on the
/// current Ascend device context. Automatically unloads the ELF on `Drop`.
pub struct AivKernels {
    pub bin_handle: AclrtBinHandle,
    /* Category A */
    pub fn_rmsnorm_q8_bf16: AclrtFuncHandle,
    pub fn_rmsnorm_q8_f16: AclrtFuncHandle,
    pub fn_dynquant_bf16: AclrtFuncHandle,
    pub fn_dynquant_f16: AclrtFuncHandle,
    pub fn_layernorm_bf16: AclrtFuncHandle,
    pub fn_gated_rmsnorm_bf16: AclrtFuncHandle,
    pub fn_adaln_q8_bf16: AclrtFuncHandle,
    pub fn_adaln_q8_f16: AclrtFuncHandle,
    pub fn_gate_res_bf16: AclrtFuncHandle,
    pub fn_gate_res_f16: AclrtFuncHandle,
    /* Category B */
    pub fn_swiglu_q8_bf16: AclrtFuncHandle,
    pub fn_swiglu_q8_f16: AclrtFuncHandle,
    pub fn_clamped_relu2_bf16: AclrtFuncHandle,
    pub fn_clamped_relu2_w_bf16: AclrtFuncHandle,
    pub fn_bias_gelu_f16: AclrtFuncHandle,
    pub fn_euler_f32: AclrtFuncHandle,
    pub fn_euler_f16: AclrtFuncHandle,
    /* Category C */
    pub fn_cast_f32_argmax_bf16: AclrtFuncHandle,
    pub fn_gather_rows_bf16: AclrtFuncHandle,
    pub fn_scatter_w_add_bf16: AclrtFuncHandle,
    pub fn_reduce_topk_bf16: AclrtFuncHandle,
    pub fn_scale_causal_mask_f32: AclrtFuncHandle,
    /* Category D */
    pub fn_causal_conv1d_silu_bf16: AclrtFuncHandle,
    pub fn_mxfp4_dequant_bf16: AclrtFuncHandle,
    pub fn_mxfp4_gemv_fused_bf16: AclrtFuncHandle,
    /* Category E */
    pub fn_ul_unpack_qkv_i8: AclrtFuncHandle,
    pub fn_ul_pack_out_i8: AclrtFuncHandle,
    pub fn_ul_unpack_out_i8_q8: AclrtFuncHandle,
}

unsafe impl Send for AivKernels {}
unsafe impl Sync for AivKernels {}

impl Drop for AivKernels {
    fn drop(&mut self) {
        if !self.bin_handle.is_null() {
            unsafe {
                let _ = aclrtBinaryUnLoad(self.bin_handle);
            }
            self.bin_handle = ptr::null_mut();
        }
    }
}

impl AivKernels {
    /// Load the unified 28-kernel ELF onto the currently active Ascend device.
    pub fn load() -> Result<Self, AivError> {
        let opt = AclrtBinaryLoadOption {
            opt_type: ACL_RT_BINARY_LOAD_OPT_MAGIC,
            value: [ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE, 0, 0, 0],
        };
        let opts = AclrtBinaryLoadOptions {
            options: &opt,
            num_opt: 1,
        };
        let mut bin_handle: AclrtBinHandle = ptr::null_mut();
        check_acl(
            unsafe {
                aclrtBinaryLoadFromData(
                    ELF_DAV_C220_VEC.as_ptr() as *const c_void,
                    ELF_DAV_C220_VEC.len(),
                    &opts,
                    &mut bin_handle,
                )
            },
            "aclrtBinaryLoadFromData(ominix_aiv_kernels.elf)",
        )?;
        let get_fn = |name: &str| -> Result<AclrtFuncHandle, AivError> {
            let cname = CString::new(name).unwrap();
            let mut fh: AclrtFuncHandle = ptr::null_mut();
            check_acl(
                unsafe { aclrtBinaryGetFunction(bin_handle, cname.as_ptr(), &mut fh) },
                name,
            )?;
            Ok(fh)
        };
        let kernels = Self::resolve(bin_handle, get_fn);
        if kernels.is_err() {
            // No AivKernels instance exists to run Drop on partial lookup.
            let _ = unsafe { aclrtBinaryUnLoad(bin_handle) };
        }
        kernels
    }

    fn resolve(
        bin_handle: AclrtBinHandle,
        mut get_fn: impl FnMut(&str) -> Result<AclrtFuncHandle, AivError>,
    ) -> Result<Self, AivError> {
        Ok(Self {
            bin_handle,
            fn_rmsnorm_q8_bf16: get_fn("ominix_rmsnorm_quant_i8_bf16")?,
            fn_rmsnorm_q8_f16: get_fn("ominix_rmsnorm_quant_i8_f16")?,
            fn_dynquant_bf16: get_fn("ominix_dynamic_quant_bf16_i8")?,
            fn_dynquant_f16: get_fn("ominix_dynamic_quant_f16_i8")?,
            fn_layernorm_bf16: get_fn("ominix_layernorm_bf16")?,
            fn_gated_rmsnorm_bf16: get_fn("ominix_gated_rmsnorm_bf16")?,
            fn_adaln_q8_bf16: get_fn("ominix_rmsnorm_adaln_quant_i8_bf16")?,
            fn_adaln_q8_f16: get_fn("ominix_rmsnorm_adaln_quant_i8_f16")?,
            fn_gate_res_bf16: get_fn("ominix_gate_res_bf16")?,
            fn_gate_res_f16: get_fn("ominix_gate_res_f16")?,
            fn_swiglu_q8_bf16: get_fn("ominix_swiglu_quant_i8_bf16")?,
            fn_swiglu_q8_f16: get_fn("ominix_swiglu_quant_i8_f16")?,
            fn_clamped_relu2_bf16: get_fn("ominix_clamped_relu2_bf16")?,
            fn_clamped_relu2_w_bf16: get_fn("ominix_clamped_relu2_weighted_bf16")?,
            fn_bias_gelu_f16: get_fn("ominix_bias_gelu_f16")?,
            fn_euler_f32: get_fn("ominix_euler_step_f32")?,
            fn_euler_f16: get_fn("ominix_euler_step_f16")?,
            fn_cast_f32_argmax_bf16: get_fn("ominix_cast_f32_argmax_bf16")?,
            fn_gather_rows_bf16: get_fn("ominix_gather_rows_bf16")?,
            fn_scatter_w_add_bf16: get_fn("ominix_scatter_weighted_add_bf16")?,
            fn_reduce_topk_bf16: get_fn("ominix_reduce_topk_bf16")?,
            fn_scale_causal_mask_f32: get_fn("ominix_scale_causal_mask_f32")?,
            fn_causal_conv1d_silu_bf16: get_fn("ominix_causal_conv1d_silu_bf16")?,
            fn_mxfp4_dequant_bf16: get_fn("ominix_mxfp4_dequant_bf16")?,
            fn_mxfp4_gemv_fused_bf16: get_fn("ominix_mxfp4_gemv_fused_bf16")?,
            fn_ul_unpack_qkv_i8: get_fn("ominix_ulysses_unpack_qkv_i8")?,
            fn_ul_pack_out_i8: get_fn("ominix_ulysses_pack_out_i8")?,
            fn_ul_unpack_out_i8_q8: get_fn("ominix_ulysses_unpack_out_i8_q8")?,
        })
    }

    pub fn get_function(&self, symbol: &str) -> Result<AclrtFuncHandle, AivError> {
        let cname = CString::new(symbol).unwrap();
        let mut fh: AclrtFuncHandle = ptr::null_mut();
        check_acl(
            unsafe { aclrtBinaryGetFunction(self.bin_handle, cname.as_ptr(), &mut fh) },
            symbol,
        )?;
        Ok(fh)
    }

    #[inline]
    unsafe fn launch<T>(&self, fn_h: AclrtFuncHandle, blocks: u32, stream: AclrtStream, mut args: T, name: &str) -> Result<(), AivError> {
        check_acl(
            aclrtLaunchKernelWithHostArgs(
                fn_h,
                blocks,
                stream,
                ptr::null_mut(),
                &mut args as *mut T as *mut c_void,
                std::mem::size_of::<T>(),
                ptr::null_mut(),
                0,
            ),
            name,
        )
    }

    /* --- Category A --- */

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rmsnorm_quant_i8_bf16(
        &self,
        stream: AclrtStream,
        x_in_bf16: *mut c_void,
        res_bf16: *mut c_void,
        gamma_bf16: *mut c_void,
        y_bf16_out: *mut c_void,
        y_i8_out: *mut c_void,
        y_sc_out: *mut c_void,
        t: i64,
        d: i64,
        eps: f32,
        flags: i64,
    ) -> Result<(), AivError> {
        if t <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args {
            x: *mut c_void, res: *mut c_void, g: *mut c_void,
            ybf: *mut c_void, yi8: *mut c_void, ysc: *mut c_void,
            t: i64, d: i64, eps_bits: u64, flags: i64,
        }
        self.launch(
            self.fn_rmsnorm_q8_bf16,
            choose_blocks(t),
            stream,
            Args { x: x_in_bf16, res: res_bf16, g: gamma_bf16, ybf: y_bf16_out, yi8: y_i8_out, ysc: y_sc_out, t, d, eps_bits: eps.to_bits() as u64, flags },
            "ominix_rmsnorm_quant_i8_bf16",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rmsnorm_quant_i8_f16(
        &self,
        stream: AclrtStream,
        x_f16: *mut c_void,
        res_f16: *mut c_void,
        gamma_f32: *mut c_void,
        out_f16: *mut c_void,
        out_i8: *mut c_void,
        out_sc_f32: *mut c_void,
        t: i64,
        d: i64,
        eps: f32,
        flags: i64,
    ) -> Result<(), AivError> {
        if t <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args {
            x: *mut c_void, res: *mut c_void, g: *mut c_void,
            of16: *mut c_void, oi8: *mut c_void, osc: *mut c_void,
            t: i64, d: i64, eps_bits: u64, flags: i64,
        }
        self.launch(
            self.fn_rmsnorm_q8_f16,
            choose_blocks(t),
            stream,
            Args { x: x_f16, res: res_f16, g: gamma_f32, of16: out_f16, oi8: out_i8, osc: out_sc_f32, t, d, eps_bits: eps.to_bits() as u64, flags },
            "ominix_rmsnorm_quant_i8_f16",
        )
    }

    pub unsafe fn launch_dynamic_quant_bf16_i8(
        &self, stream: AclrtStream, x_bf16: *mut c_void, y_i8: *mut c_void, y_sc: *mut c_void, t: i64, d: i64,
    ) -> Result<(), AivError> {
        if t <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { x: *mut c_void, yi8: *mut c_void, ysc: *mut c_void, t: i64, d: i64 }
        self.launch(self.fn_dynquant_bf16, choose_blocks(t), stream, Args { x: x_bf16, yi8: y_i8, ysc: y_sc, t, d }, "ominix_dynamic_quant_bf16_i8")
    }

    pub unsafe fn launch_dynamic_quant_f16_i8(
        &self, stream: AclrtStream, x_f16: *mut c_void, y_i8: *mut c_void, y_sc: *mut c_void, t: i64, d: i64,
    ) -> Result<(), AivError> {
        if t <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { x: *mut c_void, yi8: *mut c_void, ysc: *mut c_void, t: i64, d: i64 }
        self.launch(self.fn_dynquant_f16, choose_blocks(t), stream, Args { x: x_f16, yi8: y_i8, ysc: y_sc, t, d }, "ominix_dynamic_quant_f16_i8")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_layernorm_bf16(
        &self, stream: AclrtStream, x_bf16: *mut c_void, w_bf16: *mut c_void, b_bf16: *mut c_void, out_bf16: *mut c_void,
        t: i64, d: i64, eps: f32,
    ) -> Result<(), AivError> {
        if t <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { x: *mut c_void, w: *mut c_void, b: *mut c_void, out: *mut c_void, t: i64, d: i64, eps_bits: u64 }
        self.launch(self.fn_layernorm_bf16, choose_blocks(t), stream, Args { x: x_bf16, w: w_bf16, b: b_bf16, out: out_bf16, t, d, eps_bits: eps.to_bits() as u64 }, "ominix_layernorm_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gated_rmsnorm_bf16(
        &self, stream: AclrtStream, x_bf16: *mut c_void, gate_bf16: *mut c_void, weight_bf16: *mut c_void, out_bf16: *mut c_void,
        t: i64, h: i64, gate_stride: i64, gate_col_off: i64, eps: f32,
    ) -> Result<(), AivError> {
        if t <= 0 || h <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args {
            x: *mut c_void, g: *mut c_void, w: *mut c_void, out: *mut c_void,
            t: i64, h: i64, gate_stride: i64, gate_col_off: i64, eps_bits: u64,
        }
        self.launch(
            self.fn_gated_rmsnorm_bf16,
            choose_blocks(t * h),
            stream,
            Args { x: x_bf16, g: gate_bf16, w: weight_bf16, out: out_bf16, t, h, gate_stride, gate_col_off, eps_bits: eps.to_bits() as u64 },
            "ominix_gated_rmsnorm_bf16",
        )
    }

    /* --- Category B --- */

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_swiglu_quant_i8_bf16(
        &self, stream: AclrtStream,
        gate_up_bf16: *mut c_void, y_bf16_out: *mut c_void, y_i8_out: *mut c_void, y_sc_out: *mut c_void,
        t: i64, n: i64, limit: f32, flags: i64,
    ) -> Result<(), AivError> {
        if t <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args {
            gu: *mut c_void, ybf: *mut c_void, yi8: *mut c_void, ysc: *mut c_void,
            t: i64, n: i64, limit_bits: u64, flags: i64,
        }
        self.launch(
            self.fn_swiglu_q8_bf16,
            choose_blocks(t),
            stream,
            Args { gu: gate_up_bf16, ybf: y_bf16_out, yi8: y_i8_out, ysc: y_sc_out, t, n, limit_bits: limit.to_bits() as u64, flags },
            "ominix_swiglu_quant_i8_bf16",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_swiglu_quant_i8_f16(
        &self, stream: AclrtStream,
        gate_up_f16: *mut c_void, y_f16_out: *mut c_void, y_i8_out: *mut c_void, y_sc_out: *mut c_void,
        t: i64, n: i64, flags: i64,
    ) -> Result<(), AivError> {
        if t <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { gu: *mut c_void, yf16: *mut c_void, yi8: *mut c_void, ysc: *mut c_void, t: i64, n: i64, flags: i64 }
        self.launch(
            self.fn_swiglu_q8_f16,
            choose_blocks(t),
            stream,
            Args { gu: gate_up_f16, yf16: y_f16_out, yi8: y_i8_out, ysc: y_sc_out, t, n, flags },
            "ominix_swiglu_quant_i8_f16",
        )
    }

    pub unsafe fn launch_clamped_relu2_bf16(
        &self, stream: AclrtStream, x_bf16: *mut c_void, out_bf16: *mut c_void, n: i64, scale: f32,
    ) -> Result<(), AivError> {
        if n <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { x: *mut c_void, out: *mut c_void, n: i64, scale_bits: u64 }
        self.launch(self.fn_clamped_relu2_bf16, choose_blocks((n + 4095) / 4096), stream, Args { x: x_bf16, out: out_bf16, n, scale_bits: scale.to_bits() as u64 }, "ominix_clamped_relu2_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_clamped_relu2_weighted_bf16(
        &self, stream: AclrtStream, x_bf16: *mut c_void, topk_w_f32: *mut c_void, out_bf16: *mut c_void,
        tok_idx: i64, k_top: i64, h_loc: i64, scale: f32,
    ) -> Result<(), AivError> {
        if k_top <= 0 || h_loc <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { x: *mut c_void, w: *mut c_void, out: *mut c_void, tok_idx: i64, k_top: i64, h_loc: i64, scale_bits: u64 }
        self.launch(self.fn_clamped_relu2_w_bf16, choose_blocks(k_top), stream, Args { x: x_bf16, w: topk_w_f32, out: out_bf16, tok_idx, k_top, h_loc, scale_bits: scale.to_bits() as u64 }, "ominix_clamped_relu2_weighted_bf16")
    }

    /* --- Category C --- */

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_cast_f32_argmax_bf16(
        &self, stream: AclrtStream,
        logits_bf16: *mut c_void, logits_f32_out: *mut c_void, top1_val_out: *mut c_void, top1_idx_i64_out: *mut c_void,
        t: i64, v: i64,
    ) -> Result<(), AivError> {
        if t <= 0 || v <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { inp: *mut c_void, f32_out: *mut c_void, val: *mut c_void, idx: *mut c_void, t: i64, v: i64 }
        self.launch(self.fn_cast_f32_argmax_bf16, choose_blocks(t), stream, Args { inp: logits_bf16, f32_out: logits_f32_out, val: top1_val_out, idx: top1_idx_i64_out, t, v }, "ominix_cast_f32_argmax_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gather_rows_bf16(
        &self, stream: AclrtStream, src_bf16: *mut c_void, idx_i32: *mut c_void, dst_bf16: *mut c_void,
        off: i64, m: i64, d: i64,
    ) -> Result<(), AivError> {
        if m <= 0 || d <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { s: *mut c_void, i: *mut c_void, d_ptr: *mut c_void, off: i64, m: i64, d: i64 }
        self.launch(self.fn_gather_rows_bf16, choose_blocks(m), stream, Args { s: src_bf16, i: idx_i32, d_ptr: dst_bf16, off, m, d }, "ominix_gather_rows_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_scatter_weighted_add_bf16(
        &self, stream: AclrtStream, src_bf16: *mut c_void, idx_i32: *mut c_void, w_f32: *mut c_void, dst_bf16: *mut c_void,
        off: i64, m: i64, d: i64,
    ) -> Result<(), AivError> {
        if m <= 0 || d <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { s: *mut c_void, i: *mut c_void, w: *mut c_void, d_ptr: *mut c_void, off: i64, m: i64, d: i64 }
        self.launch(self.fn_scatter_w_add_bf16, choose_blocks(m), stream, Args { s: src_bf16, i: idx_i32, w: w_f32, d_ptr: dst_bf16, off, m, d }, "ominix_scatter_weighted_add_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_reduce_topk_bf16(
        &self, stream: AclrtStream, src_bf16: *mut c_void, slots_i32: *mut c_void, topk_w_f32: *mut c_void, out_bf16: *mut c_void,
        t: i64, k_top: i64, d: i64,
    ) -> Result<(), AivError> {
        if t <= 0 || k_top <= 0 || d <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { s: *mut c_void, sl: *mut c_void, w: *mut c_void, out: *mut c_void, t: i64, k_top: i64, d: i64 }
        let chunk = if t <= 8 { 256 } else { 1536 };
        let jobs = t * ((d + chunk - 1) / chunk);
        self.launch(self.fn_reduce_topk_bf16, choose_blocks(jobs), stream, Args { s: src_bf16, sl: slots_i32, w: topk_w_f32, out: out_bf16, t, k_top, d }, "ominix_reduce_topk_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_scale_causal_mask_f32(
        &self, stream: AclrtStream, in_bf16: *mut c_void, pos_i32: *mut c_void, out_f32: *mut c_void,
        t: i64, hq: i64, n: i64, p0: i64, scale: f32,
    ) -> Result<(), AivError> {
        if t <= 0 || hq <= 0 || n <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { inp: *mut c_void, pos: *mut c_void, out: *mut c_void, t: i64, hq: i64, n: i64, p0: i64, scale_bits: u64 }
        self.launch(self.fn_scale_causal_mask_f32, choose_blocks(t * hq), stream, Args { inp: in_bf16, pos: pos_i32, out: out_f32, t, hq, n, p0, scale_bits: scale.to_bits() as u64 }, "ominix_scale_causal_mask_f32")
    }

    /* --- Category D --- */

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_causal_conv1d_silu_bf16(
        &self, stream: AclrtStream, state_in: *mut c_void, x: *mut c_void, weight: *mut c_void,
        out: *mut c_void, state_out: *mut c_void, t: i64, c: i64, x_stride: i64,
    ) -> Result<(), AivError> {
        if t <= 0 || c <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { si: *mut c_void, x: *mut c_void, w: *mut c_void, out: *mut c_void, so: *mut c_void, t: i64, c: i64, x_stride: i64 }
        self.launch(self.fn_causal_conv1d_silu_bf16, choose_blocks((c + 127) / 128), stream, Args { si: state_in, x, w: weight, out, so: state_out, t, c, x_stride }, "ominix_causal_conv1d_silu_bf16")
    }

    pub unsafe fn launch_mxfp4_dequant_bf16(
        &self, stream: AclrtStream, w_u8: *mut c_void, scale_u8: *mut c_void, out_bf16: *mut c_void,
        n: i64, k: i64,
    ) -> Result<(), AivError> {
        if n <= 0 || k <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { w: *mut c_void, s: *mut c_void, out: *mut c_void, n: i64, k: i64 }
        let groups = (n * k) / 32;
        self.launch(self.fn_mxfp4_dequant_bf16, choose_blocks((groups + 191) / 192), stream, Args { w: w_u8, s: scale_u8, out: out_bf16, n, k }, "ominix_mxfp4_dequant_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_mxfp4_gemv_fused_bf16(
        &self, stream: AclrtStream,
        x_bf16: *mut c_void, w_u8: *mut c_void, scale_u8: *mut c_void, alpha_f32: *mut c_void, out_bf16: *mut c_void,
        t: i64, n: i64, k: i64, mode: i64, param: f32,
    ) -> Result<(), AivError> {
        if t <= 0 || n <= 0 || k <= 0 { return Ok(()); }
        #[repr(C)]
        struct Args { x: *mut c_void, w: *mut c_void, s: *mut c_void, alpha: *mut c_void, out: *mut c_void, t: i64, n: i64, k: i64, mode: i64, p_bits: u64 }
        self.launch(self.fn_mxfp4_gemv_fused_bf16, choose_blocks(n), stream, Args { x: x_bf16, w: w_u8, s: scale_u8, alpha: alpha_f32, out: out_bf16, t, n, k, mode, p_bits: param.to_bits() as u64 }, "ominix_mxfp4_gemv_fused_bf16")
    }
}

#[test]
fn all_lookup_names_are_in_the_linked_image() {
    let symbols: std::collections::HashSet<_> = ELF_DAV_C220_VEC.split(|&byte| byte == 0).collect();
    let mut lookups = std::collections::HashSet::new();
    AivKernels::resolve(ptr::null_mut(), |name| {
        assert!(
            symbols.contains(name.as_bytes()),
            "missing AIV symbol {name}"
        );
        assert!(
            lookups.insert(name.to_owned()),
            "duplicate AIV symbol {name}"
        );
        Ok(ptr::null_mut())
    })
    .unwrap();
    assert_eq!(lookups.len(), 28);
}
