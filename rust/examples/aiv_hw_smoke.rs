//! Real Ascend 910B hardware smoke & parity verification for the Rust `ominix-aiv-kernels` crate.

use libc::{c_int, c_void, size_t};
use ominix_aiv::{AivKernels, ELF_DAV_C220_VEC, NORM_BF16_EMIT_BF16, NORM_BF16_EMIT_I8, NORM_BF16_ROUND_BEFORE_QUANT, SWIGLU_EMIT_FLOAT16, SWIGLU_EMIT_I8, SWIGLU_ROUND_BEFORE_QUANT};
use std::ptr;

#[link(name = "ascendcl")]
extern "C" {
    fn aclInit(cfg: *const libc::c_char) -> c_int;
    fn aclFinalize() -> c_int;
    fn aclrtSetDevice(dev: c_int) -> c_int;
    fn aclrtCreateStream(stream: *mut *mut c_void) -> c_int;
    fn aclrtDestroyStream(stream: *mut c_void) -> c_int;
    fn aclrtSynchronizeStream(stream: *mut c_void) -> c_int;
    fn aclrtMalloc(ptr: *mut *mut c_void, size: size_t, policy: c_int) -> c_int;
    fn aclrtFree(ptr: *mut c_void) -> c_int;
    fn aclrtMemcpy(dst: *mut c_void, dst_max: size_t, src: *const c_void, count: size_t, kind: c_int) -> c_int;
}

fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    let lsb = (u >> 16) & 1;
    ((u.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
}
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

unsafe fn dmalloc(n: usize) -> *mut c_void {
    let mut p = ptr::null_mut();
    assert_eq!(aclrtMalloc(&mut p, n.max(64), 0), 0);
    p
}

fn main() {
    println!(
        "=== ominix-aiv-kernels Rust 910B Hardware Smoke (ELF={} bytes) ===",
        ELF_DAV_C220_VEC.len()
    );
    unsafe {
        assert_eq!(aclInit(ptr::null()), 0);
        assert_eq!(aclrtSetDevice(0), 0);
        let mut stream = ptr::null_mut();
        assert_eq!(aclrtCreateStream(&mut stream), 0);

        let aiv = AivKernels::load().expect("AivKernels::load() failed");
        println!("  [PASS] Loaded all 28 dav-c220-vec AIV symbols from unified ELF");

        // 1. RMSNorm + Dynamic INT8 Quant (D=5120, T=2)
        let (t, d) = (2usize, 5120usize);
        let xb: Vec<u16> = (0..t * d).map(|i| f32_to_bf16(((i % 97) as f32 - 48.0) * 0.04)).collect();
        let gb: Vec<u16> = (0..d).map(|i| f32_to_bf16(0.8 + (i % 13) as f32 * 0.03)).collect();
        let (dx, dg, dyb, dyi, dsc) = (dmalloc(t*d*2), dmalloc(d*2), dmalloc(t*d*2), dmalloc(t*d), dmalloc(t*4));
        aclrtMemcpy(dx, t*d*2, xb.as_ptr() as *const c_void, t*d*2, 1);
        aclrtMemcpy(dg, d*2, gb.as_ptr() as *const c_void, d*2, 1);
        aiv.launch_rmsnorm_quant_i8_bf16(
            stream, dx, ptr::null_mut(), dg, dyb, dyi, dsc,
            t as i64, d as i64, 1e-6,
            NORM_BF16_EMIT_BF16 | NORM_BF16_EMIT_I8 | NORM_BF16_ROUND_BEFORE_QUANT,
        ).unwrap();
        assert_eq!(aclrtSynchronizeStream(stream), 0);
        let mut yb = vec![0u16; t * d];
        aclrtMemcpy(yb.as_mut_ptr() as *mut c_void, t*d*2, dyb, t*d*2, 2);
        let mut max_abs = 0.0f64;
        for r in 0..t {
            let ss: f64 = (0..d).map(|j| (bf16_to_f32(xb[r*d+j]) as f64).powi(2)).sum();
            let inv = 1.0 / (ss / d as f64 + 1e-6).sqrt();
            for j in 0..d {
                let ref_v = bf16_to_f32(f32_to_bf16((bf16_to_f32(xb[r*d+j]) as f64 * inv * bf16_to_f32(gb[j]) as f64) as f32)) as f64;
                max_abs = max_abs.max((bf16_to_f32(yb[r*d+j]) as f64 - ref_v).abs());
            }
        }
        println!("  [PASS] launch_rmsnorm_quant_i8_bf16   max_abs={max_abs:.6}");
        assert!(max_abs <= 0.02);
        aclrtFree(dx); aclrtFree(dg); aclrtFree(dyb); aclrtFree(dyi); aclrtFree(dsc);

        // 2. ClippedSwiGLU + INT8 Quant (N=2304, limit=10.0)
        let n = 2304usize;
        let gu: Vec<u16> = (0..t * 2 * n).map(|i| f32_to_bf16(((i % 53) as f32 - 26.0) * 0.5)).collect();
        let (dgu, dyb2, dyi2, dsc2) = (dmalloc(t*2*n*2), dmalloc(t*n*2), dmalloc(t*n), dmalloc(t*4));
        aclrtMemcpy(dgu, t*2*n*2, gu.as_ptr() as *const c_void, t*2*n*2, 1);
        aiv.launch_swiglu_quant_i8_bf16(
            stream, dgu, dyb2, dyi2, dsc2, t as i64, n as i64, 10.0,
            SWIGLU_EMIT_I8 | SWIGLU_EMIT_FLOAT16 | SWIGLU_ROUND_BEFORE_QUANT,
        ).unwrap();
        assert_eq!(aclrtSynchronizeStream(stream), 0);
        let mut yb2 = vec![0u16; t * n];
        aclrtMemcpy(yb2.as_mut_ptr() as *mut c_void, t*n*2, dyb2, t*n*2, 2);
        let mut ma2 = 0.0f64;
        for r in 0..t {
            for j in 0..n {
                let g = (bf16_to_f32(gu[r*2*n + j]) as f64).min(10.0);
                let u = (bf16_to_f32(gu[r*2*n + n + j]) as f64).clamp(-10.0, 10.0);
                let ref_v = bf16_to_f32(f32_to_bf16((g / (1.0 + (-g.max(-80.0)).exp()) * u) as f32)) as f64;
                ma2 = ma2.max((bf16_to_f32(yb2[r*n+j]) as f64 - ref_v).abs());
            }
        }
        println!("  [PASS] launch_swiglu_quant_i8_bf16    max_abs={ma2:.6}");
        assert!(ma2 <= 0.5);
        aclrtFree(dgu); aclrtFree(dyb2); aclrtFree(dyi2); aclrtFree(dsc2);

        // 3. CastF32 + ArgMax (V=32320)
        let v = 32320usize;
        let mut logits = vec![f32_to_bf16(-1.0); t * v];
        logits[777] = f32_to_bf16(9.5);
        logits[v + 31000] = f32_to_bf16(12.25);
        let (dl, df, dv, di) = (dmalloc(t*v*2), dmalloc(t*v*4), dmalloc(t*4), dmalloc(t*8));
        aclrtMemcpy(dl, t*v*2, logits.as_ptr() as *const c_void, t*v*2, 1);
        aiv.launch_cast_f32_argmax_bf16(stream, dl, df, dv, di, t as i64, v as i64).unwrap();
        assert_eq!(aclrtSynchronizeStream(stream), 0);
        let mut idx_out = vec![0i64; t];
        aclrtMemcpy(idx_out.as_mut_ptr() as *mut c_void, t*8, di, t*8, 2);
        assert_eq!(idx_out, vec![777, 31000]);
        println!("  [PASS] launch_cast_f32_argmax_bf16    top1={:?}", idx_out);
        aclrtFree(dl); aclrtFree(df); aclrtFree(dv); aclrtFree(di);

        drop(aiv);
        aclrtDestroyStream(stream);
        aclFinalize();
    }
    println!("=== Rust ominix-aiv-kernels Hardware Smoke PASSED ===");
}
