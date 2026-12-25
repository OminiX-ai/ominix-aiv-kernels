use libc::{c_char, c_int, c_void, size_t};

pub type AclError = c_int;
pub type AclrtStream = *mut c_void;
pub type AclrtBinHandle = *mut c_void;
pub type AclrtFuncHandle = *mut c_void;

pub const ACL_RT_BINARY_LOAD_OPT_MAGIC: i32 = 2;
pub const ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE: u32 = 0x4141_5246;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AclrtBinaryLoadOption {
    pub opt_type: i32,
    pub value: [u32; 4],
}

#[repr(C)]
pub struct AclrtBinaryLoadOptions {
    pub options: *const AclrtBinaryLoadOption,
    pub num_opt: size_t,
}

#[link(name = "ascendcl")]
extern "C" {
    pub fn aclrtBinaryLoadFromData(
        data: *const c_void,
        length: size_t,
        options: *const AclrtBinaryLoadOptions,
        bin_handle: *mut AclrtBinHandle,
    ) -> AclError;

    pub fn aclrtBinaryUnLoad(bin_handle: AclrtBinHandle) -> AclError;

    pub fn aclrtBinaryGetFunction(
        bin_handle: AclrtBinHandle,
        kernel_name: *const c_char,
        func_handle: *mut AclrtFuncHandle,
    ) -> AclError;

    pub fn aclrtLaunchKernelWithHostArgs(
        func_handle: AclrtFuncHandle,
        block_dim: u32,
        stream: AclrtStream,
        cfg: *mut c_void,
        host_args: *mut c_void,
        args_size: size_t,
        place_holder_array: *mut c_void,
        place_holder_num: size_t,
    ) -> AclError;
}
