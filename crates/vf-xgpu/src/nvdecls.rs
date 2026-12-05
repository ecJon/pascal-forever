//! Own-text declarations of the NVIDIA DRM ioctls that turn a dma-buf of one GPU's video memory
//! into a CUDA device pointer on another GPU, and of the one NVKMS wrap that lets a GPU import its
//! own window back.
//!
//! This module is this project's own text under NVIDIA's (and Linux's) names only, like
//! `crates/vf-fwdgen/bf16tc/decls.h`: every name, type and value here was checked against the
//! sources it names and no text of those sources is copied. The values were recorded by running the
//! C arithmetic of `tests/gpu/peer-dma-probe-nvdecls.h` (2026-12-05, gcc 14.2.0 of this machine):
//! `PDP_DRM_IOCTL_PRIME_FD_TO_HANDLE` = 0xC00C642E, `PDP_DRM_IOCTL_GEM_CLOSE` = 0x40086409,
//! `PDP_DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY` = 0xC018644D; the numbers are asserted in the
//! test below by recomputing the `_IOWR`/`_IOW` encoding (`_IOC(((_IOC_WRITE=1)|(_IOC_READ=2)),
//! type, nr, size)`, size in the 14 bits at 16, type at 8, nr at 0, of Linux's asm-generic/ioctl.h
//! as x86-64 lays it out).
//!
//! Sources (the ones `tests/gpu/peer-dma-probe-nvdecls.h` names; that header is this crate's
//! reference record of them):
//! - CinderellaMan/open-gpu-kernel-modules, branch 580-peer-vidmem-dmabuf (the branch VRAMShare's
//!   docs pin for driver 580):
//!   - `kernel-open/nvidia-drm/nvidia-drm-ioctl.h`: NVIDIA's DRM ioctl numbers and params structs,
//!     including `DRM_NVIDIA_GEM_EXPORT_DMABUF_MEMORY` (0x0d) and
//!     `DRM_NVIDIA_GEM_EXPORT_NVKMS_MEMORY` (0x09) and the two params structs of the same shape
//!     below (`{handle, pad, nvkms_params_ptr, nvkms_params_size}`);
//!   - `src/nvidia-modeset/kapi/interface/nvkms-kapi-private.h`:
//!     `NvKmsKapiPrivExportMemoryParams` (the params blob: one int field);
//!   - `kernel-open/nvidia-drm/nvidia-drm-gem-dma-buf.c`:
//!     `nv_drm_gem_export_dmabuf_memory_ioctl`, the 0x0d handler (rejects a non-zero pad, looks the
//!     handle up as a DMA-BUF GEM object of this drm file, passes the params blob to
//!     `nvKms->exportMemory` by pointer and size);
//!   - `kernel-open/nvidia-drm/nvidia-drm-drv.c`: both NVIDIA ioctls are DRM_RENDER_ALLOW (they
//!     work on a render node, not only on a card node with DRM master);
//!   - the PRIME/GEM ioctls are Linux kernel UAPI (`include/uapi/drm/drm.h`); the probe header
//!     checked their values also against `/usr/include/drm/drm.h`.
//!
//! The 0x09 ioctl and the same-shaped params struct it shares with 0x0d are recorded on the
//! evidence of docs/pascal-peer-dma-probe.md section 9 (E1: the patched module's self-import is
//! refused by 0x0d because the same-device PRIME import keeps the NVKMS GEM type, which only 0x09
//! accepts, and 0x09 calls the same `nvKms->exportMemory`); the probe itself never calls 0x09, so
//! the probe header records 0x0d only. The two structs below are one type here
//! (`DrmNvidiaGemExportMemoryParams`) because the two kernel structs have the same fields.

/// The ioctl number `_IOWR('d', 0x2e, struct drm_prime_handle)` (12 bytes): a dma-buf fd becomes a
/// GEM handle of this drm file. Linux drm.h.
pub const DRM_IOCTL_PRIME_FD_TO_HANDLE: libc::c_ulong = 0xC00C642E;

/// The ioctl number `_IOW('d', 0x09, struct drm_gem_close)` (8 bytes): a GEM handle of this drm
/// file is dropped. Linux drm.h; 0x09 is a generic DRM command, not NVIDIA's block.
pub const DRM_IOCTL_GEM_CLOSE: libc::c_ulong = 0x40086409;

/// The ioctl number `_IOWR('d', 0x40 + 0x0d, struct drm_nvidia_gem_export_dmabuf_memory_params)`
/// (24 bytes): the RM memory object behind a DMA-BUF GEM handle goes behind an `/dev/nvidiactl`
/// fd. NVIDIA's block starts at DRM_COMMAND_BASE (0x40).
pub const DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY: libc::c_ulong = 0xC018644D;

/// The ioctl number `_IOWR('d', 0x40 + 0x09, struct drm_nvidia_gem_export_nvkms_memory_params)`
/// (24 bytes, the same shape as 0x0d's): the same export of the RM memory object behind a GEM
/// handle, accepting the NVKMS GEM type that 0x0d refuses (the self-import wrap, docs
/// pascal-peer-dma-probe.md section 9, E1).
pub const DRM_IOCTL_NVIDIA_GEM_EXPORT_NVKMS_MEMORY: libc::c_ulong = 0xC0186449;

/// `struct drm_prime_handle` of Linux's drm.h. Field order matters, the ioctl numbers are computed
/// from this size: on the way in `fd` is the caller's dma-buf fd (flags unused), on the way out
/// `handle` is this drm file's GEM handle for it.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DrmPrimeHandle {
    pub handle: u32,
    pub flags: u32,
    pub fd: i32,
}

/// `struct drm_gem_close` of Linux's drm.h.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DrmGemClose {
    pub handle: u32,
    pub pad: u32,
}

/// `struct drm_nvidia_gem_export_dmabuf_memory_params` of nvidia-drm-ioctl.h (and the
/// same-shaped `struct drm_nvidia_gem_export_nvkms_memory_params`; one Rust type for both, see the
/// module comment). `handle` is the GEM handle that PRIME_FD_TO_HANDLE made; on 580 the 0x0d
/// handler requires `pad` to be 0; the params blob is passed to NVKMS by pointer and size.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DrmNvidiaGemExportMemoryParams {
    pub handle: u32,
    pub pad: u32,
    pub nvkms_params_ptr: u64,
    pub nvkms_params_size: u64,
}

/// `NvKmsKapiPrivExportMemoryParams` of nvkms-kapi-private.h: the whole params blob is one int.
/// Into it goes an fd the caller holds on /dev/nvidiactl; NVKMS puts the RM memory object behind
/// the GEM object into that fd's client, so that the same fd can then be imported by CUDA as
/// `CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvkmsPrivExportMemoryParams {
    pub mem_fd: i32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `_IOC` encoding of Linux's asm-generic/ioctl.h as x86-64 lays it out: direction in the
    /// top two bits (`_IOC_WRITE=1`, `_IOC_READ=2`, so `_IOWR` is 3), the size in 14 bits at 16,
    /// the type at 8, the number at 0. `_IOWR(ty, nr, s)` = `_IOC(3, ty, nr, size_of(s))`,
    /// `_IOW(ty, nr, s)` = `_IOC(1, ...)`.
    fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> u32 {
        (dir << 30) | ((size as u32 & 0x3fff) << 16) | ((ty as u32) << 8) | nr as u32
    }
    fn iowr(ty: u8, nr: u8, size: usize) -> u32 {
        ioc(1 | 2, ty, nr, size)
    }
    fn iow(ty: u8, nr: u8, size: usize) -> u32 {
        ioc(1, ty, nr, size)
    }

    /// The encodings equal the values the C header computes, which were recorded from the probe's
    /// own `peer-dma-probe-nvdecls.h` compiled on this machine (2026-12-05; see the module
    /// comment): 0xC00C642E, 0x40086409, 0xC018644D, and 0xC0186449 for the 0x09 wrap computed
    /// with the same 24-byte params struct. The DRM type is 'd' = 0x64.
    #[test]
    fn ioctl_encodings_match_the_probe_header() {
        const D: u8 = b'd';
        assert_eq!(
            iowr(D, 0x2e, size_of::<DrmPrimeHandle>()) as libc::c_ulong,
            DRM_IOCTL_PRIME_FD_TO_HANDLE
        );
        assert_eq!(DRM_IOCTL_PRIME_FD_TO_HANDLE, 0xC00C642E);
        assert_eq!(
            iow(D, 0x09, size_of::<DrmGemClose>()) as libc::c_ulong,
            DRM_IOCTL_GEM_CLOSE
        );
        assert_eq!(DRM_IOCTL_GEM_CLOSE, 0x40086409);
        assert_eq!(
            iowr(D, 0x40 + 0x0d, size_of::<DrmNvidiaGemExportMemoryParams>()) as libc::c_ulong,
            DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY
        );
        assert_eq!(DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY, 0xC018644D);
        assert_eq!(
            iowr(D, 0x40 + 0x09, size_of::<DrmNvidiaGemExportMemoryParams>()) as libc::c_ulong,
            DRM_IOCTL_NVIDIA_GEM_EXPORT_NVKMS_MEMORY
        );
        assert_eq!(DRM_IOCTL_NVIDIA_GEM_EXPORT_NVKMS_MEMORY, 0xC0186449);
    }

    /// The params struct sizes the ioctl numbers are computed from: the probe's
    /// `struct pdp_drm_prime_handle` is 12 bytes, its `struct pdp_drm_gem_close` 8, its
    /// `struct pdp_drm_nvidia_gem_export_dmabuf_memory_params` 24, its one-int NVKMS blob 4.
    #[test]
    fn struct_sizes_match_the_probe_header() {
        assert_eq!(size_of::<DrmPrimeHandle>(), 12);
        assert_eq!(size_of::<DrmGemClose>(), 8);
        assert_eq!(size_of::<DrmNvidiaGemExportMemoryParams>(), 24);
        assert_eq!(size_of::<NvkmsPrivExportMemoryParams>(), 4);
    }
}
