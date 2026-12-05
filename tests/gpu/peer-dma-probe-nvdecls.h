/* Declarations of the DRM ioctls that the peer-DMA probe (peer-dma-probe.c) needs to turn a
 * dma-buf of one GPU's video memory into a CUDA device pointer on another GPU.
 *
 * This project's own text, under NVIDIA's (and Linux's) names only, like
 * crates/vf-fwdgen/bf16tc/decls.h: every name, type and value here was checked today against
 * the sources it names, and no text of those sources is copied. The probe never reads NVIDIA's
 * kernel headers: none of them is a userspace header on this system.
 *
 * Sources checked (Cinderella-Man/open-gpu-kernel-modules, branch 580-peer-vidmem-dmabuf,
 * the branch VRAMShare's docs pin for driver 580):
 *   kernel-open/nvidia-drm/nvidia-drm-ioctl.h   NVIDIA's DRM ioctl numbers and params structs
 *   src/nvidia-modeset/kapi/interface/nvkms-kapi-private.h
 *                                   struct NvKmsKapiPrivExportMemoryParams (one int field)
 *   kernel-open/nvidia-drm/nvidia-drm-gem-dma-buf.c
 *                                   nv_drm_gem_export_dmabuf_memory_ioctl: the handler rejects a
 *                                   non-zero pad field, looks the handle up as a DMA-BUF GEM
 *                                   object of this drm file, and passes the params blob to NVKMS
 *                                   (nvKms->exportMemory) by pointer and size.
 *   kernel-open/nvidia-drm/nvidia-drm-drv.c     the ioctl table: both ioctls below are
 *                                   DRM_RENDER_ALLOW (they work on a render node, not only on a
 *                                   card node with DRM master).
 * The two PRIME/GEM ioctls are Linux kernel UAPI (include/uapi/drm/drm.h); their values were
 * also checked against /usr/include/drm/drm.h of this machine.
 */
#ifndef PDP_NVDECLS_H
#define PDP_NVDECLS_H

#include <sys/ioctl.h>
#include <stdint.h>

/* ---- Linux DRM UAPI (drm.h): dma-buf fd <-> GEM handle, and GEM handle teardown ---------- */

/* struct drm_prime_handle of Linux's drm.h: field order matters, the ioctl numbers it below.
 * The probe uses FD_TO_HANDLE, where flags is unused and fd is the caller's dma-buf fd on the
 * way in and handle comes back as this drm file's GEM handle for that dma-buf. */
struct pdp_drm_prime_handle {
    uint32_t handle;
    uint32_t flags;
    int32_t fd;
};

/* struct drm_gem_close of Linux's drm.h. */
struct pdp_drm_gem_close {
    uint32_t handle;
    uint32_t pad;
};

/* Standard DRM ioctls, both take the DRM type 'd'. 0x2e is DRM_PRIME_FD_TO_HANDLE, 0x09 is
 * DRM_GEM_CLOSE (these low numbers are the generic DRM commands, not NVIDIA's block, which
 * starts at 0x40). */
#define PDP_DRM_IOCTL_PRIME_FD_TO_HANDLE _IOWR('d', 0x2e, struct pdp_drm_prime_handle)
#define PDP_DRM_IOCTL_GEM_CLOSE _IOW('d', 0x09, struct pdp_drm_gem_close)

/* ---- NVIDIA's nvidia-drm ioctl 0x4d: GEM_EXPORT_DMABUF_MEMORY ----------------------------- */

/* struct drm_nvidia_gem_export_dmabuf_memory_params of nvidia-drm-ioctl.h. handle is the GEM
 * handle that PRIME_FD_TO_HANDLE made; the params blob is passed to NVKMS by pointer and size
 * (on 580 the handler requires pad to be 0). */
struct pdp_drm_nvidia_gem_export_dmabuf_memory_params {
    uint32_t handle;
    uint32_t pad;
    uint64_t nvkms_params_ptr;
    uint64_t nvkms_params_size;
};

/* DRM_COMMAND_BASE (0x40) + DRM_NVIDIA_GEM_EXPORT_DMABUF_MEMORY (0x0d), type 'd', read-write. */
#define PDP_DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY \
    _IOWR('d', 0x40 + 0x0d, struct pdp_drm_nvidia_gem_export_dmabuf_memory_params)

/* struct NvKmsKapiPrivExportMemoryParams of nvkms-kapi-private.h: the whole params blob is one
 * int. In it goes an fd the caller holds on /dev/nvidiactl; NVKMS puts the RM memory object
 * behind the GEM object into that fd's client, so that the same fd can then be imported by
 * CUDA as CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD. */
struct pdp_nvkms_priv_export_memory_params {
    int mem_fd;
};

#endif /* PDP_NVDECLS_H */
