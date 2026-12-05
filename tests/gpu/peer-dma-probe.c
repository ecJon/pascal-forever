/* Phase 0 mechanism probe: direct VRAM-to-VRAM DMA between two GPUs of this machine through a
 * dma-buf (VRAMShare's mechanism), with the stock driver and the stock CUDA 12.9.2 toolkit, and
 * nothing of the vf layer involved.
 *
 * The mechanism, as read from Cinderella-Man/nccl-vramshare (branch 2.32.7-vramshare),
 * src/transport/vramshare.cc, vramshareCudaImport (lines 553-604) and allocExportable
 * (lines 374-408), with tools/p2p_dmabuf.cpp of Cinderella-Man/vramshare as the standalone
 * witness of the Vulkan half:
 *
 *   export, on the exporter's side (Vulkan):
 *     vkCreateBuffer with VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT declared on the buffer,
 *     vkGetBufferMemoryRequirements, a memory type that is DEVICE_LOCAL and not HOST_VISIBLE,
 *     vkAllocateMemory with VkExportMemoryAllocateInfo(DMA_BUF) chained, vkBindBufferMemory,
 *     vkGetMemoryFdKHR -> the dma-buf fd.
 *
 *   import, on the importer's side (the order of vramshare.cc lines 555-589; every ioctl runs on
 *   the importer's render node, none on /dev/nvidiactl):
 *     1. open the importer GPU's DRM render node (found by its PCI bus id, vramshare.cc 515-541);
 *     2. DRM_IOCTL_PRIME_FD_TO_HANDLE on that node with the dma-buf fd -> a GEM handle there;
 *     3. open /dev/nvidiactl;
 *     4. DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY on the same render node, with the GEM handle
 *        and a one-int params blob holding the /dev/nvidiactl fd: NVKMS puts the RM memory object
 *        behind the import into that fd (vramshare.cc 489-491: "nvidia-drm's own
 *        DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY puts the RM object behind that import into an
 *        empty /dev/nvidiactl fd"; the kernel side is nv_drm_gem_export_dmabuf_memory_ioctl of
 *        nvidia-drm-gem-dma-buf.c, which passes the blob to nvKms->exportMemory by pointer);
 *     5. lseek(dma-buf, 0, SEEK_END): the import takes the object's exact size (vramshare.cc
 *        577-583);
 *     6. cuImportExternalMemory of that same /dev/nvidiactl fd as
 *        CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD (CUDA owns the fd from here);
 *     7. cuExternalMemoryGetMappedBuffer -> a plain device pointer aliasing the exporter's VRAM.
 *
 * The kernel side needs nvidia-drm with peer_vidmem_dmabuf=1 (the patch of branch
 * 580-peer-vidmem-dmabuf); without it the probe refuses at the prerequisite check. That check
 * names the patched module by the parameter file's existence, since the stock module has no
 * such parameter: present and enabled passes, and present but root-only (mode 0400, content
 * unreadable to this user) passes too, enablement being verified with root at install
 * (docs/pascal-peer-dma-probe.md step 3.8). Nothing here enables CUDA peer access: this is a
 * dma-buf alias, not CUDA P2P.
 *
 * The exporter never imports its own dma-buf back onto its own GPU: the patched module refuses
 * that re-import (`NVIDIA_GEM_EXPORT_DMABUF_MEMORY: Invalid argument`, both directions, evidenced
 * on this machine 2026-12-05), and VRAMShare never does it either. Its tool fills and checks the
 * exported buffer through the exporter's own native Vulkan buffer (tools/p2p_dmabuf.cpp: "A fills
 * its exported buffer", "checked on A"), and the NCCL fork's pair check likewise has "the
 * receiving card copy its own memory out and compare every word" (docs/nccl-reference.md). The
 * probe therefore does what the reference does:
 *
 *   export (Vulkan, on the exporter);
 *   the exporter fills the window with a native Vulkan staging copy (vkCmdCopyBuffer from a
 *   HOST_VISIBLE staging buffer, p2p_dmabuf.cpp upload) and reads it back the same way (check);
 *   the importer imports the dma-buf as a CUDA pointer (the sequence above) and reads the whole
 *   window through that alias, every word compared (the cross read);
 *   the importer writes a second pattern through the alias — cuMemsetD32, since SM stores through
 *   this peer mapping land only the first 16 MiB of a larger fill (evidenced 2026-12-05; the
 *   reference and the fork move bulk data by copy engine instead) — and the words are verified by
 *   a PCIe read-back through the same alias, every word compared (the cross write).
 *
 * Then it times the host-staged baseline (cuMemcpyPeerAsync, peer access off) against the two
 * crossings of the alias (the importer's kernels read and write the window across BAR1), in
 * both directions, at 16 MiB and 4 B, and escalates the window size against the 256 MiB BAR1.
 *
 * Exit codes: 0 every check passed, 1 a verification failed, 2 a prerequisite is missing.
 * Build and run: tests/gpu/peer-dma-probe.sh (it compiles the kernels of the #if below with the
 * toolkit's nvcc and the rest with gcc, embeds the fatbin, generates the NVIDIA Vulkan ICD json
 * of this machine and runs the binary).
 */
#if defined(__CUDACC__)

/* The device pass: only the kernels. The whole host part below is excluded, so the same file is
 * also valid C17 for the host compiler, which never sees this block. */

extern "C" __global__ void pdp_fill_kernel(unsigned int *dst, unsigned long long n,
                                           unsigned int seed) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = ((unsigned int)i ^ seed) * 2654435761u + seed; /* elementwise xor + add */
}

extern "C" __global__ void pdp_copy_kernel(unsigned int *dst, const unsigned int *src,
                                           unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

#else /* the host part, C17 */

/* The POSIX interfaces the probe uses (realpath and PATH_MAX are XSI, clock_gettime and
 * O_CLOEXEC base POSIX) under the strict C dialect. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include <cuda.h>
#include <vulkan/vulkan.h>

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "peer-dma-probe-nvdecls.h"

#ifndef PEER_DMA_DOC
#define PEER_DMA_DOC "docs/pascal-peer-dma-probe.md"
#endif

/* The device code, as bytes. tests/gpu/peer-dma-probe.sh compiles the #if block above with the
 * toolkit's nvcc and generates this header; without it the file compiles but refuses to run. */
#ifdef PEER_DMA_HAVE_FATBIN
#include "pdp_kernels_fatbin.h"
#else
static const unsigned char pdp_kernels_fatbin[] = {0};
static const unsigned int pdp_kernels_fatbin_len = 1;
#endif

/* ---- output, in the tests/gpu house style ------------------------------------------------ */

static int pdp_failures = 0;

static void pdp_say(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    putchar('\n');
    va_end(ap);
    fflush(stdout);
}

static void pdp_step(const char *fmt, ...) {
    va_list ap;
    fputs("step  ", stdout);
    va_start(ap, fmt);
    vprintf(fmt, ap);
    putchar('\n');
    va_end(ap);
    fflush(stdout);
}

static void pdp_pass(const char *fmt, ...) {
    va_list ap;
    fputs("PASS  ", stdout);
    va_start(ap, fmt);
    vprintf(fmt, ap);
    putchar('\n');
    va_end(ap);
    fflush(stdout);
}

static void pdp_fail(const char *fmt, ...) {
    va_list ap;
    fputs("FAIL  ", stdout);
    va_start(ap, fmt);
    vprintf(fmt, ap);
    putchar('\n');
    va_end(ap);
    fflush(stdout);
    pdp_failures++;
}

static void pdp_prereq_ok(const char *fmt, ...) {
    va_list ap;
    fputs("check  ", stdout);
    va_start(ap, fmt);
    vprintf(fmt, ap);
    putchar('\n');
    va_end(ap);
    fflush(stdout);
}

static void pdp_prereq_missing(const char *fmt, ...) {
    va_list ap;
    fputs("MISSING  ", stdout);
    va_start(ap, fmt);
    vprintf(fmt, ap);
    putchar('\n');
    va_end(ap);
    fflush(stdout);
    printf("peer-dma-probe: a hard prerequisite is absent; how to provide it is in %s (exit 2)\n",
           PEER_DMA_DOC);
    exit(2);
}

static void pdp_exit_code(void) {
    if (pdp_failures) {
        printf("FAIL  peer-dma-probe: %d check(s) failed\n", pdp_failures);
        exit(1);
    }
    printf("PASS  peer-dma-probe: every check passed\n");
    exit(0);
}

/* ---- the pattern: the same formula on the device (pdp_fill_kernel) and here -------------- */

static uint32_t pdp_word(uint64_t i, uint32_t seed) {
    return ((uint32_t)i ^ seed) * 2654435761u + seed;
}

/* ---- dynamic libraries -------------------------------------------------------------------- */

static void *pdp_libcuda, *pdp_libvulkan;

static void pdp_sym(void *lib, const char *name, void **out) {
    void *p = dlsym(lib, name);
    if (!p) pdp_prereq_missing("the symbol %s is in the loaded libraries (%s)", name, dlerror());
    *out = p;
}

#define PDP_CU_DECL(ret, name, params) static ret (*p_##name) params;

PDP_CU_DECL(CUresult, cuInit, (unsigned int))
PDP_CU_DECL(CUresult, cuDriverGetVersion, (int *))
PDP_CU_DECL(CUresult, cuGetErrorName, (CUresult, const char **))
PDP_CU_DECL(CUresult, cuDeviceGetCount, (int *))
PDP_CU_DECL(CUresult, cuDeviceGet, (CUdevice *, int))
PDP_CU_DECL(CUresult, cuDeviceGetName, (char *, int, CUdevice))
PDP_CU_DECL(CUresult, cuDeviceGetAttribute, (int *, CUdevice_attribute, CUdevice))
PDP_CU_DECL(CUresult, cuDeviceGetPCIBusId, (char *, int, CUdevice))
PDP_CU_DECL(CUresult, cuDeviceGetUuid, (CUuuid *, CUdevice))
PDP_CU_DECL(CUresult, cuDeviceCanAccessPeer, (int *, CUdevice, CUdevice))
PDP_CU_DECL(CUresult, cuDevicePrimaryCtxRetain, (CUcontext *, CUdevice))
PDP_CU_DECL(CUresult, cuDevicePrimaryCtxRelease, (CUdevice))
PDP_CU_DECL(CUresult, cuCtxSetCurrent, (CUcontext))
PDP_CU_DECL(CUresult, cuCtxSynchronize, (void))
PDP_CU_DECL(CUresult, cuMemAlloc, (CUdeviceptr *, size_t))
PDP_CU_DECL(CUresult, cuMemFree, (CUdeviceptr))
PDP_CU_DECL(CUresult, cuMemsetD32, (CUdeviceptr, unsigned int, size_t))
PDP_CU_DECL(CUresult, cuMemcpyDtoH, (void *, CUdeviceptr, size_t))
PDP_CU_DECL(CUresult, cuMemcpyHtoD, (CUdeviceptr, const void *, size_t))
PDP_CU_DECL(CUresult, cuMemcpyPeerAsync,
            (CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t, CUstream))
PDP_CU_DECL(CUresult, cuStreamCreate, (CUstream *, unsigned int))
PDP_CU_DECL(CUresult, cuStreamSynchronize, (CUstream))
PDP_CU_DECL(CUresult, cuStreamDestroy, (CUstream))
PDP_CU_DECL(CUresult, cuEventCreate, (CUevent *, unsigned int))
PDP_CU_DECL(CUresult, cuEventRecord, (CUevent, CUstream))
PDP_CU_DECL(CUresult, cuEventSynchronize, (CUevent))
PDP_CU_DECL(CUresult, cuEventElapsedTime, (float *, CUevent, CUevent))
PDP_CU_DECL(CUresult, cuEventDestroy, (CUevent))
PDP_CU_DECL(CUresult, cuModuleLoadData, (CUmodule *, const void *))
PDP_CU_DECL(CUresult, cuModuleGetFunction, (CUfunction *, CUmodule, const char *))
PDP_CU_DECL(CUresult, cuModuleUnload, (CUmodule))
PDP_CU_DECL(CUresult, cuLaunchKernel,
            (CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
             unsigned int, unsigned int, CUstream, void **, void **))
PDP_CU_DECL(CUresult, cuImportExternalMemory,
            (CUexternalMemory *, const CUDA_EXTERNAL_MEMORY_HANDLE_DESC *))
PDP_CU_DECL(CUresult, cuExternalMemoryGetMappedBuffer,
            (void **, CUexternalMemory, const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *))
PDP_CU_DECL(CUresult, cuDestroyExternalMemory, (CUexternalMemory))

/* The loader's own entry points. The one function of the extension pair,
 * vkGetMemoryFdKHR, comes through the device's proc addr, as extension functions should. */
static PFN_vkCreateInstance p_vkCreateInstance;
static PFN_vkDestroyInstance p_vkDestroyInstance;
static PFN_vkEnumeratePhysicalDevices p_vkEnumeratePhysicalDevices;
static PFN_vkGetPhysicalDeviceProperties2 p_vkGetPhysicalDeviceProperties2;
static PFN_vkGetPhysicalDeviceMemoryProperties p_vkGetPhysicalDeviceMemoryProperties;
static PFN_vkGetPhysicalDeviceQueueFamilyProperties p_vkGetPhysicalDeviceQueueFamilyProperties;
static PFN_vkEnumerateDeviceExtensionProperties p_vkEnumerateDeviceExtensionProperties;
static PFN_vkGetBufferMemoryRequirements p_vkGetBufferMemoryRequirements;
static PFN_vkCreateBuffer p_vkCreateBuffer;
static PFN_vkAllocateMemory p_vkAllocateMemory;
static PFN_vkBindBufferMemory p_vkBindBufferMemory;
static PFN_vkCreateDevice p_vkCreateDevice;
static PFN_vkDestroyDevice p_vkDestroyDevice;
static PFN_vkDestroyBuffer p_vkDestroyBuffer;
static PFN_vkFreeMemory p_vkFreeMemory;
static PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr;
static PFN_vkGetDeviceQueue p_vkGetDeviceQueue;
static PFN_vkCreateCommandPool p_vkCreateCommandPool;
static PFN_vkDestroyCommandPool p_vkDestroyCommandPool;
static PFN_vkAllocateCommandBuffers p_vkAllocateCommandBuffers;
static PFN_vkFreeCommandBuffers p_vkFreeCommandBuffers;
static PFN_vkBeginCommandBuffer p_vkBeginCommandBuffer;
static PFN_vkEndCommandBuffer p_vkEndCommandBuffer;
static PFN_vkCmdCopyBuffer p_vkCmdCopyBuffer;
static PFN_vkQueueSubmit p_vkQueueSubmit;
static PFN_vkCreateFence p_vkCreateFence;
static PFN_vkWaitForFences p_vkWaitForFences;
static PFN_vkDestroyFence p_vkDestroyFence;
static PFN_vkMapMemory p_vkMapMemory;
static PFN_vkUnmapMemory p_vkUnmapMemory;

static void pdp_load_libs(void) {
    const char *name = getenv("PDP_LIBCUDA");
    if (!name) name = "libcuda.so.1";
    pdp_libcuda = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    if (!pdp_libcuda) pdp_libcuda = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
    if (!pdp_libcuda)
        pdp_prereq_missing("the CUDA driver library loads (dlopen %s: %s)", name, dlerror());
    pdp_libvulkan = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!pdp_libvulkan)
        pdp_prereq_missing("the Vulkan loader loads (dlopen libvulkan.so.1: %s)", dlerror());

#define PDP_CU_LOAD(name) pdp_sym(pdp_libcuda, #name, (void **)&p_##name);
/* The UVA-era entry points are hidden behind _v2 names in the library: cuda.h defines
 * cuMemAlloc -> cuMemAlloc_v2 and so on for a compiled caller, and the unversioned legacy
 * entries that dlsym("cuMemAlloc") would find refuse primary contexts with
 * CUDA_ERROR_INVALID_CONTEXT (201). The probe dlsyms the _v2 names of the five functions the
 * header renames and that it uses (evidenced 2026-12-05: every cuMemAlloc/cuMemcpyDtoH of the
 * first runs failed with 201 through the legacy entries, while cuImportExternalMemory and the
 * kernels — names without a _v2 — worked in the same runs). */
#define PDP_CU_LOAD_V2(name) pdp_sym(pdp_libcuda, #name "_v2", (void **)&p_##name);
    PDP_CU_LOAD(cuInit)
    PDP_CU_LOAD(cuDriverGetVersion)
    PDP_CU_LOAD(cuGetErrorName)
    PDP_CU_LOAD(cuDeviceGetCount)
    PDP_CU_LOAD(cuDeviceGet)
    PDP_CU_LOAD(cuDeviceGetName)
    PDP_CU_LOAD(cuDeviceGetAttribute)
    PDP_CU_LOAD(cuDeviceGetPCIBusId)
    PDP_CU_LOAD(cuDeviceGetUuid)
    PDP_CU_LOAD(cuDeviceCanAccessPeer)
    PDP_CU_LOAD(cuDevicePrimaryCtxRetain)
    PDP_CU_LOAD(cuDevicePrimaryCtxRelease)
    PDP_CU_LOAD(cuCtxSetCurrent)
    PDP_CU_LOAD(cuCtxSynchronize)
    PDP_CU_LOAD_V2(cuMemAlloc)
    PDP_CU_LOAD_V2(cuMemFree)
    PDP_CU_LOAD_V2(cuMemsetD32)
    PDP_CU_LOAD_V2(cuMemcpyDtoH)
    PDP_CU_LOAD_V2(cuMemcpyHtoD)
    PDP_CU_LOAD(cuMemcpyPeerAsync)
    PDP_CU_LOAD(cuStreamCreate)
    PDP_CU_LOAD(cuStreamSynchronize)
    PDP_CU_LOAD(cuStreamDestroy)
    PDP_CU_LOAD(cuEventCreate)
    PDP_CU_LOAD(cuEventRecord)
    PDP_CU_LOAD(cuEventSynchronize)
    PDP_CU_LOAD(cuEventElapsedTime)
    PDP_CU_LOAD(cuEventDestroy)
    PDP_CU_LOAD(cuModuleLoadData)
    PDP_CU_LOAD(cuModuleGetFunction)
    PDP_CU_LOAD(cuModuleUnload)
    PDP_CU_LOAD(cuLaunchKernel)
    PDP_CU_LOAD(cuImportExternalMemory)
    PDP_CU_LOAD(cuExternalMemoryGetMappedBuffer)
    PDP_CU_LOAD(cuDestroyExternalMemory)
#undef PDP_CU_LOAD_V2
#undef PDP_CU_LOAD

#define PDP_VK_LOAD(name) pdp_sym(pdp_libvulkan, #name, (void **)&p_##name);
    PDP_VK_LOAD(vkCreateInstance)
    PDP_VK_LOAD(vkDestroyInstance)
    PDP_VK_LOAD(vkEnumeratePhysicalDevices)
    PDP_VK_LOAD(vkGetPhysicalDeviceProperties2)
    PDP_VK_LOAD(vkGetPhysicalDeviceMemoryProperties)
    PDP_VK_LOAD(vkGetPhysicalDeviceQueueFamilyProperties)
    PDP_VK_LOAD(vkEnumerateDeviceExtensionProperties)
    PDP_VK_LOAD(vkGetBufferMemoryRequirements)
    PDP_VK_LOAD(vkCreateBuffer)
    PDP_VK_LOAD(vkAllocateMemory)
    PDP_VK_LOAD(vkBindBufferMemory)
    PDP_VK_LOAD(vkCreateDevice)
    PDP_VK_LOAD(vkDestroyDevice)
    PDP_VK_LOAD(vkDestroyBuffer)
    PDP_VK_LOAD(vkFreeMemory)
    PDP_VK_LOAD(vkGetDeviceProcAddr)
    PDP_VK_LOAD(vkGetDeviceQueue)
    PDP_VK_LOAD(vkCreateCommandPool)
    PDP_VK_LOAD(vkDestroyCommandPool)
    PDP_VK_LOAD(vkAllocateCommandBuffers)
    PDP_VK_LOAD(vkFreeCommandBuffers)
    PDP_VK_LOAD(vkBeginCommandBuffer)
    PDP_VK_LOAD(vkEndCommandBuffer)
    PDP_VK_LOAD(vkCmdCopyBuffer)
    PDP_VK_LOAD(vkQueueSubmit)
    PDP_VK_LOAD(vkCreateFence)
    PDP_VK_LOAD(vkWaitForFences)
    PDP_VK_LOAD(vkDestroyFence)
    PDP_VK_LOAD(vkMapMemory)
    PDP_VK_LOAD(vkUnmapMemory)
#undef PDP_VK_LOAD
}

/* ---- errors ------------------------------------------------------------------------------- */

static const char *pdp_cu_name(CUresult rc) {
    const char *e = "unknown";
    p_cuGetErrorName(rc, &e);
    return e;
}

#define PDP_CU(call)                                                                    \
    do {                                                                                \
        CUresult rc_ = (call);                                                          \
        if (rc_ != CUDA_SUCCESS) {                                                      \
            fprintf(stderr, "peer-dma-probe: %s: %s (%d) at %s:%d\n", #call,            \
                    pdp_cu_name(rc_), (int)rc_, __FILE__, __LINE__);                    \
            exit(1);                                                                    \
        }                                                                               \
    } while (0)

/* Every step prints its own result line, so a failure localizes to the exact call. */
static int pdp_cu_check(CUresult rc, const char *fmt, ...) {
    char what[192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(what, sizeof what, fmt, ap);
    va_end(ap);
    if (rc == CUDA_SUCCESS) {
        pdp_step("%s: ok", what);
        return 0;
    }
    pdp_step("%s: FAILED: %s (%d)", what, pdp_cu_name(rc), (int)rc);
    return -1;
}

static int pdp_vk_check(VkResult r, const char *fmt, ...) {
    char what[192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(what, sizeof what, fmt, ap);
    va_end(ap);
    if (r == VK_SUCCESS) {
        pdp_step("%s: ok", what);
        return 0;
    }
    pdp_step("%s: FAILED: VkResult %d", what, (int)r);
    return -1;
}

static void pdp_prereq_cu(const char *what, CUresult rc) {
    if (rc == CUDA_SUCCESS) return;
    pdp_prereq_missing("%s: %s (%d)", what, pdp_cu_name(rc), (int)rc);
}

/* ---- one CUDA device of this machine ------------------------------------------------------- */

struct pdp_gpu {
    CUdevice dev;
    CUcontext ctx;
    int cc_major, cc_minor;
    char bus[32];          /* "0000:05:00.0" */
    char label;            /* 'A' or 'B' */
    CUuuid uuid;
    char name[128];
    char render_path[272]; /* "/dev/dri/renderD129" */
    int render_fd;
    CUstream stream;
    CUevent ev_start, ev_end;
    CUmodule mod;          /* the device code, loaded into THIS context */
    CUfunction fn_fill, fn_copy; /* the kernels of THIS context's module */
};

static struct pdp_gpu pdp_g[2]; /* [0] is the sm_61 card, [1] the other one */
static VkInstance pdp_vk_inst;

/* ---- the import: a dma-buf of one GPU, as a CUDA pointer in another GPU's context ---------- */

struct pdp_cuda_alias {
    void *ptr;
    CUexternalMemory ext;
    uint32_t gem; /* the GEM handle on this GPU's render node, closed at release */
};

/* The exact userspace sequence of vramshare.cc vramshareCudaImport (lines 553-604); every step
 * prints its own line. `bytes` are mapped at offset 0; the whole object is imported. cuImport
 * ExternalMemory imports into the CURRENT context, so the import is made in g's own context
 * first: the alias must live where it will be read. On failure nothing is left behind except the
 * caller's dma-buf fd. */
static int pdp_import_as_cuda(struct pdp_gpu *g, int dmabuf_fd, size_t bytes,
                              struct pdp_cuda_alias *out) {
    memset(out, 0, sizeof *out);
    p_cuCtxSetCurrent(g->ctx);
    if (g->render_fd < 0) {
        pdp_fail("import on %s: no DRM render node was opened for this GPU", g->bus);
        return -1;
    }
    /* 1. + 2. the dma-buf becomes a GEM handle of this drm file (vramshare.cc 560-565). */
    struct pdp_drm_prime_handle ph = {0, 0, 0};
    ph.fd = dmabuf_fd;
    if (ioctl(g->render_fd, PDP_DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph) < 0) {
        pdp_step("import on %s: PRIME_FD_TO_HANDLE: FAILED: %s (VRAMShare's nvidia_drm with "
                 "peer_vidmem_dmabuf=1 loaded?)",
                 g->bus, strerror(errno));
        return -1;
    }
    pdp_step("import on %s: PRIME_FD_TO_HANDLE ok (GEM handle %u)", g->bus, ph.handle);
    out->gem = ph.handle;
    /* 3. + 4. the RM object goes behind an /dev/nvidiactl fd (vramshare.cc 566-576). */
    int xfd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    if (xfd < 0) {
        pdp_step("import on %s: open /dev/nvidiactl: FAILED: %s", g->bus, strerror(errno));
        goto fail;
    }
    pdp_step("import on %s: /dev/nvidiactl open as fd %d", g->bus, xfd);
    {
        struct pdp_nvkms_priv_export_memory_params kp;
        struct pdp_drm_nvidia_gem_export_dmabuf_memory_params ep;
        kp.mem_fd = xfd;
        memset(&ep, 0, sizeof ep);
        ep.handle = ph.handle;
        ep.pad = 0;
        ep.nvkms_params_ptr = (uint64_t)(uintptr_t)&kp;
        ep.nvkms_params_size = (uint64_t)sizeof kp;
        if (ioctl(g->render_fd, PDP_DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY, &ep) < 0) {
            pdp_step("import on %s: NVIDIA_GEM_EXPORT_DMABUF_MEMORY: FAILED: %s", g->bus,
                     strerror(errno));
            close(xfd);
            goto fail;
        }
    }
    pdp_step("import on %s: NVIDIA_GEM_EXPORT_DMABUF_MEMORY ok (the RM object is behind fd %d)",
             g->bus, xfd);
    /* 5. the import takes the object's exact size (vramshare.cc 577-583). */
    off_t whole = lseek(dmabuf_fd, 0, SEEK_END);
    (void)lseek(dmabuf_fd, 0, SEEK_SET);
    if (whole < 0) {
        pdp_step("import on %s: lseek the dma-buf to its end: FAILED: %s", g->bus, strerror(errno));
        close(xfd);
        goto fail;
    }
    size_t import_size = (size_t)whole >= bytes ? (size_t)whole : bytes;
    pdp_step("import on %s: the dma-buf holds %llu bytes; importing that, mapping %llu",
             g->bus, (unsigned long long)import_size, (unsigned long long)bytes);
    /* 6. CUDA imports the same /dev/nvidiactl fd as an opaque fd (vramshare.cc 579-584). */
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC hd;
    memset(&hd, 0, sizeof hd);
    hd.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    hd.handle.fd = xfd;
    hd.size = import_size;
    if (pdp_cu_check(p_cuImportExternalMemory(&out->ext, &hd),
                     "import on %s: cuImportExternalMemory(OPAQUE_FD)", g->bus)) {
        close(xfd);
        goto fail;
    }
    pdp_step("import on %s: CUDA owns fd %d from here", g->bus, xfd);
    /* 7. the alias (vramshare.cc 586-589). */
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd;
    memset(&bd, 0, sizeof bd);
    bd.size = bytes;
    if (pdp_cu_check(p_cuExternalMemoryGetMappedBuffer(&out->ptr, out->ext, &bd),
                     "import on %s: cuExternalMemoryGetMappedBuffer", g->bus)) {
        p_cuDestroyExternalMemory(out->ext);
        out->ext = NULL;
        goto fail;
    }
    pdp_step("import on %s: alias device pointer %p (%llu bytes)", g->bus, out->ptr,
             (unsigned long long)bytes);
    return 0;
fail:
    if (out->gem && g->render_fd >= 0) {
        struct pdp_drm_gem_close gc = {0, 0};
        gc.handle = out->gem;
        ioctl(g->render_fd, PDP_DRM_IOCTL_GEM_CLOSE, &gc);
        out->gem = 0;
    }
    return -1;
}

/* vramshare.cc vramshareCudaRelease (lines 606-614): the mapped buffer first, then the external
 * memory, then the GEM handle. */
static void pdp_release_alias(struct pdp_gpu *g, struct pdp_cuda_alias *a) {
    if (a->ptr) {
        p_cuCtxSetCurrent(g->ctx);
        p_cuMemFree((CUdeviceptr)(uintptr_t)a->ptr);
        a->ptr = NULL;
    }
    if (a->ext) {
        p_cuDestroyExternalMemory(a->ext);
        a->ext = NULL;
    }
    if (a->gem && g->render_fd >= 0) {
        struct pdp_drm_gem_close gc = {0, 0};
        gc.handle = a->gem;
        ioctl(g->render_fd, PDP_DRM_IOCTL_GEM_CLOSE, &gc);
        a->gem = 0;
    }
}

/* ---- the export: Vulkan memory of the exporter, as a dma-buf fd ---------------------------- */

struct pdp_vk_window {
    VkPhysicalDevice pd;
    VkDevice dev;
    VkQueue q;          /* the queue the native fill and read-back copies are submitted to */
    uint32_t qf;        /* its family, picked in pdp_export_device */
    VkCommandPool pool; /* the one-time command buffers of those copies come from here */
    VkBuffer buf;
    VkDeviceMemory mem;
    uint32_t mem_type;
    int fd; /* the dma-buf fd, the export's whole point */
};

struct pdp_window {
    struct pdp_vk_window vk;
    struct pdp_cuda_alias imp_alias; /* the window in the importer's CUDA context */
    size_t bytes;
};

/* Vulkan's physical device for the CUDA device `g`, by device UUID (vramshare.cc 247-251). */
static int pdp_vk_find_pd(const struct pdp_gpu *g, VkPhysicalDevice *out_pd) {
    uint32_t n = 0;
    if (p_vkEnumeratePhysicalDevices(pdp_vk_inst, &n, NULL) != VK_SUCCESS) {
        pdp_step("Vulkan: vkEnumeratePhysicalDevices: FAILED");
        return -1;
    }
    VkPhysicalDevice *all = malloc((size_t)n * sizeof *all);
    if (!all) return -1;
    int rc = -1;
    if (p_vkEnumeratePhysicalDevices(pdp_vk_inst, &n, all) == VK_SUCCESS) {
        for (uint32_t i = 0; i < n; i++) {
            VkPhysicalDeviceIDProperties id = {0};
            id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2 p2 = {0};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &id;
            p_vkGetPhysicalDeviceProperties2(all[i], &p2);
            if (memcmp(id.deviceUUID, g->uuid.bytes, 16) == 0) {
                *out_pd = all[i];
                rc = 0;
                break;
            }
        }
    }
    free(all);
    if (rc != 0)
        pdp_step("Vulkan: no device with the UUID of CUDA device %s (%s): FAILED", g->bus,
                 g->name);
    return rc;
}

/* A Vulkan device of the exporter with the two external-memory extensions. Nothing is submitted
 * on it: the queue only fills the one queue create info that vkCreateDevice requires. */
static int pdp_export_device(const struct pdp_gpu *exp_g, struct pdp_vk_window *w) {
    uint32_t nq = 0;
    p_vkGetPhysicalDeviceQueueFamilyProperties(w->pd, &nq, NULL);
    VkQueueFamilyProperties *qf = malloc((size_t)nq * sizeof *qf);
    if (!qf) return -1;
    p_vkGetPhysicalDeviceQueueFamilyProperties(w->pd, &nq, qf);
    uint32_t pick = 0;
    int have = 0;
    for (uint32_t i = 0; i < nq; i++)
        if (qf[i].queueCount &&
            (qf[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT))) {
            pick = i;
            have = 1;
            break;
        }
    if (!have)
        for (uint32_t i = 0; i < nq; i++)
            if (qf[i].queueCount) {
                pick = i;
                have = 1;
                break;
            }
    free(qf);
    if (!have) {
        pdp_step("export on %s: no Vulkan queue family: FAILED", exp_g->bus);
        return -1;
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = pick;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    static const char *exts[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf"};
    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = exts;
    if (pdp_vk_check(p_vkCreateDevice(w->pd, &dci, NULL, &w->dev), "export on %s: vkCreateDevice",
                     exp_g->bus))
        return -1;
    /* The queue and its command pool, for the native fill and read-back of the window
     * (p2p_dmabuf.cpp takes both in open_gpu). */
    w->qf = pick;
    p_vkGetDeviceQueue(w->dev, w->qf, 0, &w->q);
    VkCommandPoolCreateInfo pci = {0};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = w->qf;
    return pdp_vk_check(p_vkCreateCommandPool(w->dev, &pci, NULL, &w->pool),
                        "export on %s: vkCreateCommandPool", exp_g->bus);
}

/* Where the kernel says the dma-buf lives, when its debugfs lets this process read it
 * (p2p_dmabuf.cpp 241-248). Information only, never a verdict. */
static void pdp_dma_buf_kernel_line(size_t bytes) {
    FILE *f = fopen("/sys/kernel/debug/dma_buf/bufinfo", "r");
    if (!f) {
        pdp_say("info  dma-buf in the kernel: /sys/kernel/debug/dma_buf/bufinfo not readable "
                "(root only; skipped)");
        return;
    }
    char line[512];
    char want[32];
    snprintf(want, sizeof want, "%zu", bytes);
    while (fgets(line, sizeof line, f))
        if (strstr(line, want)) {
            line[strcspn(line, "\n")] = 0;
            pdp_say("info  dma-buf in the kernel: %s", line);
            fclose(f);
            return;
        }
    pdp_say("info  dma-buf in the kernel: no %s-byte buffer listed", want);
    fclose(f);
}

/* The whole export of one window (p2p_dmabuf.cpp 109-141 and 293-302; vramshare.cc allocExportable
 * 374-408 and exportFd 410-416): every step prints its own line. On failure the window holds
 * nothing to free. */
static int pdp_export_window(const struct pdp_gpu *exp_g, size_t bytes, struct pdp_window *w) {
    memset(&w->vk, 0, sizeof w->vk);
    w->vk.fd = -1;
    if (pdp_vk_find_pd(exp_g, &w->vk.pd)) return -1;
    /* NVIDIA's Vulkan offers these only to a process that can open the GPU's render node
     * (vramshare.cc 298-318); their absence is the stock-module or render-group case. */
    uint32_t ne = 0;
    if (p_vkEnumerateDeviceExtensionProperties(w->vk.pd, NULL, &ne, NULL) != VK_SUCCESS) {
        pdp_step("export on %s: vkEnumerateDeviceExtensionProperties: FAILED", exp_g->bus);
        return -1;
    }
    VkExtensionProperties *eps = malloc((size_t)ne * sizeof *eps);
    if (!eps) return -1;
    int has_fd = 0, has_dma = 0;
    if (p_vkEnumerateDeviceExtensionProperties(w->vk.pd, NULL, &ne, eps) == VK_SUCCESS) {
        for (uint32_t i = 0; i < ne; i++) {
            if (strcmp(eps[i].extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0)
                has_fd = 1;
            if (strcmp(eps[i].extensionName, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) == 0)
                has_dma = 1;
        }
    }
    free(eps);
    pdp_step("export on %s: VK_KHR_external_memory_fd %s, VK_EXT_external_memory_dma_buf %s",
             exp_g->bus, has_fd ? "yes" : "NO", has_dma ? "yes" : "NO");
    if (!has_fd || !has_dma) {
        pdp_step("export on %s: the driver offers no dma-buf export: FAILED (can this process "
                 "open the GPU's render node?)",
                 exp_g->bus);
        return -1;
    }
    if (pdp_export_device(exp_g, &w->vk)) return -1;
    /* A buffer that carries the export declaration (p2p_dmabuf.cpp make_buffer 109-119). */
    VkExternalMemoryBufferCreateInfo bec = {0};
    bec.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    bec.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &bec;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (pdp_vk_check(p_vkCreateBuffer(w->vk.dev, &bci, NULL, &w->vk.buf),
                     "export on %s: vkCreateBuffer (%llu bytes)", exp_g->bus,
                     (unsigned long long)bytes))
        return -1;
    VkMemoryRequirements req;
    p_vkGetBufferMemoryRequirements(w->vk.dev, w->vk.buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    p_vkGetPhysicalDeviceMemoryProperties(w->vk.pd, &mp);
    /* DEVICE_LOCAL and not HOST_VISIBLE first (vramshare.cc pickType 347-355), else DEVICE_LOCAL. */
    uint32_t type = UINT32_MAX, type_any_local = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if (!(req.memoryTypeBits & (1u << i))) continue;
        VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
            if (type_any_local == UINT32_MAX) type_any_local = i;
            if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && type == UINT32_MAX) type = i;
        }
    }
    if (type == UINT32_MAX) type = type_any_local;
    if (type == UINT32_MAX) {
        pdp_step("export on %s: no DEVICE_LOCAL memory type for the buffer: FAILED", exp_g->bus);
        return -1;
    }
    w->vk.mem_type = type;
    pdp_step("export on %s: memory type %u (flags 0x%x) of the buffer's types 0x%x", exp_g->bus,
             type, (unsigned)mp.memoryTypes[type].propertyFlags, (unsigned)req.memoryTypeBits);
    VkExportMemoryAllocateInfo exp = {0};
    exp.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
    exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkMemoryAllocateInfo mai = {0};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &exp;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    if (pdp_vk_check(p_vkAllocateMemory(w->vk.dev, &mai, NULL, &w->vk.mem),
                     "export on %s: vkAllocateMemory (%llu bytes, dma-buf exportable)", exp_g->bus,
                     (unsigned long long)req.size))
        return -1;
    if (pdp_vk_check(p_vkBindBufferMemory(w->vk.dev, w->vk.buf, w->vk.mem, 0),
                     "export on %s: vkBindBufferMemory", exp_g->bus))
        return -1;
    PFN_vkGetMemoryFdKHR get_fd =
        (PFN_vkGetMemoryFdKHR)p_vkGetDeviceProcAddr(w->vk.dev, "vkGetMemoryFdKHR");
    if (!get_fd) {
        pdp_step("export on %s: vkGetMemoryFdKHR: FAILED: not in the device's proc addrs",
                 exp_g->bus);
        return -1;
    }
    VkMemoryGetFdInfoKHR gfi = {0};
    gfi.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
    gfi.memory = w->vk.mem;
    gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    int fd = -1;
    if (pdp_vk_check(get_fd(w->vk.dev, &gfi, &fd), "export on %s: vkGetMemoryFdKHR", exp_g->bus))
        return -1;
    w->vk.fd = fd;
    pdp_step("export on %s: dma-buf fd %d", exp_g->bus, fd);
    pdp_dma_buf_kernel_line(bytes);
    return 0;
}

/* ---- the exporter's native fill and read-back (Vulkan staging copies) ----------------------- */

/* A HOST_VISIBLE, HOST_COHERENT buffer of `bytes` on the exporter's Vulkan device, mapped. The
 * reference creates one staging buffer per operation and frees it (its upload and its check each
 * allocate and release one), and so does the probe. No fallback to a non-coherent type: the
 * reference requires HOST_VISIBLE|HOST_COHERENT too (p2p_dmabuf.cpp staging). */
struct pdp_vk_stage {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *mapped;
};

static void pdp_vk_stage_free(struct pdp_vk_window *w, struct pdp_vk_stage *st) {
    if (st->mapped) p_vkUnmapMemory(w->dev, st->mem);
    if (st->buf) p_vkDestroyBuffer(w->dev, st->buf, NULL);
    if (st->mem) p_vkFreeMemory(w->dev, st->mem, NULL);
    memset(st, 0, sizeof *st);
}

static int pdp_vk_stage_alloc(const struct pdp_gpu *g, struct pdp_vk_window *w, size_t bytes,
                              struct pdp_vk_stage *st) {
    memset(st, 0, sizeof *st);
    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (pdp_vk_check(p_vkCreateBuffer(w->dev, &bci, NULL, &st->buf), "staging on %s: vkCreateBuffer",
                     g->bus)) {
        memset(st, 0, sizeof *st);
        return -1;
    }
    VkMemoryRequirements req;
    p_vkGetBufferMemoryRequirements(w->dev, st->buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    p_vkGetPhysicalDeviceMemoryProperties(w->pd, &mp);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if (!(req.memoryTypeBits & (1u << i))) continue;
        VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            type = i;
            break;
        }
    }
    if (type == UINT32_MAX) {
        pdp_step("staging on %s: no HOST_VISIBLE HOST_COHERENT memory type: FAILED", g->bus);
        pdp_vk_stage_free(w, st);
        return -1;
    }
    VkMemoryAllocateInfo mai = {0};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    if (pdp_vk_check(p_vkAllocateMemory(w->dev, &mai, NULL, &st->mem),
                     "staging on %s: vkAllocateMemory (%llu bytes, host visible)", g->bus,
                     (unsigned long long)req.size)) {
        pdp_vk_stage_free(w, st);
        return -1;
    }
    if (pdp_vk_check(p_vkBindBufferMemory(w->dev, st->buf, st->mem, 0),
                     "staging on %s: vkBindBufferMemory", g->bus)) {
        pdp_vk_stage_free(w, st);
        return -1;
    }
    if (pdp_vk_check(p_vkMapMemory(w->dev, st->mem, 0, bytes, 0, &st->mapped),
                     "staging on %s: vkMapMemory", g->bus)) {
        pdp_vk_stage_free(w, st);
        return -1;
    }
    return 0;
}

/* One buffer-to-buffer copy on the exporter's queue, waited for (p2p_dmabuf.cpp begin/finish). */
static int pdp_vk_copy(struct pdp_vk_window *w, VkBuffer src, VkBuffer dst, size_t bytes,
                       const char *what) {
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = w->pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb;
    if (pdp_vk_check(p_vkAllocateCommandBuffers(w->dev, &ai, &cb),
                     "%s: vkAllocateCommandBuffers", what))
        return -1;
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult r = p_vkBeginCommandBuffer(cb, &bi);
    if (r == VK_SUCCESS) {
        VkBufferCopy c = {0, 0, bytes};
        p_vkCmdCopyBuffer(cb, src, dst, 1, &c);
        r = p_vkEndCommandBuffer(cb);
    }
    if (r == VK_SUCCESS) {
        VkFenceCreateInfo fci = {0};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence f;
        r = p_vkCreateFence(w->dev, &fci, NULL, &f);
        if (r == VK_SUCCESS) {
            VkSubmitInfo si = {0};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            r = p_vkQueueSubmit(w->q, 1, &si, f);
            if (r == VK_SUCCESS) r = p_vkWaitForFences(w->dev, 1, &f, VK_TRUE, UINT64_MAX);
            p_vkDestroyFence(w->dev, f, NULL);
        }
    }
    p_vkFreeCommandBuffers(w->dev, w->pool, 1, &cb);
    return pdp_vk_check(r, "%s: vkCmdCopyBuffer (%llu bytes)", what, (unsigned long long)bytes);
}

/* The exporter writes the whole pattern into its own window with a native staging copy
 * (p2p_dmabuf.cpp upload: a HOST_VISIBLE buffer, the words written by the CPU, one
 * vkCmdCopyBuffer). `expected` gets the same words from the same loop, so the two sides of the
 * later comparison cannot drift apart. */
static int pdp_window_upload(const struct pdp_gpu *g, struct pdp_window *w, size_t bytes,
                             uint32_t seed, unsigned char *expected) {
    struct pdp_vk_stage st;
    if (pdp_vk_stage_alloc(g, &w->vk, bytes, &st)) return -1;
    uint32_t *p = st.mapped;
    uint32_t *e = (uint32_t *)(void *)expected;
    for (size_t i = 0; i < bytes / 4; i++) e[i] = p[i] = pdp_word(i, seed);
    p_vkUnmapMemory(w->vk.dev, st.mem);
    st.mapped = NULL;
    char what[160];
    snprintf(what, sizeof what, "fill on %s (staging copy into the window)", g->bus);
    int bad = pdp_vk_copy(&w->vk, st.buf, w->vk.buf, bytes, what);
    pdp_vk_stage_free(&w->vk, &st);
    return bad;
}

/* The exporter reads its own window back with a native staging copy (p2p_dmabuf.cpp check: one
 * vkCmdCopyBuffer into a HOST_VISIBLE buffer, then the words mapped and copied out). */
static int pdp_window_readback(const struct pdp_gpu *g, struct pdp_window *w, size_t bytes,
                               unsigned char *actual) {
    struct pdp_vk_stage st;
    if (pdp_vk_stage_alloc(g, &w->vk, bytes, &st)) return -1;
    char what[160];
    snprintf(what, sizeof what, "native read-back on %s (staging copy out of the window)", g->bus);
    int bad = pdp_vk_copy(&w->vk, w->vk.buf, st.buf, bytes, what);
    if (!bad) memcpy(actual, st.mapped, bytes);
    pdp_vk_stage_free(&w->vk, &st);
    return bad;
}

/* ---- reads, compares ------------------------------------------------------------------------ */

static int pdp_compare(const unsigned char *expected, const unsigned char *actual, size_t bytes,
                       const char *what) {
    const uint32_t *e = (const uint32_t *)(const void *)expected;
    const uint32_t *a = (const uint32_t *)(const void *)actual;
    size_t words = bytes / 4;
    for (size_t i = 0; i < words; i++)
        if (e[i] != a[i]) {
            pdp_fail("%s: first wrong word at offset 0x%llx (expected 0x%08x, got 0x%08x)", what,
                     (unsigned long long)(i * 4), e[i], a[i]);
            return -1;
        }
    return 0;
}

/* Same, but only said: for the window-size escalation, where a too-large window is a finding
 * about the machine (BAR1), not a failed verification of the mechanism. */
static int pdp_compare_quiet(const unsigned char *expected, const unsigned char *actual,
                             size_t bytes, const char *what) {
    const uint32_t *e = (const uint32_t *)(const void *)expected;
    const uint32_t *a = (const uint32_t *)(const void *)actual;
    size_t words = bytes / 4;
    for (size_t i = 0; i < words; i++)
        if (e[i] != a[i]) {
            pdp_say("info  %s: first wrong word at offset 0x%llx (expected 0x%08x, got 0x%08x)",
                    what, (unsigned long long)(i * 4), e[i], a[i]);
            return -1;
        }
    return 0;
}

/* 8 chunks, each with a constant of its own, so a pattern that arrives at the wrong offset fails;
 * every chunk is written through cuMemsetD32. `expected` (bytes long) is filled with what must be
 * read back. Writes go through the importer's CUDA alias (the cross write; the NCCL fork's direct
 * mode writes the peer's memory from CUDA too, docs/nccl-reference.md "How it works").
 *
 * Why cuMemsetD32 and not the fill kernel: SM stores through this peer mapping land only the
 * first 16 MiB of a larger fill (evidenced 2026-12-05: a 64 MiB window kept the old pattern
 * beyond 16 MiB in BOTH the alias view and the exporter's native view, while the same window
 * reads back exactly and the driver's memset carries all 64 MiB; 16 MiB of SM stores verified
 * exact). The reference's own bulk writes go through the Vulkan copy engine instead
 * (p2p_dmabuf.cpp), and the fork's production copies do the same (copy-engine mode), its CUDA
 * route being for direct mode's small buffers. The fill kernel is still exercised — the local
 * fills of the performance stage and its 16 MiB and 4 B cross writes run on it, each verified
 * before it is timed. */
static int pdp_window_fill(const struct pdp_gpu *g, const struct pdp_cuda_alias *alias,
                           size_t bytes, uint32_t dir_seed, unsigned char *expected) {
    p_cuCtxSetCurrent(g->ctx);
    CUdeviceptr base = (CUdeviceptr)(uintptr_t)alias->ptr;
    size_t words = bytes / 4;
    size_t chunks = 8, chunk = words / chunks;
    for (size_t k = 0; k < chunks; k++) {
        size_t start = k * chunk;
        size_t count = (k == chunks - 1) ? words - start : chunk;
        uint32_t seed = dir_seed ^ (0x9e3779b9u * (uint32_t)(k + 1));
        uint32_t *e = (uint32_t *)(void *)expected;
        uint32_t value = pdp_word(start, seed);
        for (size_t i = 0; i < count; i++) e[start + i] = value;
        int bad = pdp_cu_check(p_cuMemsetD32(base + start * 4, value, count),
                               "fill chunk %zu: cuMemsetD32 (value 0x%08x)", k, value);
        if (bad) return -1;
    }
    PDP_CU(p_cuCtxSynchronize());
    return 0;
}

/* The window through the importer's alias: the DMA over PCIe, the host copies the words out with
 * cuMemcpyDtoH (its _v2 entry point; see pdp_load_libs for why the unversioned name must not be
 * dlsym'd). */
static int pdp_cross_read(const struct pdp_gpu *imp_g, const struct pdp_cuda_alias *alias,
                          size_t bytes, unsigned char *actual, const unsigned char *expected,
                          const char *exp_bus, int quiet) {
    p_cuCtxSetCurrent(imp_g->ctx);
    if (pdp_cu_check(p_cuMemcpyDtoH(actual, (CUdeviceptr)(uintptr_t)alias->ptr, bytes),
                     "read through the importer's alias (%s): cuMemcpyDtoH", imp_g->bus))
        return -1;
    char what[192];
    snprintf(what, sizeof what, "import read on %s of %s's window", imp_g->bus, exp_bus);
    return quiet ? pdp_compare_quiet(expected, actual, bytes, what)
                 : pdp_compare(expected, actual, bytes, what);
}

/* ---- one direction: export, import on the peer, native fill, cross read, cross write -------- */

static void pdp_release_window(struct pdp_gpu *alias_g, struct pdp_window *w);

/* On success the window stays open (the importer's alias is alive), because the performance stage
 * uses it; on failure it is released here. The 64 MiB runs count their verdicts; the caller says
 * what a failure means. */
static int pdp_run_direction(int exp_i, int imp_i, size_t bytes, uint32_t dir_seed,
                             struct pdp_window *w, int quiet) {
    struct pdp_gpu *exp_g = &pdp_g[exp_i];
    struct pdp_gpu *imp_g = &pdp_g[imp_i];
    memset(w, 0, sizeof *w);
    w->vk.fd = -1;
    int bad = 0;
    unsigned char *expected = malloc(bytes);
    unsigned char *actual = malloc(bytes);
    if (!expected || !actual) {
        pdp_fail("host memory for the %llu-byte check buffers", (unsigned long long)bytes);
        bad = 1;
        goto done;
    }
    if (pdp_export_window(exp_g, bytes, w)) {
        bad = 1;
        goto done;
    }
    if (pdp_import_as_cuda(imp_g, w->vk.fd, bytes, &w->imp_alias)) {
        bad = 1;
        goto done;
    }
    w->bytes = bytes;
    /* The exporter fills its own window natively and reads it back natively (the reference's
     * "A fills its exported buffer", checked on A). */
    if (pdp_window_upload(exp_g, w, bytes, dir_seed, expected)) {
        bad = 1;
        goto done;
    }
    if (pdp_window_readback(exp_g, w, bytes, actual)) {
        bad = 1;
        goto done;
    }
    {
        char what[192];
        snprintf(what, sizeof what, "native read-back on %s (%s)", exp_g->bus, exp_g->name);
        if ((quiet ? pdp_compare_quiet(expected, actual, bytes, what)
                   : pdp_compare(expected, actual, bytes, what))) {
            bad = 1;
            goto done;
        }
    }
    if (!quiet)
        pdp_pass("%c%c: %s wrote the whole %llu-byte window natively (Vulkan staging copy) and "
                 "read it back through its own buffer, byte-exact",
                 exp_g->label, imp_g->label, exp_g->name, (unsigned long long)bytes);
    /* The cross read: the importer's CUDA alias reads the exporter's VRAM over PCIe. */
    if (pdp_cross_read(imp_g, &w->imp_alias, bytes, actual, expected, exp_g->bus, quiet)) {
        bad = 1;
        goto done;
    }
    if (!quiet)
        pdp_pass("%c%c: %s read the whole %llu-byte window of %s through the dma-buf alias "
                 "(no CUDA peer access involved), byte-exact",
                 exp_g->label, imp_g->label, imp_g->name, (unsigned long long)bytes, exp_g->name);
    /* The cross write: the importer writes a second pattern through its alias, and the words are
     * verified by a PCIe read-back through the same alias. A native read-back on the exporter
     * follows as information only (foreign writes do not invalidate the exporter's L2, so its own
     * view can lag what the PCIe path already proves; both agreed on this machine). */
    {
        uint32_t seed2 = dir_seed ^ 0x51ed270bu;
        if (pdp_window_fill(imp_g, &w->imp_alias, bytes, seed2, expected)) {
            bad = 1;
            goto done;
        }
        p_cuCtxSetCurrent(imp_g->ctx);
        if (pdp_cu_check(p_cuMemcpyDtoH(actual, (CUdeviceptr)(uintptr_t)w->imp_alias.ptr, bytes),
                         "alias read-back on %s: cuMemcpyDtoH", imp_g->bus)) {
            bad = 1;
            goto done;
        }
        char what[192];
        snprintf(what, sizeof what, "alias read-back on %s of the write through the alias (%s)",
                 imp_g->bus, exp_g->name);
        if ((quiet ? pdp_compare_quiet(expected, actual, bytes, what)
                   : pdp_compare(expected, actual, bytes, what))) {
            bad = 1;
            goto done;
        }
        if (!quiet) {
            pdp_pass("%c%c: %s wrote the whole %llu-byte window through its dma-buf alias and "
                     "read it back over PCIe, byte-exact",
                     exp_g->label, imp_g->label, imp_g->name, (unsigned long long)bytes,
                     exp_g->name);
            if (pdp_window_readback(exp_g, w, bytes, actual) == 0) {
                char what2[192];
                snprintf(what2, sizeof what2, "native read-back on %s after the alias write",
                         exp_g->bus);
                (void)pdp_compare_quiet(expected, actual, bytes, what2); /* information only */
            }
        }
    }
done:
    free(expected);
    free(actual);
    if (bad) pdp_release_window(imp_g, w);
    return bad ? -1 : 0;
}

/* The primary context of the device, one non-blocking stream and two events on it (the events
 * time the copies of the performance stage; both of a pair live in one context, as
 * cuEventElapsedTime requires). */
static void pdp_gpu_context(struct pdp_gpu *g) {
    PDP_CU(p_cuDevicePrimaryCtxRetain(&g->ctx, g->dev));
    p_cuCtxSetCurrent(g->ctx);
    PDP_CU(p_cuStreamCreate(&g->stream, CU_STREAM_NON_BLOCKING));
    PDP_CU(p_cuEventCreate(&g->ev_start, CU_EVENT_DEFAULT));
    PDP_CU(p_cuEventCreate(&g->ev_end, CU_EVENT_DEFAULT));
}

static void pdp_release_window(struct pdp_gpu *alias_g, struct pdp_window *w) {
    pdp_release_alias(alias_g, &w->imp_alias);
    if (w->vk.fd >= 0) close(w->vk.fd);
    if (w->vk.buf) p_vkDestroyBuffer(w->vk.dev, w->vk.buf, NULL);
    if (w->vk.mem) p_vkFreeMemory(w->vk.dev, w->vk.mem, NULL);
    if (w->vk.pool) p_vkDestroyCommandPool(w->vk.dev, w->vk.pool, NULL);
    if (w->vk.dev) p_vkDestroyDevice(w->vk.dev, NULL);
    memset(w, 0, sizeof *w);
    w->vk.fd = -1;
}

/* ---- prerequisite checks (one line each, exit 2 on the first absent one) -------------------- */

/* The render node of a CUDA device, by its PCI bus id (vramshare.cc vramshareRenderFd 515-541). */
static void pdp_render_node_open(struct pdp_gpu *g) {
    DIR *d = opendir("/sys/class/drm");
    if (!d)
        pdp_prereq_missing("the DRM render nodes are visible (/sys/class/drm: %s); with no "
                          "/dev/dri at all, nvidia_drm is not loaded",
                          strerror(errno));
    int fd = -1;
    char found[272] = {0}; /* "/dev/dri/" + NAME_MAX 255 + NUL */
    struct dirent *e;
    while ((e = readdir(d))) {
        if (strncmp(e->d_name, "renderD", 7) != 0) continue;
        char link_path[300]; /* "/sys/class/drm/" + NAME_MAX 255 + "/device" + NUL */
        snprintf(link_path, sizeof link_path, "/sys/class/drm/%s/device", e->d_name);
        char real[PATH_MAX];
        if (!realpath(link_path, real)) continue;
        const char *base = strrchr(real, '/');
        if (!base || strcasecmp(base + 1, g->bus) != 0) continue;
        snprintf(found, sizeof found, "/dev/dri/%s", e->d_name);
        fd = open(found, O_RDWR | O_CLOEXEC);
        break;
    }
    closedir(d);
    if (fd < 0)
        pdp_prereq_missing("the DRM render node of %s is open by this user (%s: %s); add the user "
                          "to the render group",
                          g->bus, found[0] ? found : "none found",
                          found[0] ? strerror(errno) : "not opened");
    snprintf(g->render_path, sizeof g->render_path, "%s", found);
    g->render_fd = fd;
}

static void pdp_gpu_setup(struct pdp_gpu *g, int index, char label) {
    CUdevice d;
    pdp_prereq_cu("cuDeviceGet", p_cuDeviceGet(&d, index));
    memset(g, 0, sizeof *g);
    g->dev = d;
    g->label = label;
    g->render_fd = -1;
    pdp_prereq_cu("cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)",
                  p_cuDeviceGetAttribute(&g->cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                         d));
    pdp_prereq_cu("cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)",
                  p_cuDeviceGetAttribute(&g->cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                         d));
    pdp_prereq_cu("cuDeviceGetName", p_cuDeviceGetName(g->name, (int)sizeof g->name, d));
    pdp_prereq_cu("cuDeviceGetPCIBusId", p_cuDeviceGetPCIBusId(g->bus, (int)sizeof g->bus, d));
    pdp_prereq_cu("cuDeviceGetUuid", p_cuDeviceGetUuid(&g->uuid, d));
}

static void pdp_check_prereqs(void) {
    struct stat st;
    if (stat("/sys/module/nvidia_drm", &st) != 0)
        pdp_prereq_missing("the nvidia_drm kernel module is loaded (/sys/module/nvidia_drm: %s)",
                           strerror(errno));
    pdp_prereq_ok("nvidia_drm: loaded");
    {
        const char *path = "/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf";
        /* The gate is the file's existence: the stock module has no such parameter, so it being
         * there names the patched module. The file is mode 0400 (root-only), so this
         * unprivileged process usually cannot read it; that is not a refusal, since enablement
         * is verified with root when the module is loaded (PEER_DMA_DOC, step 3.8). */
        struct stat pst;
        if (stat(path, &pst) != 0) {
            if (errno == ENOENT || errno == ENOTDIR)
                pdp_prereq_missing("peer_vidmem_dmabuf is a parameter of nvidia_drm (%s: %s): "
                                  "this looks like the stock module",
                                  path, strerror(errno));
            pdp_prereq_missing("peer_vidmem_dmabuf is a parameter of nvidia_drm (%s: %s)",
                              path, strerror(errno));
        }
        FILE *f = fopen(path, "r");
        if (!f) { /* present but unreadable: the 0400 case, not a refusal */
            pdp_say("info  peer_vidmem_dmabuf: parameter present, file is root-only (%04o); "
                    "enablement was verified at install (%s step 3.8)",
                    (unsigned)(pst.st_mode & 0777u), PEER_DMA_DOC);
            pdp_prereq_ok("peer_vidmem_dmabuf: present (content root-only, not read)");
        } else {
            int c = fgetc(f);
            fclose(f);
            if (c != 'Y' && c != '1')
                pdp_prereq_missing("peer_vidmem_dmabuf is enabled (the patched module is loaded "
                                  "with the option DISABLED, the parameter reads %c): reload it "
                                  "with peer_vidmem_dmabuf=1",
                                  c == EOF ? '?' : c);
            pdp_prereq_ok("peer_vidmem_dmabuf: %c", c);
        }
    }
    {
        FILE *f = fopen("/sys/module/nvidia_drm/parameters/modeset", "r");
        if (f) {
            int c = fgetc(f);
            fclose(f);
            pdp_say("info  nvidia_drm modeset: %c (informational; the render nodes checked below "
                    "are what the ioctls need)",
                    c == EOF ? '?' : c);
        }
    }
    pdp_load_libs();
    {
        int v = 0;
        if (p_cuInit(0) != CUDA_SUCCESS)
            pdp_prereq_missing("cuInit succeeds with the stock driver");
        pdp_prereq_cu("cuDriverGetVersion", p_cuDriverGetVersion(&v));
        pdp_prereq_ok("CUDA driver: cuInit ok, driver %d.%d", v / 1000, (v % 1000) / 10);
    }
    int ndev = 0;
    pdp_prereq_cu("cuDeviceGetCount", p_cuDeviceGetCount(&ndev));
    if (ndev < 2) pdp_prereq_missing("two CUDA devices are visible (found %d)", ndev);
    int i_a = -1, i_b = -1;
    for (int i = 0; i < ndev; i++) {
        CUdevice d;
        int maj = 0, min = 0;
        char nm[128] = {0};
        char bus[32] = {0};
        pdp_prereq_cu("cuDeviceGet", p_cuDeviceGet(&d, i));
        pdp_prereq_cu("cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)",
                      p_cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d));
        pdp_prereq_cu("cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)",
                      p_cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d));
        pdp_prereq_cu("cuDeviceGetName", p_cuDeviceGetName(nm, (int)sizeof nm, d));
        pdp_prereq_cu("cuDeviceGetPCIBusId", p_cuDeviceGetPCIBusId(bus, (int)sizeof bus, d));
        pdp_say("info  CUDA device %d: %s (sm_%d%d, %s)", i, nm, maj, min, bus);
        if (maj == 6 && min == 1) {
            if (i_a < 0) i_a = i;
        } else if (i_b < 0) {
            i_b = i;
        }
    }
    if (i_a < 0 || i_b < 0)
        pdp_prereq_missing("one sm_61 device and one device of another architecture are visible");
    pdp_gpu_setup(&pdp_g[0], i_a, 'A');
    pdp_gpu_setup(&pdp_g[1], i_b, 'B');
    pdp_prereq_ok("GPUs: %d visible; sm_61 is device %d (%s), its partner is device %d (%s)", ndev,
                  i_a, pdp_g[0].name, i_b, pdp_g[1].name);
    pdp_render_node_open(&pdp_g[0]);
    pdp_render_node_open(&pdp_g[1]);
    pdp_prereq_ok("render nodes: %s (%s) and %s (%s) open O_RDWR", pdp_g[0].render_path,
                  pdp_g[0].bus, pdp_g[1].render_path, pdp_g[1].bus);
    /* The NVIDIA Vulkan ICD, as the wrapper provides it (VK_DRIVER_FILES). */
    {
        VkApplicationInfo ai = {0};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.apiVersion = VK_API_VERSION_1_2;
        ai.pApplicationName = "pascal-peer-dma-probe";
        VkInstanceCreateInfo ici = {0};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        VkResult r = p_vkCreateInstance(&ici, NULL, &pdp_vk_inst);
        if (r != VK_SUCCESS) {
            ai.apiVersion = VK_API_VERSION_1_1;
            r = p_vkCreateInstance(&ici, NULL, &pdp_vk_inst);
        }
        if (r != VK_SUCCESS)
            pdp_prereq_missing("a Vulkan instance is created (VkResult %d)", (int)r);
    }
    {
        uint32_t n = 0;
        if (p_vkEnumeratePhysicalDevices(pdp_vk_inst, &n, NULL) != VK_SUCCESS)
            pdp_prereq_missing("Vulkan physical devices enumerate");
        VkPhysicalDevice *all = malloc((size_t)n * sizeof *all);
        if (!all) pdp_prereq_missing("host memory for the Vulkan device list");
        int found = 0;
        char vname[272] = {0}; /* VK_MAX_PHYSICAL_DEVICE_NAME_SIZE is 256 */
        if (p_vkEnumeratePhysicalDevices(pdp_vk_inst, &n, all) == VK_SUCCESS) {
            for (uint32_t i = 0; i < n; i++) {
                VkPhysicalDeviceProperties2 p2 = {0};
                p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                p_vkGetPhysicalDeviceProperties2(all[i], &p2);
                if (p2.properties.vendorID == 0x10de) {
                    snprintf(vname, sizeof vname, "%s", p2.properties.deviceName);
                    found = 1;
                    break;
                }
            }
        }
        free(all);
        if (!found)
            pdp_prereq_missing("an NVIDIA Vulkan ICD is discoverable (found %u Vulkan devices, "
                              "none of NVIDIA; the wrapper tests/gpu/peer-dma-probe.sh generates "
                              "the ICD json of this machine)",
                              (unsigned)n);
        pdp_prereq_ok("NVIDIA Vulkan ICD: device \"%s\" enumerated", vname);
    }
}

/* ---- the device code ------------------------------------------------------------------------ */

/* The device code is loaded into EACH context: a CUfunction handle is bound to its context, and
 * the importer's kernels write the window through the alias in their own context (evidenced
 * 2026-12-05: a handle from the other context's module refuses with CUDA_ERROR_INVALID_HANDLE). */
static void pdp_load_module(void) {
#ifdef PEER_DMA_HAVE_FATBIN
    for (int i = 0; i < 2; i++) {
        struct pdp_gpu *g = &pdp_g[i];
        p_cuCtxSetCurrent(g->ctx); /* cuModuleLoadData loads into the current context */
        CUresult rc = p_cuModuleLoadData(&g->mod, pdp_kernels_fatbin);
        if (rc != CUDA_SUCCESS)
            pdp_prereq_missing("the embedded device code loads into %s's context "
                               "(cuModuleLoadData: %s)",
                               g->name, pdp_cu_name(rc));
        if (p_cuModuleGetFunction(&g->fn_fill, g->mod, "pdp_fill_kernel") != CUDA_SUCCESS ||
            p_cuModuleGetFunction(&g->fn_copy, g->mod, "pdp_copy_kernel") != CUDA_SUCCESS)
            pdp_prereq_missing("the two kernels are in the embedded device code of %s", g->name);
    }
    pdp_prereq_ok("device kernels: pdp_fill_kernel, pdp_copy_kernel from the embedded fatbin "
                  "(%u bytes), loaded into both contexts",
                  pdp_kernels_fatbin_len);
#else
    (void)pdp_kernels_fatbin;
    pdp_prereq_missing("the probe is built with its device code (build it with "
                       "tests/gpu/peer-dma-probe.sh)");
#endif
}

/* ---- performance ----------------------------------------------------------------------------- */

static int pdp_cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double pdp_median(double *v, size_t n) {
    qsort(v, n, sizeof *v, pdp_cmp_double);
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void pdp_fmt_time(char *out, size_t sz, double s) {
    if (s >= 1e-3)
        snprintf(out, sz, "%.3f ms", s * 1e3);
    else if (s >= 1e-6)
        snprintf(out, sz, "%.3f us", s * 1e6);
    else
        snprintf(out, sz, "%.1f ns", s * 1e9);
}

static void pdp_fmt_size(char *out, size_t sz, double bytes) {
    if (bytes >= (double)(1u << 20))
        snprintf(out, sz, "%llu MiB", (unsigned long long)(bytes / (double)(1u << 20)));
    else
        snprintf(out, sz, "%llu B", (unsigned long long)bytes);
}

static void pdp_launch_fill(const struct pdp_gpu *g, CUdeviceptr dst, size_t words,
                            uint32_t seed) {
    CUdeviceptr d = dst;
    unsigned long long n = (unsigned long long)words;
    void *args[3] = {&d, &n, &seed};
    unsigned blocks = (unsigned)((words + 255) / 256);
    PDP_CU(p_cuLaunchKernel(g->fn_fill, blocks, 1, 1, 256, 1, 1, 0, g->stream, args, NULL));
}

static void pdp_launch_copy(const struct pdp_gpu *g, CUdeviceptr dst, CUdeviceptr src,
                            size_t words) {
    CUdeviceptr d = dst, s = src;
    unsigned long long n = (unsigned long long)words;
    void *args[3] = {&d, &s, &n};
    unsigned blocks = (unsigned)((words + 255) / 256);
    PDP_CU(p_cuLaunchKernel(g->fn_copy, blocks, 1, 1, 256, 1, 1, 0, g->stream, args, NULL));
}

/* One crossing of the importer's copy kernel through the alias: `read` moves window -> the
 * importer's local allocation (the cross-BAR1 read), else local allocation -> window (the
 * cross-BAR1 write). */
static void pdp_cross_once(struct pdp_gpu *d_g, const struct pdp_window *w, CUdeviceptr d_local,
                           size_t bytes, int read) {
    size_t words = bytes / 4;
    p_cuCtxSetCurrent(d_g->ctx);
    if (read)
        pdp_launch_copy(d_g, d_local, (CUdeviceptr)(uintptr_t)w->imp_alias.ptr, words);
    else
        pdp_launch_copy(d_g, (CUdeviceptr)(uintptr_t)w->imp_alias.ptr, d_local, words);
    PDP_CU(p_cuStreamSynchronize(d_g->stream));
}

/* One crossing, timed by the importer's events; `runs` runs, 3 warm-ups before them. */
static int pdp_time_cross(struct pdp_gpu *d_g, const struct pdp_window *w, CUdeviceptr d_local,
                          size_t bytes, int read, int runs, double *med) {
    size_t words = bytes / 4;
    double *t = malloc((size_t)runs * sizeof *t);
    if (!t) return -1;
    for (int i = -3; i < runs; i++) {
        p_cuCtxSetCurrent(d_g->ctx);
        PDP_CU(p_cuEventRecord(d_g->ev_start, d_g->stream));
        if (read)
            pdp_launch_copy(d_g, d_local, (CUdeviceptr)(uintptr_t)w->imp_alias.ptr, words);
        else
            pdp_launch_copy(d_g, (CUdeviceptr)(uintptr_t)w->imp_alias.ptr, d_local, words);
        PDP_CU(p_cuEventRecord(d_g->ev_end, d_g->stream));
        PDP_CU(p_cuEventSynchronize(d_g->ev_end));
        float ms = 0;
        PDP_CU(p_cuEventElapsedTime(&ms, d_g->ev_start, d_g->ev_end));
        if (i >= 0) t[i] = (double)ms * 1e-3;
    }
    *med = pdp_median(t, (size_t)runs);
    free(t);
    return 0;
}

/* cuMemcpyPeerAsync of `bytes`, timed per run by CUDA events (median of `runs` runs, 3 warm-ups
 * before them). Peer access is NOT enabled anywhere: the expected path is host-staged. */
static int pdp_time_peer_async(struct pdp_gpu *s_g, struct pdp_gpu *d_g, CUdeviceptr src,
                               CUdeviceptr dst, size_t bytes, int runs, double *med) {
    p_cuCtxSetCurrent(s_g->ctx);
    double *t = malloc((size_t)runs * sizeof *t);
    if (!t) return -1;
    for (int i = -3; i < runs; i++) {
        PDP_CU(p_cuEventRecord(s_g->ev_start, s_g->stream));
        CUresult rc = p_cuMemcpyPeerAsync(dst, d_g->ctx, src, s_g->ctx, bytes, s_g->stream);
        if (rc != CUDA_SUCCESS) {
            pdp_step("baseline %llu bytes: cuMemcpyPeerAsync: FAILED: %s (%d)",
                     (unsigned long long)bytes, pdp_cu_name(rc), (int)rc);
            free(t);
            return -1;
        }
        PDP_CU(p_cuEventRecord(s_g->ev_end, s_g->stream));
        PDP_CU(p_cuEventSynchronize(s_g->ev_end));
        float ms = 0;
        PDP_CU(p_cuEventElapsedTime(&ms, s_g->ev_start, s_g->ev_end));
        if (i >= 0) t[i] = (double)ms * 1e-3;
    }
    *med = pdp_median(t, (size_t)runs);
    free(t);
    return 0;
}

/* Explicit host staging, for the case that cuMemcpyPeerAsync refuses to run without peer access.
 * Timed by the host clock around the whole round trip (a little pessimistic; it is a baseline). */
static int pdp_time_host_staged(struct pdp_gpu *s_g, struct pdp_gpu *d_g, CUdeviceptr src,
                                CUdeviceptr dst, size_t bytes, int runs, double *med) {
    void *h = malloc(bytes);
    double *t = malloc((size_t)runs * sizeof *t);
    if (!h || !t) {
        free(h);
        free(t);
        return -1;
    }
    for (int i = -3; i < runs; i++) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        p_cuCtxSetCurrent(s_g->ctx);
        PDP_CU(p_cuMemcpyDtoH(h, src, bytes));
        p_cuCtxSetCurrent(d_g->ctx);
        PDP_CU(p_cuMemcpyHtoD(dst, h, bytes));
        PDP_CU(p_cuCtxSynchronize());
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if (i >= 0) t[i] = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    }
    *med = pdp_median(t, (size_t)runs);
    free(h);
    free(t);
    return 0;
}

/* Performance for one direction: the importer's two crossings of the alias — its kernel reading
 * the window (the cross-BAR1 read) and its kernel writing it (the cross-BAR1 write) — against the
 * host-staged baseline, at 16 MiB (bandwidth) and 4 B (latency). The window content itself is
 * placed and taken out natively by the exporter (Vulkan staging copies). Every method runs one
 * verified round before it is timed. */
static void pdp_perf(int exp_i, int imp_i, struct pdp_window *w) {
    struct pdp_gpu *s_g = &pdp_g[exp_i];
    struct pdp_gpu *d_g = &pdp_g[imp_i];
    char dir[16];
    snprintf(dir, sizeof dir, "%c->%c", s_g->label, d_g->label);
    const size_t bytes = (size_t)16 << 20;
    const size_t words = bytes / 4;
    CUdeviceptr s_local = 0, d_local = 0;
    p_cuCtxSetCurrent(s_g->ctx);
    PDP_CU(p_cuMemAlloc(&s_local, bytes));
    p_cuCtxSetCurrent(d_g->ctx);
    PDP_CU(p_cuMemAlloc(&d_local, bytes));
    unsigned char *expected = malloc(bytes);
    unsigned char *actual = malloc(bytes);
    if (!expected || !actual) {
        pdp_fail("host memory for the performance check buffers");
        goto done;
    }
    pdp_say("info  performance %s (%s exports, %s imports): one direction at a time (full-duplex "
            "traffic over BAR1 can deadlock, the VRAMShare kernel patch warns)",
            dir, s_g->name, d_g->name);
    { /* 16 MiB */
        uint32_t seed = 0xc0ffee11u ^ (uint32_t)((unsigned)exp_i * 16u + (unsigned)imp_i);
        char what[160];
        /* the exporter places the pattern natively, and the producer is verified natively */
        if (pdp_window_upload(s_g, w, bytes, seed, expected)) goto done;
        if (pdp_window_readback(s_g, w, bytes, actual)) goto done;
        snprintf(what, sizeof what, "16 MiB native read-back on %s", s_g->bus);
        if (pdp_compare(expected, actual, bytes, what)) goto done;
        /* the cross read: one verified round, then timed */
        pdp_cross_once(d_g, w, d_local, bytes, 1);
        p_cuCtxSetCurrent(d_g->ctx);
        PDP_CU(p_cuMemcpyDtoH(actual, d_local, bytes));
        snprintf(what, sizeof what, "16 MiB round trip through the window %s", dir);
        if (pdp_compare(expected, actual, bytes, what)) goto done;
        double tc = 0;
        if (pdp_time_cross(d_g, w, d_local, bytes, 1, 24, &tc) == 0) {
            char tt[32], sz[16];
            pdp_fmt_time(tt, sizeof tt, tc);
            pdp_fmt_size(sz, sizeof sz, (double)bytes);
            pdp_say("perf  window cross read   %-6s %-8s median %s = %.2f GB/s  (the importer's "
                    "kernel reads the window through BAR1)",
                    sz, dir, tt, (double)bytes / tc / 1e9);
        }
        /* the 16 MiB host-staged baseline */
        p_cuCtxSetCurrent(s_g->ctx);
        pdp_launch_fill(s_g, s_local, words, seed);
        PDP_CU(p_cuStreamSynchronize(s_g->stream));
        double tb = 0;
        if (pdp_time_peer_async(s_g, d_g, s_local, d_local, bytes, 24, &tb) == 0) {
            p_cuCtxSetCurrent(d_g->ctx);
            PDP_CU(p_cuMemcpyDtoH(actual, d_local, bytes));
            snprintf(what, sizeof what, "16 MiB baseline %s", dir);
            if (pdp_compare(expected, actual, bytes, what)) goto done;
            char tt[32], sz[16];
            pdp_fmt_time(tt, sizeof tt, tb);
            pdp_fmt_size(sz, sizeof sz, (double)bytes);
            pdp_say("perf  baseline peerAsync  %-6s %-8s median %s = %.2f GB/s  (host-staged: "
                    "peer access is not enabled)",
                    sz, dir, tt, (double)bytes / tb / 1e9);
        } else if (pdp_time_host_staged(s_g, d_g, s_local, d_local, bytes, 24, &tb) == 0) {
            char tt[32], sz[16];
            pdp_fmt_time(tt, sizeof tt, tb);
            pdp_fmt_size(sz, sizeof sz, (double)bytes);
            pdp_say("perf  baseline staged      %-6s %-8s median %s = %.2f GB/s  (explicit DtoH "
                    "+ HtoD through host memory)",
                    sz, dir, tt, (double)bytes / tb / 1e9);
        } else {
            pdp_fail("16 MiB %s: neither cuMemcpyPeerAsync nor explicit staging ran", dir);
            goto done;
        }
        /* the cross write: the importer's kernel fills the window through its alias; one verified
         * round (read back over PCIe through the same alias), then timed */
        uint32_t seed2 = seed ^ 0x51ed270bu;
        for (size_t i = 0; i < words; i++) ((uint32_t *)(void *)expected)[i] = pdp_word(i, seed2);
        p_cuCtxSetCurrent(d_g->ctx);
        pdp_launch_fill(d_g, d_local, words, seed2);
        PDP_CU(p_cuStreamSynchronize(d_g->stream));
        pdp_cross_once(d_g, w, d_local, bytes, 0);
        PDP_CU(p_cuMemcpyDtoH(actual, (CUdeviceptr)(uintptr_t)w->imp_alias.ptr, bytes));
        snprintf(what, sizeof what, "16 MiB alias read-back of the cross write %s", dir);
        if (pdp_compare(expected, actual, bytes, what)) goto done;
        double tw = 0;
        if (pdp_time_cross(d_g, w, d_local, bytes, 0, 24, &tw) == 0) {
            char tt[32], sz[16];
            pdp_fmt_time(tt, sizeof tt, tw);
            pdp_fmt_size(sz, sizeof sz, (double)bytes);
            pdp_say("perf  window cross write  %-6s %-8s median %s = %.2f GB/s  (the importer's "
                    "kernel writes the window through BAR1)",
                    sz, dir, tt, (double)bytes / tw / 1e9);
        }
    }
    { /* 4 B */
        uint32_t seed = 0x5eed0001u ^ (uint32_t)((unsigned)exp_i * 16u + (unsigned)imp_i);
        char what[160];
        if (pdp_window_upload(s_g, w, 4, seed, expected)) goto done;
        if (pdp_window_readback(s_g, w, 4, actual)) goto done;
        snprintf(what, sizeof what, "4 B native read-back on %s", s_g->bus);
        if (pdp_compare(expected, actual, 4, what)) goto done;
        pdp_cross_once(d_g, w, d_local, 4, 1);
        p_cuCtxSetCurrent(d_g->ctx);
        PDP_CU(p_cuMemcpyDtoH(actual, d_local, 4));
        snprintf(what, sizeof what, "4 B round trip through the window %s", dir);
        if (pdp_compare(expected, actual, 4, what)) goto done;
        double tc = 0;
        if (pdp_time_cross(d_g, w, d_local, 4, 1, 120, &tc) == 0) {
            char tt[32];
            pdp_fmt_time(tt, sizeof tt, tc);
            pdp_say("perf  window cross read   %-6s %-8s median %s per hop  (cross-BAR1 read)",
                    "4 B", dir, tt);
        }
        p_cuCtxSetCurrent(s_g->ctx);
        pdp_launch_fill(s_g, s_local, 1, seed);
        PDP_CU(p_cuStreamSynchronize(s_g->stream));
        double tb = 0;
        if (pdp_time_peer_async(s_g, d_g, s_local, d_local, 4, 120, &tb) == 0) {
            p_cuCtxSetCurrent(d_g->ctx);
            PDP_CU(p_cuMemcpyDtoH(actual, d_local, 4));
            snprintf(what, sizeof what, "4 B baseline %s", dir);
            if (pdp_compare(expected, actual, 4, what)) goto done;
            char tt[32];
            pdp_fmt_time(tt, sizeof tt, tb);
            pdp_say("perf  baseline peerAsync  %-6s %-8s median %s  (host-staged: peer access is "
                    "not enabled)",
                    "4 B", dir, tt);
        } else if (pdp_time_host_staged(s_g, d_g, s_local, d_local, 4, 120, &tb) == 0) {
            char tt[32];
            pdp_fmt_time(tt, sizeof tt, tb);
            pdp_say("perf  baseline staged      %-6s %-8s median %s  (explicit DtoH + HtoD)",
                    "4 B", dir, tt);
        } else {
            pdp_fail("4 B %s: neither cuMemcpyPeerAsync nor explicit staging ran", dir);
        }
        uint32_t seed2 = seed ^ 0x51ed270bu;
        ((uint32_t *)(void *)expected)[0] = pdp_word(0, seed2);
        p_cuCtxSetCurrent(d_g->ctx);
        pdp_launch_fill(d_g, d_local, 1, seed2);
        PDP_CU(p_cuStreamSynchronize(d_g->stream));
        pdp_cross_once(d_g, w, d_local, 4, 0);
        PDP_CU(p_cuMemcpyDtoH(actual, (CUdeviceptr)(uintptr_t)w->imp_alias.ptr, 4));
        snprintf(what, sizeof what, "4 B alias read-back of the cross write %s", dir);
        if (pdp_compare(expected, actual, 4, what)) goto done;
        double tw = 0;
        if (pdp_time_cross(d_g, w, d_local, 4, 0, 120, &tw) == 0) {
            char tt[32];
            pdp_fmt_time(tt, sizeof tt, tw);
            pdp_say("perf  window cross write  %-6s %-8s median %s per hop  (cross-BAR1 write)",
                    "4 B", dir, tt);
        }
    }
done:
    free(expected);
    free(actual);
    if (s_local) {
        p_cuCtxSetCurrent(s_g->ctx);
        p_cuMemFree(s_local);
    }
    if (d_local) {
        p_cuCtxSetCurrent(d_g->ctx);
        p_cuMemFree(d_local);
    }
}

/* ---- the window-size escalation against the 256 MiB BAR1 ------------------------------------ */

/* Direction B at a larger window; information only: with both BAR1s at 256 MiB, a window above
 * about 200 MiB is expected to fail somewhere, and which one works is the finding. */
static int pdp_escalation_size(size_t bytes) {
    struct pdp_gpu *exp_g = &pdp_g[1];
    struct pdp_gpu *imp_g = &pdp_g[0];
    struct pdp_window w;
    uint32_t seed = 0x77aa1100u ^ (uint32_t)(bytes >> 20);
    int ok = 0;
    memset(&w, 0, sizeof w);
    w.vk.fd = -1;
    if (pdp_export_window(exp_g, bytes, &w) == 0 &&
        pdp_import_as_cuda(imp_g, w.vk.fd, bytes, &w.imp_alias) == 0) {
        w.bytes = bytes;
        unsigned char *expected = malloc(bytes);
        unsigned char *actual = malloc(bytes);
        if (expected && actual && pdp_window_upload(exp_g, &w, bytes, seed, expected) == 0 &&
            pdp_window_readback(exp_g, &w, bytes, actual) == 0) {
            char what[192];
            snprintf(what, sizeof what, "native read-back on %s", exp_g->bus);
            if (pdp_compare_quiet(expected, actual, bytes, what) == 0 &&
                pdp_cross_read(imp_g, &w.imp_alias, bytes, actual, expected, exp_g->bus, 1) == 0)
                ok = 1;
        }
        free(expected);
        free(actual);
    }
    pdp_release_window(imp_g, &w);
    return ok;
}

static void pdp_escalation(void) {
    struct pdp_gpu *exp_g = &pdp_g[1];
    struct pdp_gpu *imp_g = &pdp_g[0];
    const size_t sizes[] = {(size_t)128 << 20, (size_t)224 << 20};
    size_t best = 0;
    for (size_t si = 0; si < sizeof sizes / sizeof sizes[0]; si++) {
        size_t bytes = sizes[si];
        int ok = pdp_escalation_size(bytes);
        pdp_say("info  escalation (%s exports, %s imports): %llu MiB window %s", exp_g->name,
                imp_g->name, (unsigned long long)(bytes >> 20), ok ? "byte-exact" : "did not work");
        if (ok) best = bytes;
    }
    if (best)
        pdp_say("info  largest window that works between these two cards: %llu MiB (both BAR1s "
                "are 256 MiB; a Pascal card shares at most about 200 MiB)",
                (unsigned long long)(best >> 20));
    else
        pdp_say("info  largest window that works between these two cards: none of the escalation "
                "sizes");
}

/* ---- main ------------------------------------------------------------------------------------ */

int main(void) {
    pdp_check_prereqs(); /* exits 2 on the first absent prerequisite */
    pdp_gpu_context(&pdp_g[0]);
    pdp_gpu_context(&pdp_g[1]);
    pdp_load_module(); /* exits 2 when built without the fatbin; needs a current context */
    {
        int can = -1;
        p_cuDeviceCanAccessPeer(&can, pdp_g[0].dev, pdp_g[1].dev);
        pdp_say("info  machine: %c = %s (%s, sm_%d%d, %s), %c = %s (%s, sm_%d%d, %s)",
                pdp_g[0].label, pdp_g[0].name, pdp_g[0].bus, pdp_g[0].cc_major, pdp_g[0].cc_minor,
                pdp_g[0].render_path, pdp_g[1].label, pdp_g[1].name, pdp_g[1].bus,
                pdp_g[1].cc_major, pdp_g[1].cc_minor, pdp_g[1].render_path);
        pdp_say("info  cuDeviceCanAccessPeer %c->%c = %d (expected 0: this mechanism is a dma-buf "
                "alias, not CUDA P2P; peer access is never enabled here)",
                pdp_g[0].label, pdp_g[1].label, can);
    }
    struct pdp_window win_a, win_b;
    memset(&win_a, 0, sizeof win_a);
    win_a.vk.fd = -1;
    memset(&win_b, 0, sizeof win_b);
    win_b.vk.fd = -1;
    /* Direction A: the sm_61 card exports, the other imports (64 MiB). */
    int a_ok = pdp_run_direction(0, 1, (size_t)64 << 20, 0x13579bdfu, &win_a, 0) == 0;
    if (!a_ok) /* a direction that did not complete is a failed check: the verdict gates on it */
        pdp_fail("%c->%c: the direction did not complete (see the step lines above)",
                 pdp_g[0].label, pdp_g[1].label);
    /* Direction B: the other card exports, the sm_61 card imports (64 MiB). */
    int b_ok = pdp_run_direction(1, 0, (size_t)64 << 20, 0x2468ace0u, &win_b, 0) == 0;
    if (!b_ok)
        pdp_fail("%c->%c: the direction did not complete (see the step lines above)",
                 pdp_g[1].label, pdp_g[0].label);
    if (a_ok) pdp_perf(0, 1, &win_a);
    if (b_ok) pdp_perf(1, 0, &win_b);
    pdp_escalation();
    pdp_release_window(&pdp_g[1], &win_a);
    pdp_release_window(&pdp_g[0], &win_b);
    for (int i = 0; i < 2; i++) {
        p_cuCtxSetCurrent(pdp_g[i].ctx);
        PDP_CU(p_cuModuleUnload(pdp_g[i].mod));
        PDP_CU(p_cuEventDestroy(pdp_g[i].ev_start));
        PDP_CU(p_cuEventDestroy(pdp_g[i].ev_end));
        PDP_CU(p_cuStreamDestroy(pdp_g[i].stream));
        PDP_CU(p_cuDevicePrimaryCtxRelease(pdp_g[i].dev));
    }
    p_vkDestroyInstance(pdp_vk_inst, NULL);
    pdp_exit_code();
    return 0;
}

#endif /* host, C17 */
