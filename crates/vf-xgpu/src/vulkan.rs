//! The Vulkan half of the export: a buffer of one GPU's video memory declared exportable, its
//! memory allocated with the dma-buf export chained, and the dma-buf fd taken with
//! `vkGetMemoryFdKHR` — the sequence of `tests/gpu/peer-dma-probe.c` (`pdp_export_device`,
//! `pdp_export_window`, `pdp_vk_stage_alloc`, `pdp_vk_copy`), itself read from VRAMShare's
//! `tools/p2p_dmabuf.cpp` and `src/transport/vramshare.cc` (`allocExportable` 374-408, `exportFd`
//! 410-416, `pickType` 347-355).
//!
//! The loader is dlopen'd (`libvulkan.so.1`; its absence is a missing prerequisite, there is no
//! fallback), the NVIDIA ICD is provisioned when the environment names no other, the physical
//! device is matched to a CUDA device by device UUID (the probe's `pdp_vk_find_pd`, which compares
//! `VkPhysicalDeviceIDProperties::deviceUUID` against `cuDeviceGetUuid`), and the device-level
//! functions are dlsym'd from the loader's exported trampolines except `vkGetMemoryFdKHR`, which
//! comes through `vkGetDeviceProcAddr` as an extension function should (the probe's rule).
//!
//! Declarations are this project's own text under the Vulkan specification's names only (the
//! discipline of `crates/vf-fwdgen/bf16tc/decls.h`): names, types, enumerator values, struct field
//! orders, sizes and offsets here were checked on 2026-12-05 against the Vulkan header of this
//! machine, `/usr/include/vulkan/vulkan_core.h` of libvulkan-dev 1.4.309, by compiling the header
//! with gcc 14.2.0 and recording `sizeof`/`offsetof` (the numbers the layout test asserts). No
//! text of the header is copied.

// The function-pointer type names are the Vulkan specification's own (`PFN_vk...`); the crate
// keeps them under their names, as hooks.rs keeps NVIDIA's names under theirs.
#![allow(non_camel_case_types)]

use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::OnceLock;

use crate::cuda::Uuid;
use crate::windows::MissingPrereq;

/// A failed Vulkan call: the `VkResult` number and what was being done.
#[derive(Debug, Clone)]
pub struct VkError {
    /// The `VkResult` number (`VK_SUCCESS` is 0; negative numbers are errors).
    pub code: i32,
    /// What was being done, in the caller's words.
    pub what: String,
}

impl std::fmt::Display for VkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: VkResult {}", self.what, self.code)
    }
}

impl std::error::Error for VkError {}

/// `VK_SUCCESS`.
pub const VK_SUCCESS: i32 = 0;
/// `VK_TRUE` (a `VkBool32`).
pub const VK_TRUE: u32 = 1;
/// `VK_WHOLE_SIZE`.
pub const VK_WHOLE_SIZE: u64 = u64::MAX;

/// `VkStructureType` values of the structs below (`vulkan_core.h` values, checked 2026-12-05).
pub mod structure_type {
    pub const APPLICATION_INFO: i32 = 0;
    pub const INSTANCE_CREATE_INFO: i32 = 1;
    pub const DEVICE_QUEUE_CREATE_INFO: i32 = 2;
    pub const DEVICE_CREATE_INFO: i32 = 3;
    pub const SUBMIT_INFO: i32 = 4;
    pub const MEMORY_ALLOCATE_INFO: i32 = 5;
    pub const FENCE_CREATE_INFO: i32 = 8;
    pub const BUFFER_CREATE_INFO: i32 = 12;
    pub const COMMAND_POOL_CREATE_INFO: i32 = 39;
    pub const COMMAND_BUFFER_ALLOCATE_INFO: i32 = 40;
    pub const COMMAND_BUFFER_BEGIN_INFO: i32 = 42;
    pub const PHYSICAL_DEVICE_PROPERTIES_2: i32 = 1000059001;
    pub const PHYSICAL_DEVICE_ID_PROPERTIES: i32 = 1000071004;
    pub const EXTERNAL_MEMORY_BUFFER_CREATE_INFO: i32 = 1000072000;
    pub const EXPORT_MEMORY_ALLOCATE_INFO: i32 = 1000072002;
    pub const MEMORY_GET_FD_INFO_KHR: i32 = 1000074002;
}

/// Queue family capability bits (`VkQueueFlagBits`).
pub mod queue_flag {
    pub const GRAPHICS: u32 = 0x1;
    pub const COMPUTE: u32 = 0x2;
    pub const TRANSFER: u32 = 0x4;
}

/// Memory property bits (`VkMemoryPropertyFlagBits`).
pub mod memory_property {
    pub const DEVICE_LOCAL: u32 = 0x1;
    pub const HOST_VISIBLE: u32 = 0x2;
    pub const HOST_COHERENT: u32 = 0x4;
}

/// Buffer usage bits (`VkBufferUsageFlagBits`): the transfer pair, all a copy window needs.
pub mod buffer_usage {
    pub const TRANSFER_SRC: u32 = 0x1;
    pub const TRANSFER_DST: u32 = 0x2;
}

/// Command usage bits (`VkCommandBufferUsageFlagBits`).
pub mod command_usage {
    pub const ONE_TIME_SUBMIT: u32 = 0x1;
}

/// `VK_COMMAND_BUFFER_LEVEL_PRIMARY` (`VkCommandBufferLevel`).
pub const COMMAND_BUFFER_LEVEL_PRIMARY: i32 = 0;

/// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT` (`VkExternalMemoryHandleTypeFlagBits`, of the
/// VK_EXT_external_memory_dma_buf extension; `vulkan_core.h` value 0x00000200, checked
/// 2026-12-05). This is the handle type of the whole mechanism: the window is a dma-buf.
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT: u32 = 0x200;

/// Instance versions this crate asks the loader for (`VK_API_VERSION_1_2`, then 1.1 as the probe's
/// retry).
pub const VK_API_VERSION_1_2: u32 = 4202496;
pub const VK_API_VERSION_1_1: u32 = 4198400;

pub const VK_MAX_PHYSICAL_DEVICE_NAME_SIZE: usize = 256;
pub const VK_UUID_SIZE: usize = 16;
pub const VK_MAX_MEMORY_TYPES: usize = 32;
pub const VK_MAX_MEMORY_HEAPS: usize = 16;

/// `VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME`: the device extension of `vkGetMemoryFdKHR`.
pub const VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME: &str = "VK_KHR_external_memory_fd";
/// `VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME`: the device extension of the dma-buf handle
/// type. NVIDIA's Vulkan offers both only to a process that can open the GPU's render node; their
/// absence is the stock-module or render-group case (the probe's `pdp_export_window`).
pub const VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME: &str = "VK_EXT_external_memory_dma_buf";

/// The ICD manifest this crate provisions when the environment names no other ICD: the NVIDIA ICD
/// of this machine's driver layout (`libGLX_nvidia.so.0`), with the `api_version` field the loader
/// requires (a manifest without it is skipped whole — the loader then finds no drivers; evidenced
/// 2026-12-05 with loader 1.4.309, docs/pascal-peer-dma-probe.md section 5).
const NVIDIA_ICD_JSON: &str =
    r#"{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.2.0"}}"#;

pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkQueue = *mut c_void;
/// Dispatchable handle (a pointer to the loader's trampoline table on Linux).
pub type VkCommandBuffer = *mut c_void;
/// Non-dispatchable handles (64-bit values on Linux, `VK_DEFINE_NON_DISPATCHABLE_HANDLE`).
pub type VkCommandPool = u64;
pub type VkBuffer = u64;
pub type VkDeviceMemory = u64;
pub type VkFence = u64;

/// `VkExtent3D` (of the queue family's `minImageTransferGranularity`; values are not read here).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

/// `VkQueueFamilyProperties` (24 bytes, offsets checked: `queueFlags` 0, `queueCount` 4).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VkQueueFamilyProperties {
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: VkExtent3D,
}

/// `VkApplicationInfo` (48 bytes; field order and offsets checked: `pApplicationName` 16,
/// `applicationVersion` 24, `pEngineName` 32, `engineVersion` 40, `apiVersion` 44).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkApplicationInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub p_application_name: *const c_char,
    pub application_version: u32,
    pub p_engine_name: *const c_char,
    pub engine_version: u32,
    pub api_version: u32,
}

/// `VkInstanceCreateInfo` (64 bytes; offsets checked: `pApplicationInfo` 24, `enabledLayerCount`
/// 32, `enabledExtensionCount` 48).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkInstanceCreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub p_application_info: *const VkApplicationInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
}

/// The `limits` member of `VkPhysicalDeviceProperties`, opaque here: the crate reads nothing in
/// it. Its C alignment is 8 (the limits contain 64-bit types), which is what places the fields
/// around it; the byte count (508) is header arithmetic on the recorded sizes:
/// `sizeof(VkPhysicalDeviceProperties)` is 824, `limits` begins at 296 and `sparseProperties`
/// follows at 804.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceLimitsOpaque([u32; 127]);

/// The `sparseProperties` member of `VkPhysicalDeviceProperties`, opaque here (five `VkBool32`s;
/// not read by this crate).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceSparsePropertiesOpaque([u32; 5]);

/// `VkPhysicalDeviceProperties` (824 bytes; offsets checked: `vendorID` 8, `deviceName` 20,
/// `pipelineCacheUUID` 276, `limits` 296). The 4-byte pad before `limits` is the C alignment of
/// the limits type at work; the explicit pad reproduces it with the opaque tail's natural
/// alignment of 4.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceProperties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: i32,
    pub device_name: [c_char; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE],
    pub pipeline_cache_uuid: [u8; VK_UUID_SIZE],
    pub __limits_pad: [u8; 4],
    pub limits: VkPhysicalDeviceLimitsOpaque,
    pub sparse_properties: VkPhysicalDeviceSparsePropertiesOpaque,
}

/// `VkPhysicalDeviceProperties2` (840 bytes): the `pNext` chain head of the probe's physical
/// device query, whose chain carries `VkPhysicalDeviceIDProperties` for the UUID match.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceProperties2 {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub properties: VkPhysicalDeviceProperties,
}

/// `VkPhysicalDeviceIDProperties` (64 bytes; offsets checked: `deviceUUID` 16, `deviceNodeMask`
/// 56, `deviceLUIDValid` 60).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceIDProperties {
    pub s_type: i32,
    pub p_next: *mut c_void,
    pub device_uuid: [u8; VK_UUID_SIZE],
    pub driver_uuid: [u8; VK_UUID_SIZE],
    pub device_luid: [u8; 8],
    pub device_node_mask: u32,
    pub device_luid_valid: u32,
}

/// `VkExtensionProperties` (260 bytes; `extensionName` at 0, `specVersion` at 256).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkExtensionProperties {
    pub extension_name: [c_char; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE],
    pub spec_version: u32,
}

/// `VkDeviceQueueCreateInfo` (40 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDeviceQueueCreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub p_queue_priorities: *const f32,
}

/// `VkDeviceCreateInfo` (72 bytes; offsets checked: `queueCreateInfoCount` 20,
/// `pQueueCreateInfos` 24, `enabledLayerCount` 32, `enabledExtensionCount` 48).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDeviceCreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_create_info_count: u32,
    pub p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
    pub p_enabled_features: *const c_void,
}

/// `VkExternalMemoryBufferCreateInfo` (24 bytes): the `pNext` of a buffer that declares the
/// handle types its memory will be exported as (the probe's `bec`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkExternalMemoryBufferCreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub handle_types: u32,
}

/// `VkBufferCreateInfo` (56 bytes; offsets checked: `size` 24, `usage` 32).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkBufferCreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharing_mode: i32,
    pub queue_family_index_count: u32,
    pub p_queue_family_indices: *const u32,
}

/// `VkMemoryRequirements` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VkMemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
}

/// `VkMemoryType` (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VkMemoryType {
    pub property_flags: u32,
    pub heap_index: u32,
}

/// `VkMemoryHeap` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VkMemoryHeap {
    pub size: u64,
    pub flags: u32,
}

/// `VkPhysicalDeviceMemoryProperties` (520 bytes; `memoryTypes` at 4, `memoryHeapCount` at 260,
/// `memoryHeaps` at 264 — the types array needs no pad, the heaps array is 8-aligned).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [VkMemoryType; VK_MAX_MEMORY_TYPES],
    pub memory_heap_count: u32,
    pub memory_heaps: [VkMemoryHeap; VK_MAX_MEMORY_HEAPS],
}

impl Default for VkPhysicalDeviceMemoryProperties {
    fn default() -> Self {
        Self {
            memory_type_count: 0,
            memory_types: [VkMemoryType::default(); VK_MAX_MEMORY_TYPES],
            memory_heap_count: 0,
            memory_heaps: [VkMemoryHeap::default(); VK_MAX_MEMORY_HEAPS],
        }
    }
}

/// `VkExportMemoryAllocateInfo` (24 bytes): the `pNext` that declares the memory exportable as the
/// given handle types (the probe's `exp`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkExportMemoryAllocateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub handle_types: u32,
}

/// `VkMemoryAllocateInfo` (32 bytes; offsets checked: `allocationSize` 16, `memoryTypeIndex` 24).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryAllocateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub allocation_size: u64,
    pub memory_type_index: u32,
}

/// `VkMemoryGetFdInfoKHR` (32 bytes): the argument of `vkGetMemoryFdKHR`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryGetFdInfoKHR {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub memory: VkDeviceMemory,
    pub handle_type: u32,
}

/// `VkCommandPoolCreateInfo` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkCommandPoolCreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
}

/// `VkCommandBufferAllocateInfo` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkCommandBufferAllocateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub command_pool: VkCommandPool,
    pub level: i32,
    pub command_buffer_count: u32,
}

/// `VkCommandBufferBeginInfo` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkCommandBufferBeginInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub p_inheritance_info: *const c_void,
}

/// `VkBufferCopy` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VkBufferCopy {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

/// `VkSubmitInfo` (72 bytes; offsets checked: `commandBufferCount` 40, `pCommandBuffers` 48).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkSubmitInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub wait_semaphore_count: u32,
    pub p_wait_semaphores: *const VkSemaphore,
    pub p_wait_dst_stage_mask: *const u32,
    pub command_buffer_count: u32,
    pub p_command_buffers: *const VkCommandBuffer,
    pub signal_semaphore_count: u32,
    pub p_signal_semaphores: *const VkSemaphore,
}

/// `VkFenceCreateInfo` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkFenceCreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub flags: u32,
}

pub type VkSemaphore = u64;

type PFN_vkCreateInstance = unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> c_int;
type PFN_vkDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
type PFN_vkEnumeratePhysicalDevices = unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> c_int;
type PFN_vkGetPhysicalDeviceProperties2 = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2);
type PFN_vkGetPhysicalDeviceMemoryProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
type PFN_vkGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type PFN_vkEnumerateDeviceExtensionProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *const c_char, *mut u32, *mut VkExtensionProperties) -> c_int;
type PFN_vkCreateDevice =
    unsafe extern "C" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> c_int;
type PFN_vkDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
type PFN_vkGetDeviceProcAddr = unsafe extern "C" fn(VkDevice, *const c_char) -> *const c_void;
type PFN_vkGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
type PFN_vkCreateCommandPool =
    unsafe extern "C" fn(VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> c_int;
type PFN_vkDestroyCommandPool = unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
type PFN_vkAllocateCommandBuffers =
    unsafe extern "C" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> c_int;
type PFN_vkFreeCommandBuffers = unsafe extern "C" fn(VkDevice, VkCommandPool, u32, *const VkCommandBuffer);
type PFN_vkBeginCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> c_int;
type PFN_vkEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> c_int;
type PFN_vkCmdCopyBuffer = unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy);
type PFN_vkQueueSubmit = unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> c_int;
type PFN_vkCreateBuffer =
    unsafe extern "C" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> c_int;
type PFN_vkDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
type PFN_vkGetBufferMemoryRequirements = unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type PFN_vkAllocateMemory =
    unsafe extern "C" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> c_int;
type PFN_vkFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
type PFN_vkBindBufferMemory = unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, u64) -> c_int;
type PFN_vkMapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, u64, u64, u32, *mut *mut c_void) -> c_int;
type PFN_vkUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
type PFN_vkCreateFence = unsafe extern "C" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> c_int;
type PFN_vkDestroyFence = unsafe extern "C" fn(VkDevice, VkFence, *const c_void);
type PFN_vkWaitForFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence, u32, u64) -> c_int;
type PFN_vkGetMemoryFdKHR = unsafe extern "C" fn(VkDevice, *const VkMemoryGetFdInfoKHR, *mut c_int) -> c_int;

/// The instance-level functions, dlsym'd from the loader (the loader exports a trampoline for each;
/// the probe's approach). `vkGetMemoryFdKHR` is deliberately not here: it is an extension function
/// and comes through `vkGetDeviceProcAddr` (the probe's rule), per device.
#[derive(Clone, Copy)]
struct InstanceFns {
    create_instance: PFN_vkCreateInstance,
    destroy_instance: PFN_vkDestroyInstance,
    enumerate_physical_devices: PFN_vkEnumeratePhysicalDevices,
    get_physical_device_properties2: PFN_vkGetPhysicalDeviceProperties2,
    get_physical_device_memory_properties: PFN_vkGetPhysicalDeviceMemoryProperties,
    get_physical_device_queue_family_properties: PFN_vkGetPhysicalDeviceQueueFamilyProperties,
    enumerate_device_extension_properties: PFN_vkEnumerateDeviceExtensionProperties,
    create_device: PFN_vkCreateDevice,
    destroy_device: PFN_vkDestroyDevice,
    get_device_proc_addr: PFN_vkGetDeviceProcAddr,
    get_device_queue: PFN_vkGetDeviceQueue,
    create_command_pool: PFN_vkCreateCommandPool,
    destroy_command_pool: PFN_vkDestroyCommandPool,
    allocate_command_buffers: PFN_vkAllocateCommandBuffers,
    free_command_buffers: PFN_vkFreeCommandBuffers,
    begin_command_buffer: PFN_vkBeginCommandBuffer,
    end_command_buffer: PFN_vkEndCommandBuffer,
    cmd_copy_buffer: PFN_vkCmdCopyBuffer,
    queue_submit: PFN_vkQueueSubmit,
    create_buffer: PFN_vkCreateBuffer,
    destroy_buffer: PFN_vkDestroyBuffer,
    get_buffer_memory_requirements: PFN_vkGetBufferMemoryRequirements,
    allocate_memory: PFN_vkAllocateMemory,
    free_memory: PFN_vkFreeMemory,
    bind_buffer_memory: PFN_vkBindBufferMemory,
    map_memory: PFN_vkMapMemory,
    unmap_memory: PFN_vkUnmapMemory,
    create_fence: PFN_vkCreateFence,
    destroy_fence: PFN_vkDestroyFence,
    wait_for_fences: PFN_vkWaitForFences,
}

/// The loaded Vulkan loader with one live instance, one per process.
pub struct Vulkan {
    /// The `dlopen` handle, kept for the life of the process (as the CUDA handle is).
    _handle: *mut c_void,
    instance: VkInstance,
    fns: InstanceFns,
}

// SAFETY: `Vulkan` holds an immutable dlopen handle, an immutable instance handle and immutable
// function pointers, all process-global; the Vulkan loader and the ICD are thread-safe, and the
// driver objects made through them belong to the devices that own them.
unsafe impl Send for Vulkan {}
unsafe impl Sync for Vulkan {}

static VULKAN: OnceLock<Result<Vulkan, MissingPrereq>> = OnceLock::new();

impl Vulkan {
    /// Loads the loader, provisions the ICD when the environment names no other, and creates the
    /// instance (1.2, retried at 1.1 as the probe retries), once per process.
    pub fn open() -> Result<&'static Vulkan, MissingPrereq> {
        VULKAN.get_or_init(open_once).as_ref().map_err(|e| e.clone())
    }

    fn check(&self, what: &str, rc: c_int) -> Result<(), VkError> {
        if rc == VK_SUCCESS {
            return Ok(());
        }
        Err(VkError {
            code: rc,
            what: what.to_string(),
        })
    }

    /// The physical device whose `deviceUUID` is `uuid`, matched the way the probe matches
    /// (`pdp_vk_find_pd`, itself VRAMShare's vramshare.cc 247-251): every physical device's
    /// `VkPhysicalDeviceIDProperties` in the `pNext` chain of `vkGetPhysicalDeviceProperties2`,
    /// compared byte for byte with the CUDA device's `cuDeviceGetUuid`.
    pub fn find_physical_device(&self, uuid: &Uuid) -> Result<VkPhysicalDevice, MissingPrereq> {
        let mut n = 0;
        self.check("vkEnumeratePhysicalDevices", unsafe {
            (self.fns.enumerate_physical_devices)(self.instance, &mut n, std::ptr::null_mut())
        })
        .map_err(MissingPrereq::Vulkan)?;
        let mut all = vec![std::ptr::null_mut(); n as usize];
        self.check("vkEnumeratePhysicalDevices", unsafe {
            (self.fns.enumerate_physical_devices)(self.instance, &mut n, all.as_mut_ptr())
        })
        .map_err(MissingPrereq::Vulkan)?;
        let mut any_uuid = false;
        for pd in all.into_iter().take(n as usize) {
            let mut id = VkPhysicalDeviceIDProperties {
                s_type: structure_type::PHYSICAL_DEVICE_ID_PROPERTIES,
                p_next: std::ptr::null_mut(),
                device_uuid: [0; VK_UUID_SIZE],
                driver_uuid: [0; VK_UUID_SIZE],
                device_luid: [0; 8],
                device_node_mask: 0,
                device_luid_valid: 0,
            };
            let mut p2 = VkPhysicalDeviceProperties2 {
                s_type: structure_type::PHYSICAL_DEVICE_PROPERTIES_2,
                p_next: &mut id as *mut _ as *mut c_void,
                // The properties are only read for nothing yet; zeroed plain data is the C idiom
                // the probe uses (`memset 0`), and the callee fills what the chain asks for.
                properties: unsafe { std::mem::zeroed() },
            };
            unsafe { (self.fns.get_physical_device_properties2)(pd, &mut p2) };
            any_uuid |= id.device_uuid != [0; VK_UUID_SIZE];
            if id.device_uuid == uuid.bytes {
                return Ok(pd);
            }
        }
        // All zero: no ICD was skipped and no driver mismatched — the loader answered the queries
        // from its properties2 emulation, which fills no IDs (Vulkan-Loader
        // `terminator_GetPhysicalDeviceProperties2`: an instance it does not take as 1.1 or
        // later, or without the capabilities extensions, leaves the chained
        // `VkPhysicalDeviceIDProperties` as the caller zeroed it). Said as its own refusal, so
        // the next reader looks at the instance, not the ICD.
        if !any_uuid {
            return Err(MissingPrereq::NoIcd(
                "every Vulkan physical device answered an all-zero deviceUUID: the loader \
                 emulated vkGetPhysicalDeviceProperties2 without filling the chained IDs, which \
                 it does when the instance was not taken as 1.1 or later (an apiVersion read as \
                 garbage or 1.0 — the application info must live across vkCreateInstance)"
                    .to_string(),
            ));
        }
        Err(MissingPrereq::NoIcd(
            "no Vulkan physical device has the UUID of the CUDA device (the NVIDIA ICD is not in \
             the loader's path, or its ICD library does not match the driver)"
                .to_string(),
        ))
    }

    /// The exporter device of the CUDA device whose UUID is `uuid`: the physical device found by
    /// UUID (`find_physical_device`, the probe's `pdp_vk_find_pd`), then a logical device with the
    /// two external-memory extensions, its queue, and the command pool the copies run on (the
    /// probe's `pdp_export_device`: a family with compute or graphics first, else any family with
    /// a queue). The device keeps the loader it was made from, which is the process-lifetime one.
    pub fn exporter_for_uuid(vk: &'static Vulkan, uuid: &Uuid) -> Result<ExporterDevice, MissingPrereq> {
        let pd = vk.find_physical_device(uuid)?;
        Vulkan::create_exporter_device(vk, pd)
    }

    /// A logical device of `pd` with the two external-memory extensions, its queue, and the
    /// command pool the copies run on. Private: `pd` is a raw handle only
    /// [`Vulkan::exporter_for_uuid`] hands over, from a device the loader itself enumerated.
    fn create_exporter_device(vk: &'static Vulkan, pd: VkPhysicalDevice) -> Result<ExporterDevice, MissingPrereq> {
        let families = vk.queue_family_properties(pd);
        let mut pick = None;
        for (i, family) in families.iter().enumerate() {
            if family.queue_count > 0 && family.queue_flags & (queue_flag::COMPUTE | queue_flag::GRAPHICS) != 0 {
                pick = Some(i as u32);
                break;
            }
        }
        let pick = match pick {
            Some(pick) => pick,
            None => families
                .iter()
                .position(|f| f.queue_count > 0)
                .map(|i| i as u32)
                .ok_or_else(|| {
                    MissingPrereq::Vulkan(VkError {
                        code: -1,
                        what: "no Vulkan queue family on the exporter device".to_string(),
                    })
                })?,
        };
        let priority = 1.0f32;
        let qci = VkDeviceQueueCreateInfo {
            s_type: structure_type::DEVICE_QUEUE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            queue_family_index: pick,
            queue_count: 1,
            p_queue_priorities: &priority,
        };
        let names = [
            CString::new(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME).expect("no interior nul"),
            CString::new(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME).expect("no interior nul"),
        ];
        let name_ptrs = [names[0].as_ptr(), names[1].as_ptr()];
        let dci = VkDeviceCreateInfo {
            s_type: structure_type::DEVICE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &qci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: std::ptr::null(),
            enabled_extension_count: name_ptrs.len() as u32,
            pp_enabled_extension_names: name_ptrs.as_ptr(),
            p_enabled_features: std::ptr::null(),
        };
        let mut dev = std::ptr::null_mut();
        vk.check("vkCreateDevice", unsafe {
            (vk.fns.create_device)(pd, &dci, std::ptr::null(), &mut dev)
        })
        .map_err(MissingPrereq::Vulkan)?;
        let mut queue = std::ptr::null_mut();
        unsafe { (vk.fns.get_device_queue)(dev, pick, 0, &mut queue) };
        let mut pool = 0;
        let pci = VkCommandPoolCreateInfo {
            s_type: structure_type::COMMAND_POOL_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            queue_family_index: pick,
        };
        vk.check("vkCreateCommandPool", unsafe {
            (vk.fns.create_command_pool)(dev, &pci, std::ptr::null(), &mut pool)
        })
        .map_err(MissingPrereq::Vulkan)?;
        let cname = CString::new("vkGetMemoryFdKHR").expect("no interior nul");
        let get_memory_fd = unsafe { (vk.fns.get_device_proc_addr)(dev, cname.as_ptr()) };
        if get_memory_fd.is_null() {
            return Err(MissingPrereq::Vulkan(VkError {
                code: -1,
                what: "vkGetMemoryFdKHR is not in the device's proc addrs".to_string(),
            }));
        }
        let get_memory_fd: PFN_vkGetMemoryFdKHR =
            unsafe { std::mem::transmute_copy::<*const c_void, PFN_vkGetMemoryFdKHR>(&get_memory_fd) };
        Ok(ExporterDevice {
            vk,
            pd,
            dev,
            queue,
            queue_family: pick,
            pool,
            get_memory_fd,
        })
    }

    /// The queue family properties of a physical device the loader enumerated (private: the
    /// public queries live on [`ExporterDevice`], whose handle this module validated).
    fn queue_family_properties(&self, pd: VkPhysicalDevice) -> Vec<VkQueueFamilyProperties> {
        let mut n = 0;
        unsafe { (self.fns.get_physical_device_queue_family_properties)(pd, &mut n, std::ptr::null_mut()) };
        let mut all = vec![VkQueueFamilyProperties::default(); n as usize];
        unsafe { (self.fns.get_physical_device_queue_family_properties)(pd, &mut n, all.as_mut_ptr()) };
        all.into_iter().take(n as usize).collect()
    }

    /// Destroys the instance. The process-lifetime static is never dropped on its own; this is for
    /// explicit teardown.
    pub fn destroy_instance(&self) {
        unsafe { (self.fns.destroy_instance)(self.instance, std::ptr::null()) };
    }
}

/// The instance create info that borrows the caller's `app`: `p_application_info` names the
/// caller's own memory and must stay valid across `vkCreateInstance`, which reads `apiVersion`
/// through it (`open_once` keeps `app` in its frame for both attempts). Kept a function so the
/// pointer discipline has one home and a test.
fn instance_create_info(app: &VkApplicationInfo) -> VkInstanceCreateInfo {
    VkInstanceCreateInfo {
        s_type: structure_type::INSTANCE_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        p_application_info: app,
        enabled_layer_count: 0,
        pp_enabled_layer_names: std::ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: std::ptr::null(),
    }
}

fn open_once() -> Result<Vulkan, MissingPrereq> {
    let name = CString::new("libvulkan.so.1").expect("no interior nul");
    let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        return Err(MissingPrereq::NoVulkanLoader(format!(
            "the Vulkan loader does not load (dlopen libvulkan.so.1: {})",
            crate::cuda::dl_error()
        )));
    }
    // The NVIDIA ICD before the instance: the loader reads the manifest list when the instance is
    // created.
    ensure_icd()?;
    let fns = InstanceFns {
        create_instance: unsafe { vk_sym(handle, "vkCreateInstance")? },
        destroy_instance: unsafe { vk_sym(handle, "vkDestroyInstance")? },
        enumerate_physical_devices: unsafe { vk_sym(handle, "vkEnumeratePhysicalDevices")? },
        get_physical_device_properties2: unsafe { vk_sym(handle, "vkGetPhysicalDeviceProperties2")? },
        get_physical_device_memory_properties: unsafe { vk_sym(handle, "vkGetPhysicalDeviceMemoryProperties")? },
        get_physical_device_queue_family_properties: unsafe {
            vk_sym(handle, "vkGetPhysicalDeviceQueueFamilyProperties")?
        },
        enumerate_device_extension_properties: unsafe { vk_sym(handle, "vkEnumerateDeviceExtensionProperties")? },
        create_device: unsafe { vk_sym(handle, "vkCreateDevice")? },
        destroy_device: unsafe { vk_sym(handle, "vkDestroyDevice")? },
        get_device_proc_addr: unsafe { vk_sym(handle, "vkGetDeviceProcAddr")? },
        get_device_queue: unsafe { vk_sym(handle, "vkGetDeviceQueue")? },
        create_command_pool: unsafe { vk_sym(handle, "vkCreateCommandPool")? },
        destroy_command_pool: unsafe { vk_sym(handle, "vkDestroyCommandPool")? },
        allocate_command_buffers: unsafe { vk_sym(handle, "vkAllocateCommandBuffers")? },
        free_command_buffers: unsafe { vk_sym(handle, "vkFreeCommandBuffers")? },
        begin_command_buffer: unsafe { vk_sym(handle, "vkBeginCommandBuffer")? },
        end_command_buffer: unsafe { vk_sym(handle, "vkEndCommandBuffer")? },
        cmd_copy_buffer: unsafe { vk_sym(handle, "vkCmdCopyBuffer")? },
        queue_submit: unsafe { vk_sym(handle, "vkQueueSubmit")? },
        create_buffer: unsafe { vk_sym(handle, "vkCreateBuffer")? },
        destroy_buffer: unsafe { vk_sym(handle, "vkDestroyBuffer")? },
        get_buffer_memory_requirements: unsafe { vk_sym(handle, "vkGetBufferMemoryRequirements")? },
        allocate_memory: unsafe { vk_sym(handle, "vkAllocateMemory")? },
        free_memory: unsafe { vk_sym(handle, "vkFreeMemory")? },
        bind_buffer_memory: unsafe { vk_sym(handle, "vkBindBufferMemory")? },
        map_memory: unsafe { vk_sym(handle, "vkMapMemory")? },
        unmap_memory: unsafe { vk_sym(handle, "vkUnmapMemory")? },
        create_fence: unsafe { vk_sym(handle, "vkCreateFence")? },
        destroy_fence: unsafe { vk_sym(handle, "vkDestroyFence")? },
        wait_for_fences: unsafe { vk_sym(handle, "vkWaitForFences")? },
    };
    let app_name = CString::new("volta-forever-vf-xgpu").expect("no interior nul");
    // The application info lives in this frame for both attempts: `vkCreateInstance` reads
    // `apiVersion` through `p_application_info`, and what it reads decides whether the physical
    // device queries of `find_physical_device` reach the ICD or the loader's emulation. The
    // earlier form built the struct inside a closure and returned a raw pointer into the
    // closure's dead frame; the loader then read a garbage `apiVersion` (below 1.1), emulated
    // `vkGetPhysicalDeviceProperties2` with `vkGetPhysicalDeviceProperties`, and filled no
    // `VkPhysicalDeviceIDProperties` — every deviceUUID stayed zero and nothing matched
    // (evidenced 2026-12-05 on the failing GPU tests, loader 1.4.309
    // `terminator_GetPhysicalDeviceProperties2`). The probe keeps `ai` in its caller's frame and
    // mutates `ai.apiVersion` on the retry; so does this.
    let mut app = VkApplicationInfo {
        s_type: structure_type::APPLICATION_INFO,
        p_next: std::ptr::null(),
        p_application_name: app_name.as_ptr(),
        application_version: 1,
        p_engine_name: std::ptr::null(),
        engine_version: 0,
        api_version: VK_API_VERSION_1_2,
    };
    let mut ici = instance_create_info(&app);
    let mut instance = std::ptr::null_mut();
    let mut rc = unsafe { (fns.create_instance)(&ici, std::ptr::null(), &mut instance) };
    if rc != VK_SUCCESS {
        // The probe's retry: an instance of 1.2 when the ICD is older, at 1.1 (the probe's
        // `ai.apiVersion = VK_API_VERSION_1_1` on the same live struct). The create info is
        // derived from the mutated `app` again: the same address, the new apiVersion.
        app.api_version = VK_API_VERSION_1_1;
        ici = instance_create_info(&app);
        rc = unsafe { (fns.create_instance)(&ici, std::ptr::null(), &mut instance) };
    }
    if rc != VK_SUCCESS {
        return Err(MissingPrereq::Vulkan(VkError {
            code: rc,
            what: "vkCreateInstance (the NVIDIA ICD is not discoverable; VK_LOADER_DEBUG=all says why)".to_string(),
        }));
    }
    Ok(Vulkan {
        _handle: handle,
        instance,
        fns,
    })
}

/// The address of a symbol of the loaded loader, as a function pointer.
unsafe fn vk_sym<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, MissingPrereq> {
    let address = unsafe {
        let cname = CString::new(name).expect("no interior nul");
        libc::dlsym(handle, cname.as_ptr())
    };
    if address.is_null() {
        return Err(MissingPrereq::NoVulkanLoader(format!(
            "the symbol {name} is absent from the loaded libvulkan.so.1"
        )));
    }
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&address) })
}

/// Provisions the NVIDIA ICD manifest when the environment names no other: writes the json into
/// `$VOLTA_FOREVER_HOME`/vf-xgpu-cache (else the system temporary directory), and sets
/// `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` to it. The override semantics, honestly: this adds the
/// NVIDIA ICD only, and only when neither variable is set; a user-set value is respected by doing
/// nothing (the loader consults `VK_DRIVER_FILES` first, then the older `VK_ICD_FILENAMES`).
/// Answers the manifest path when it was written, `None` when the environment already names ICDs.
pub fn ensure_icd() -> Result<Option<std::path::PathBuf>, MissingPrereq> {
    for var in ["VK_DRIVER_FILES", "VK_ICD_FILENAMES"] {
        if std::env::var_os(var).is_some_and(|v| !v.is_empty()) {
            return Ok(None);
        }
    }
    let dir = icd_dir()?;
    std::fs::create_dir_all(&dir).map_err(|e| {
        MissingPrereq::NoIcd(format!(
            "cannot create {} for the NVIDIA ICD manifest: {e}",
            dir.display()
        ))
    })?;
    let path = dir.join("nvidia_icd.json");
    // Write by rename, so a concurrent reader never sees a partial json.
    let tmp = dir.join(format!("nvidia_icd.json.tmp.{}", std::process::id()));
    std::fs::write(&tmp, NVIDIA_ICD_JSON)
        .map_err(|e| MissingPrereq::NoIcd(format!("cannot write {}: {e}", tmp.display())))?;
    std::fs::rename(&tmp, &path)
        .map_err(|e| MissingPrereq::NoIcd(format!("cannot put the NVIDIA ICD manifest at {}: {e}", path.display())))?;
    let cpath = CString::new(path.to_string_lossy().as_bytes()).expect("no interior nul");
    // SAFETY: process state of this crate's own start-up, before any Vulkan loader call; libc's
    // setenv, with overwrite.
    unsafe {
        libc::setenv(c"VK_DRIVER_FILES".as_ptr(), cpath.as_ptr(), 1);
        libc::setenv(c"VK_ICD_FILENAMES".as_ptr(), cpath.as_ptr(), 1);
    }
    Ok(Some(path))
}

/// Where the ICD manifest goes: under `VOLTA_FOREVER_HOME` when the launcher's environment names
/// one, else the system temporary directory.
fn icd_dir() -> Result<std::path::PathBuf, MissingPrereq> {
    match std::env::var_os("VOLTA_FOREVER_HOME") {
        Some(home) if !home.is_empty() => Ok(std::path::PathBuf::from(home).join("vf-xgpu-cache")),
        _ => Ok(std::env::temp_dir().join("vf-xgpu-cache")),
    }
}

/// One logical Vulkan device of the exporter GPU, with its queue and the command pool the copies
/// run on. The windows of one (exporter, peer) pair are exported and staged through it; it is kept
/// for the life of those windows and destroys its device when dropped (the probe keeps one such
/// device per window, `struct pdp_vk_window`).
pub struct ExporterDevice {
    vk: &'static Vulkan,
    pd: VkPhysicalDevice,
    dev: VkDevice,
    queue: VkQueue,
    queue_family: u32,
    pool: VkCommandPool,
    /// `vkGetMemoryFdKHR`, from the device's own proc addrs: an extension function is taken the
    /// way the probe takes it, through `vkGetDeviceProcAddr`, not dlsym.
    get_memory_fd: PFN_vkGetMemoryFdKHR,
}

impl Drop for ExporterDevice {
    fn drop(&mut self) {
        unsafe { (self.vk.fns.destroy_command_pool)(self.dev, self.pool, std::ptr::null()) };
        unsafe { (self.vk.fns.destroy_device)(self.dev, std::ptr::null()) };
    }
}

impl ExporterDevice {
    /// The physical device this device was created from.
    pub fn physical_device(&self) -> VkPhysicalDevice {
        self.pd
    }

    /// The names of the device extensions the exporter's physical device offers.
    pub fn device_extensions(&self) -> Result<Vec<String>, VkError> {
        let mut n = 0;
        self.vk.check("vkEnumerateDeviceExtensionProperties", unsafe {
            (self.vk.fns.enumerate_device_extension_properties)(self.pd, std::ptr::null(), &mut n, std::ptr::null_mut())
        })?;
        let mut all = vec![
            VkExtensionProperties {
                extension_name: [0 as c_char; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE],
                spec_version: 0
            };
            n as usize
        ];
        self.vk.check("vkEnumerateDeviceExtensionProperties", unsafe {
            (self.vk.fns.enumerate_device_extension_properties)(self.pd, std::ptr::null(), &mut n, all.as_mut_ptr())
        })?;
        Ok(all
            .into_iter()
            .take(n as usize)
            .map(|e| {
                let bytes = unsafe { std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) };
                bytes.to_string_lossy().into_owned()
            })
            .collect())
    }

    /// The memory properties of the exporter's physical device (the memory-type tables the
    /// window and the staging buffers pick from).
    pub fn memory_properties(&self) -> VkPhysicalDeviceMemoryProperties {
        let mut mp = VkPhysicalDeviceMemoryProperties::default();
        unsafe { (self.vk.fns.get_physical_device_memory_properties)(self.pd, &mut mp) };
        mp
    }

    /// The queue family the queue and the command pool were made from.
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// Exports a window of `bytes` video memory as a dma-buf fd: the buffer with its export
    /// declaration (`VkExternalMemoryBufferCreateInfo`), a DEVICE_LOCAL memory type that is not
    /// HOST_VISIBLE (else any DEVICE_LOCAL; the probe's `pickType` port), the export chained into
    /// the allocation (`VkExportMemoryAllocateInfo`), and the fd through `vkGetMemoryFdKHR`
    /// (`pdp_export_window`). The driver offers the two extensions only to a process that can open
    /// the GPU's render node; their absence is the stock-module or render-group case, said as the
    /// missing prerequisite it is.
    pub fn export_window(&self, bytes: u64) -> Result<WindowExport, MissingPrereq> {
        let extensions = self.device_extensions().map_err(MissingPrereq::Vulkan)?;
        let has_fd = extensions.iter().any(|n| n == VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        let has_dma = extensions
            .iter()
            .any(|n| n == VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
        if !has_fd || !has_dma {
            return Err(MissingPrereq::NoPatchedModule(format!(
                "the Vulkan driver of this device offers no dma-buf export \
                 (VK_KHR_external_memory_fd {}, VK_EXT_external_memory_dma_buf {}): the stock \
                 nvidia_drm is in use, the peer_vidmem_dmabuf option is off, or this process \
                 cannot open the GPU's render node",
                yes_no(has_fd),
                yes_no(has_dma)
            )));
        }
        let bec = VkExternalMemoryBufferCreateInfo {
            s_type: structure_type::EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            p_next: std::ptr::null(),
            handle_types: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let bci = VkBufferCreateInfo {
            s_type: structure_type::BUFFER_CREATE_INFO,
            p_next: &bec as *const _ as *const c_void,
            flags: 0,
            size: bytes,
            usage: buffer_usage::TRANSFER_SRC | buffer_usage::TRANSFER_DST,
            sharing_mode: 0, // VK_SHARING_MODE_EXCLUSIVE
            queue_family_index_count: 0,
            p_queue_family_indices: std::ptr::null(),
        };
        let mut buffer = 0;
        self.vk
            .check("vkCreateBuffer", unsafe {
                (self.vk.fns.create_buffer)(self.dev, &bci, std::ptr::null(), &mut buffer)
            })
            .map_err(MissingPrereq::Vulkan)?;
        let mut requirements = VkMemoryRequirements::default();
        unsafe { (self.vk.fns.get_buffer_memory_requirements)(self.dev, buffer, &mut requirements) };
        let properties = self.memory_properties();
        // DEVICE_LOCAL and not HOST_VISIBLE first, else DEVICE_LOCAL (vramshare.cc pickType).
        let mut type_any_local = None;
        let mut memory_type = None;
        let offered = properties
            .memory_types
            .iter()
            .enumerate()
            .take(properties.memory_type_count as usize);
        for (i, memory_type_of) in offered {
            if requirements.memory_type_bits & (1u32 << i as u32) == 0 {
                continue;
            }
            let flags = memory_type_of.property_flags;
            if flags & memory_property::DEVICE_LOCAL != 0 {
                if type_any_local.is_none() {
                    type_any_local = Some(i as u32);
                }
                if flags & memory_property::HOST_VISIBLE == 0 && memory_type.is_none() {
                    memory_type = Some(i as u32);
                }
            }
        }
        let memory_type = memory_type.or(type_any_local).ok_or_else(|| {
            MissingPrereq::Vulkan(VkError {
                code: -1,
                what: "no DEVICE_LOCAL memory type for the export buffer".to_string(),
            })
        })?;
        let exp = VkExportMemoryAllocateInfo {
            s_type: structure_type::EXPORT_MEMORY_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            handle_types: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let mai = VkMemoryAllocateInfo {
            s_type: structure_type::MEMORY_ALLOCATE_INFO,
            p_next: &exp as *const _ as *const c_void,
            allocation_size: requirements.size,
            memory_type_index: memory_type,
        };
        let mut memory = 0;
        self.vk
            .check("vkAllocateMemory", unsafe {
                (self.vk.fns.allocate_memory)(self.dev, &mai, std::ptr::null(), &mut memory)
            })
            .map_err(|e| {
                let _ = self.destroy_buffer(buffer);
                MissingPrereq::Vulkan(e)
            })?;
        if let Err(e) = self
            .vk
            .check("vkBindBufferMemory", unsafe {
                (self.vk.fns.bind_buffer_memory)(self.dev, buffer, memory, 0)
            })
            .map_err(MissingPrereq::Vulkan)
        {
            let _ = self.destroy_memory(memory);
            let _ = self.destroy_buffer(buffer);
            return Err(e);
        }
        let gfi = VkMemoryGetFdInfoKHR {
            s_type: structure_type::MEMORY_GET_FD_INFO_KHR,
            p_next: std::ptr::null(),
            memory,
            handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let mut fd = -1;
        if let Err(e) = self
            .vk
            .check("vkGetMemoryFdKHR", unsafe {
                (self.get_memory_fd)(self.dev, &gfi, &mut fd)
            })
            .map_err(MissingPrereq::Vulkan)
        {
            let _ = self.destroy_memory(memory);
            let _ = self.destroy_buffer(buffer);
            return Err(e);
        }
        Ok(WindowExport {
            fd,
            bytes: bytes as usize,
            buffer,
            memory,
        })
    }

    /// Destroys a window's buffer and memory, and closes its dma-buf fd. Call this only after
    /// every CUDA alias of the fd is released (the probe releases the aliases first,
    /// `pdp_release_window`).
    pub fn destroy_window(&self, window: &mut WindowExport) {
        if window.buffer != 0 {
            let _ = self.destroy_buffer(window.buffer);
            window.buffer = 0;
        }
        if window.memory != 0 {
            let _ = self.destroy_memory(window.memory);
            window.memory = 0;
        }
        if window.fd >= 0 {
            unsafe { libc::close(window.fd) };
            window.fd = -1;
        }
    }

    fn destroy_buffer(&self, buffer: VkBuffer) -> Result<(), VkError> {
        unsafe { (self.vk.fns.destroy_buffer)(self.dev, buffer, std::ptr::null()) };
        Ok(())
    }

    fn destroy_memory(&self, memory: VkDeviceMemory) -> Result<(), VkError> {
        unsafe { (self.vk.fns.free_memory)(self.dev, memory, std::ptr::null()) };
        Ok(())
    }

    /// A HOST_VISIBLE, HOST_COHERENT staging buffer of `bytes`, mapped (the probe's
    /// `pdp_vk_stage_alloc`; the reference requires HOST_VISIBLE|HOST_COHERENT too, no fallback).
    /// Free it with [`ExporterDevice::stage_free`], which unmaps, destroys the buffer and frees
    /// the memory, in that order.
    pub fn stage_alloc(&self, bytes: u64) -> Result<Stage, VkError> {
        let bci = VkBufferCreateInfo {
            s_type: structure_type::BUFFER_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            size: bytes,
            usage: buffer_usage::TRANSFER_SRC | buffer_usage::TRANSFER_DST,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: std::ptr::null(),
        };
        let mut buffer = 0;
        self.vk.check("vkCreateBuffer", unsafe {
            (self.vk.fns.create_buffer)(self.dev, &bci, std::ptr::null(), &mut buffer)
        })?;
        let mut requirements = VkMemoryRequirements::default();
        unsafe { (self.vk.fns.get_buffer_memory_requirements)(self.dev, buffer, &mut requirements) };
        let properties = self.memory_properties();
        let mut memory_type = None;
        let offered = properties
            .memory_types
            .iter()
            .enumerate()
            .take(properties.memory_type_count as usize);
        for (i, memory_type_of) in offered {
            if requirements.memory_type_bits & (1u32 << i as u32) == 0 {
                continue;
            }
            let flags = memory_type_of.property_flags;
            if flags & memory_property::HOST_VISIBLE != 0 && flags & memory_property::HOST_COHERENT != 0 {
                memory_type = Some(i as u32);
                break;
            }
        }
        let Some(memory_type) = memory_type else {
            self.destroy_buffer(buffer)?;
            return Err(VkError {
                code: -1,
                what: "no HOST_VISIBLE HOST_COHERENT memory type".to_string(),
            });
        };
        let mai = VkMemoryAllocateInfo {
            s_type: structure_type::MEMORY_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            allocation_size: requirements.size,
            memory_type_index: memory_type,
        };
        let mut memory = 0;
        let allocated = self.vk.check("vkAllocateMemory", unsafe {
            (self.vk.fns.allocate_memory)(self.dev, &mai, std::ptr::null(), &mut memory)
        });
        if let Err(e) = allocated {
            self.destroy_buffer(buffer)?;
            return Err(e);
        }
        let bound = self.vk.check("vkBindBufferMemory", unsafe {
            (self.vk.fns.bind_buffer_memory)(self.dev, buffer, memory, 0)
        });
        if let Err(e) = bound {
            // Best effort on the failure path: the memory may never have been bound.
            let _ = self.destroy_memory(memory);
            self.destroy_buffer(buffer)?;
            return Err(e);
        }
        let mut mapped = std::ptr::null_mut();
        let mapping = self.vk.check("vkMapMemory", unsafe {
            (self.vk.fns.map_memory)(self.dev, memory, 0, bytes, 0, &mut mapped)
        });
        if let Err(e) = mapping {
            let _ = self.destroy_memory(memory);
            self.destroy_buffer(buffer)?;
            return Err(e);
        }
        Ok(Stage {
            buffer,
            memory,
            mapped,
            bytes: bytes as usize,
        })
    }

    /// Frees a staging buffer made by [`ExporterDevice::stage_alloc`] (the probe's
    /// `pdp_vk_stage_free`).
    pub fn stage_free(&self, stage: &mut Stage) {
        if !stage.mapped.is_null() {
            unsafe { (self.vk.fns.unmap_memory)(self.dev, stage.memory) };
            stage.mapped = std::ptr::null_mut();
        }
        if stage.buffer != 0 {
            unsafe { (self.vk.fns.destroy_buffer)(self.dev, stage.buffer, std::ptr::null()) };
            stage.buffer = 0;
        }
        if stage.memory != 0 {
            unsafe { (self.vk.fns.free_memory)(self.dev, stage.memory, std::ptr::null()) };
            stage.memory = 0;
        }
    }

    /// One buffer-to-buffer copy on the device's queue, waited for (the probe's `pdp_vk_copy`:
    /// a one-time primary command buffer, a fence, submit, wait, and the buffer freed again).
    pub fn copy_buffer(&self, src: VkBuffer, dst: VkBuffer, bytes: u64) -> Result<(), VkError> {
        let ai = VkCommandBufferAllocateInfo {
            s_type: structure_type::COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            command_pool: self.pool,
            level: COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        let mut cb = std::ptr::null_mut();
        self.vk.check("vkAllocateCommandBuffers", unsafe {
            (self.vk.fns.allocate_command_buffers)(self.dev, &ai, &mut cb)
        })?;
        let freed = |this: &Self, cb: VkCommandBuffer| unsafe {
            (this.vk.fns.free_command_buffers)(this.dev, this.pool, 1, &cb)
        };
        let bi = VkCommandBufferBeginInfo {
            s_type: structure_type::COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: command_usage::ONE_TIME_SUBMIT,
            p_inheritance_info: std::ptr::null(),
        };
        let mut rc = self.vk.check("vkBeginCommandBuffer", unsafe {
            (self.vk.fns.begin_command_buffer)(cb, &bi)
        });
        if rc.is_ok() {
            let region = [VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: bytes,
            }];
            unsafe { (self.vk.fns.cmd_copy_buffer)(cb, src, dst, 1, region.as_ptr()) };
            rc = self
                .vk
                .check("vkEndCommandBuffer", unsafe { (self.vk.fns.end_command_buffer)(cb) });
        }
        if rc.is_ok() {
            let fci = VkFenceCreateInfo {
                s_type: structure_type::FENCE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
            };
            let mut fence = 0;
            rc = self.vk.check("vkCreateFence", unsafe {
                (self.vk.fns.create_fence)(self.dev, &fci, std::ptr::null(), &mut fence)
            });
            if rc.is_ok() {
                let buffers = [cb];
                let si = VkSubmitInfo {
                    s_type: structure_type::SUBMIT_INFO,
                    p_next: std::ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: std::ptr::null(),
                    p_wait_dst_stage_mask: std::ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: buffers.as_ptr(),
                    signal_semaphore_count: 0,
                    p_signal_semaphores: std::ptr::null(),
                };
                rc = self.vk.check("vkQueueSubmit", unsafe {
                    (self.vk.fns.queue_submit)(self.queue, 1, &si, fence)
                });
                if rc.is_ok() {
                    rc = self.vk.check("vkWaitForFences", unsafe {
                        (self.vk.fns.wait_for_fences)(self.dev, 1, &fence, VK_TRUE, u64::MAX)
                    });
                }
                unsafe { (self.vk.fns.destroy_fence)(self.dev, fence, std::ptr::null()) };
            }
        }
        freed(self, cb);
        rc
    }
}

/// A window exported as a dma-buf: the fd and the Vulkan buffer and memory behind it, until
/// [`ExporterDevice::destroy_window`] frees them. The buffer is the exporter's native view of the
/// window: the exporter fills and checks its window through it with staging copies (the probe's
/// `pdp_window_upload` and `pdp_window_readback`), as the reference does.
pub struct WindowExport {
    /// The dma-buf fd, owned; CUDA takes it over on each import only while the object lives, and
    /// the fd itself stays this crate's to close.
    pub fd: i32,
    /// The usable bytes (the buffer's requested size).
    pub bytes: usize,
    /// The window's buffer on the exporter's device.
    pub buffer: VkBuffer,
    /// The DEVICE_LOCAL memory behind the buffer, exported as the dma-buf.
    pub memory: VkDeviceMemory,
}

impl Drop for WindowExport {
    fn drop(&mut self) {
        // A safety net for a forgotten destroy_window: the fd, at least, is closed (the Vulkan
        // objects are the device's to free, and the device may already be gone when this runs
        // last; the explicit `destroy_window` is the real teardown, the probe's release order).
        if self.fd >= 0 {
            unsafe { libc::close(self.fd) };
            self.fd = -1;
        }
    }
}

/// A HOST_VISIBLE staging buffer and its mapping (the probe's `struct pdp_vk_stage`). Free it
/// with [`ExporterDevice::stage_free`].
pub struct Stage {
    /// The staging buffer, the source or destination of a [`ExporterDevice::copy_buffer`].
    pub buffer: VkBuffer,
    /// The HOST_VISIBLE memory behind it.
    pub memory: VkDeviceMemory,
    mapped: *mut c_void,
    bytes: usize,
}

impl Stage {
    /// The mapped bytes, to write the pattern into or read it out of (HOST_COHERENT, so the
    /// writes are visible to the device without a flush). The `&mut self` is the one-writer-at-a-
    /// time rule of any mapped allocation, in the type.
    pub fn mapped_slice(&mut self) -> &mut [u8] {
        // SAFETY: the mapping covers `self.bytes` bytes for the whole life of this `Stage`, and
        // the borrow of `self` keeps the slice exclusively held while it is out.
        unsafe { std::slice::from_raw_parts_mut(self.mapped.cast(), self.bytes) }
    }
}

fn yes_no(yes: bool) -> &'static str {
    if yes { "yes" } else { "NO" }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The struct layouts equal the C sizes and offsets recorded on 2026-12-05 by compiling
    /// `/usr/include/vulkan/vulkan_core.h` of libvulkan-dev 1.4.309 with gcc 14.2.0 (see the
    /// module comment): the numbers are the recorded values, and where a size is derived instead,
    /// the header arithmetic it follows is cited in the field comment.
    #[test]
    fn struct_layouts_match_the_recorded_header_sizes() {
        assert_eq!(size_of::<VkApplicationInfo>(), 48);
        assert_eq!(std::mem::offset_of!(VkApplicationInfo, p_application_name), 16);
        assert_eq!(std::mem::offset_of!(VkApplicationInfo, application_version), 24);
        assert_eq!(std::mem::offset_of!(VkApplicationInfo, engine_version), 40);
        assert_eq!(std::mem::offset_of!(VkApplicationInfo, api_version), 44);

        assert_eq!(size_of::<VkInstanceCreateInfo>(), 64);
        assert_eq!(std::mem::offset_of!(VkInstanceCreateInfo, p_application_info), 24);
        assert_eq!(std::mem::offset_of!(VkInstanceCreateInfo, enabled_extension_count), 48);

        assert_eq!(size_of::<VkPhysicalDeviceProperties2>(), 840);
        assert_eq!(size_of::<VkPhysicalDeviceProperties>(), 824);
        assert_eq!(std::mem::offset_of!(VkPhysicalDeviceProperties, vendor_id), 8);
        assert_eq!(std::mem::offset_of!(VkPhysicalDeviceProperties, device_name), 20);
        assert_eq!(
            std::mem::offset_of!(VkPhysicalDeviceProperties, pipeline_cache_uuid),
            276
        );
        assert_eq!(std::mem::offset_of!(VkPhysicalDeviceProperties, limits), 296);
        assert_eq!(size_of::<VkPhysicalDeviceIDProperties>(), 64);
        assert_eq!(std::mem::offset_of!(VkPhysicalDeviceIDProperties, device_uuid), 16);
        assert_eq!(std::mem::offset_of!(VkPhysicalDeviceIDProperties, device_node_mask), 56);
        assert_eq!(
            std::mem::offset_of!(VkPhysicalDeviceIDProperties, device_luid_valid),
            60
        );

        assert_eq!(size_of::<VkDeviceQueueCreateInfo>(), 40);
        assert_eq!(size_of::<VkDeviceCreateInfo>(), 72);
        assert_eq!(std::mem::offset_of!(VkDeviceCreateInfo, p_queue_create_infos), 24);
        assert_eq!(std::mem::offset_of!(VkDeviceCreateInfo, pp_enabled_extension_names), 56);

        assert_eq!(size_of::<VkBufferCreateInfo>(), 56);
        assert_eq!(std::mem::offset_of!(VkBufferCreateInfo, size), 24);
        assert_eq!(std::mem::offset_of!(VkBufferCreateInfo, usage), 32);
        assert_eq!(size_of::<VkExternalMemoryBufferCreateInfo>(), 24);
        assert_eq!(size_of::<VkMemoryRequirements>(), 24);

        assert_eq!(size_of::<VkMemoryAllocateInfo>(), 32);
        assert_eq!(std::mem::offset_of!(VkMemoryAllocateInfo, allocation_size), 16);
        assert_eq!(size_of::<VkExportMemoryAllocateInfo>(), 24);
        assert_eq!(size_of::<VkMemoryGetFdInfoKHR>(), 32);

        assert_eq!(size_of::<VkPhysicalDeviceMemoryProperties>(), 520);
        assert_eq!(std::mem::offset_of!(VkPhysicalDeviceMemoryProperties, memory_types), 4);
        assert_eq!(
            std::mem::offset_of!(VkPhysicalDeviceMemoryProperties, memory_heap_count),
            260
        );
        assert_eq!(
            std::mem::offset_of!(VkPhysicalDeviceMemoryProperties, memory_heaps),
            264
        );
        assert_eq!(size_of::<VkMemoryType>(), 8);
        assert_eq!(size_of::<VkMemoryHeap>(), 16);
        assert_eq!(size_of::<VkExtensionProperties>(), 260);
        assert_eq!(std::mem::offset_of!(VkExtensionProperties, spec_version), 256);
        assert_eq!(size_of::<VkQueueFamilyProperties>(), 24);

        assert_eq!(size_of::<VkCommandPoolCreateInfo>(), 24);
        assert_eq!(size_of::<VkCommandBufferAllocateInfo>(), 32);
        assert_eq!(size_of::<VkCommandBufferBeginInfo>(), 32);
        assert_eq!(size_of::<VkBufferCopy>(), 24);
        assert_eq!(size_of::<VkSubmitInfo>(), 72);
        assert_eq!(std::mem::offset_of!(VkSubmitInfo, p_command_buffers), 48);
        assert_eq!(size_of::<VkFenceCreateInfo>(), 24);
    }

    /// The enumerator values, as the header has them (checked 2026-12-05): the dma-buf handle type
    /// is 0x200 — the value the export declaration, the allocation chain and the fd request all
    /// carry; the sTypes of the `pNext` chains and the transfer bits the copy uses.
    #[test]
    fn enumerator_values_match_the_recorded_header_values() {
        assert_eq!(VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, 0x200);
        assert_eq!(structure_type::APPLICATION_INFO, 0);
        assert_eq!(structure_type::INSTANCE_CREATE_INFO, 1);
        assert_eq!(structure_type::DEVICE_QUEUE_CREATE_INFO, 2);
        assert_eq!(structure_type::DEVICE_CREATE_INFO, 3);
        assert_eq!(structure_type::SUBMIT_INFO, 4);
        assert_eq!(structure_type::MEMORY_ALLOCATE_INFO, 5);
        assert_eq!(structure_type::FENCE_CREATE_INFO, 8);
        assert_eq!(structure_type::BUFFER_CREATE_INFO, 12);
        assert_eq!(structure_type::COMMAND_POOL_CREATE_INFO, 39);
        assert_eq!(structure_type::COMMAND_BUFFER_ALLOCATE_INFO, 40);
        assert_eq!(structure_type::COMMAND_BUFFER_BEGIN_INFO, 42);
        assert_eq!(structure_type::PHYSICAL_DEVICE_PROPERTIES_2, 1000059001);
        assert_eq!(structure_type::PHYSICAL_DEVICE_ID_PROPERTIES, 1000071004);
        assert_eq!(structure_type::EXTERNAL_MEMORY_BUFFER_CREATE_INFO, 1000072000);
        assert_eq!(structure_type::EXPORT_MEMORY_ALLOCATE_INFO, 1000072002);
        assert_eq!(structure_type::MEMORY_GET_FD_INFO_KHR, 1000074002);
        assert_eq!(queue_flag::GRAPHICS, 0x1);
        assert_eq!(queue_flag::COMPUTE, 0x2);
        assert_eq!(queue_flag::TRANSFER, 0x4);
        assert_eq!(memory_property::DEVICE_LOCAL, 0x1);
        assert_eq!(memory_property::HOST_VISIBLE, 0x2);
        assert_eq!(memory_property::HOST_COHERENT, 0x4);
        assert_eq!(buffer_usage::TRANSFER_SRC, 0x1);
        assert_eq!(buffer_usage::TRANSFER_DST, 0x2);
        assert_eq!(command_usage::ONE_TIME_SUBMIT, 0x1);
        assert_eq!(COMMAND_BUFFER_LEVEL_PRIMARY, 0);
        assert_eq!(VK_API_VERSION_1_2, 4202496);
        assert_eq!(VK_API_VERSION_1_1, 4198400);
    }

    /// The ICD manifest carries the `api_version` field: the loader skips a manifest without it
    /// whole (docs/pascal-peer-dma-probe.md section 5, loader 1.4.309), and the probe's ICD of
    /// this machine names `libGLX_nvidia.so.0`.
    #[test]
    fn icd_manifest_names_the_library_and_the_api_version() {
        let manifest = NVIDIA_ICD_JSON;
        assert!(manifest.contains(r#""file_format_version":"1.0.0""#));
        assert!(manifest.contains(r#""library_path":"libGLX_nvidia.so.0""#));
        assert!(manifest.contains(r#""api_version":"1.2.0""#));
    }

    /// `ensure_icd` respects a user-set `VK_DRIVER_FILES` or `VK_ICD_FILENAMES` by doing nothing.
    #[test]
    fn ensure_icd_respects_the_environment() {
        // SAFETY: single-threaded test process state, restored below.
        unsafe {
            std::env::set_var("VK_ICD_FILENAMES", "/user/has/its/own.json");
        }
        let provisioned = ensure_icd();
        // SAFETY: restoring the state this test changed.
        unsafe {
            std::env::remove_var("VK_ICD_FILENAMES");
        }
        assert!(matches!(provisioned, Ok(None)));
    }

    /// `instance_create_info` borrows the caller's application info: the pointer handed to
    /// `vkCreateInstance` is the caller's own object, alive across the call, and the read back
    /// through it is the read `vkCreateInstance` makes of `apiVersion`. The earlier construction
    /// built the struct inside a closure and returned a raw pointer into the closure's dead frame
    /// (raw pointers escape the borrow checker), so the loader read a garbage `apiVersion`,
    /// emulated `vkGetPhysicalDeviceProperties2`, filled no `VkPhysicalDeviceIDProperties`, and
    /// every UUID match failed (the gated GPU tests' NoIcd refusal, 2026-12-05).
    #[test]
    fn instance_create_info_points_at_the_caller_owned_application_info() {
        let mut app = VkApplicationInfo {
            s_type: structure_type::APPLICATION_INFO,
            p_next: std::ptr::null(),
            p_application_name: std::ptr::null(),
            application_version: 1,
            p_engine_name: std::ptr::null(),
            engine_version: 0,
            api_version: VK_API_VERSION_1_2,
        };
        let ici = instance_create_info(&app);
        assert_eq!(
            ici.p_application_info, &app as *const VkApplicationInfo,
            "p_application_info must be the caller's own `app`, not a copy or a dead frame"
        );
        // The retry mutates the same struct (`app.api_version = VK_API_VERSION_1_1`); the pointer
        // must still name it, and the read back through the pointer is the read
        // `vkCreateInstance` makes of `apiVersion`.
        app.api_version = VK_API_VERSION_1_1;
        assert_eq!(ici.p_application_info, &app as *const VkApplicationInfo);
        // SAFETY: the pointer is `&app`'s address, alive to the end of this test.
        assert_eq!(unsafe { (*ici.p_application_info).api_version }, VK_API_VERSION_1_1);
    }
}
