// pascal_g1_caps: what a CUDA runtime (libcudart, linked as the program's own) is told of the device it
// runs on: for gate G1 of docs/pascal-plan.md, run once without the layer and once through it.
// Prints the runtime's view (cudaGetDeviceProperties, cudaDeviceGetAttribute) and, beside it, the
// driver API's (cuDeviceComputeCapability, cuDeviceGetAttribute) asked by the same process.
//
// usage: pascal_g1_caps [ORDINAL]      (status 3 when the device is not named "GTX 1070")
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { printf("FAIL %s -> %d %s\n", #call, (int)e_, cudaGetErrorName(e_)); return 1; } } while (0)
#define CKD(call) do { CUresult r_ = (call); if (r_) { const char* s_ = "?"; cuGetErrorName(r_, &s_); printf("FAIL %s -> %d %s\n", #call, (int)r_, s_ ? s_ : "?"); return 1; } } while (0)

int main(int argc, char** argv) {
    int ordinal = argc > 1 ? atoi(argv[1]) : 0;
    int runtime = 0, driver = 0, count = 0;
    CK(cudaRuntimeGetVersion(&runtime));
    CK(cudaDriverGetVersion(&driver));
    CK(cudaGetDeviceCount(&count));
    printf("runtime version %d, driver version %d (as the runtime says), %d device(s)\n", runtime, driver, count);
    cudaDeviceProp p;
    memset(&p, 0, sizeof p);
    CK(cudaGetDeviceProperties(&p, ordinal));
    if (!strstr(p.name, "GTX 1070")) {
        printf("REFUSING: device %d is \"%s\", not a GTX 1070\n", ordinal, p.name);
        return 3;
    }
    printf("cudaGetDeviceProperties(%d): name \"%s\", compute capability %d.%d, uuid ", ordinal, p.name, p.major, p.minor);
    for (size_t i = 0; i < sizeof p.uuid.bytes; i++) {
        if (i == 4 || i == 6 || i == 8 || i == 10) printf("-");
        printf("%02x", (unsigned char)p.uuid.bytes[i]);
    }
    printf("\n");
    char bus[32] = "";
    cudaError_t bus_error = cudaDeviceGetPCIBusId(bus, sizeof bus, ordinal);
    printf("  pci bus id %s (cudaDeviceGetPCIBusId -> %d %s), pciBusId %d pciDeviceId %d pciDomainID %d\n", bus, (int)bus_error,
           cudaGetErrorName(bus_error), p.pciBusID, p.pciDeviceID, p.pciDomainID);
    printf("  multiProcessorCount %d, maxThreadsPerMultiProcessor %d, maxThreadsPerBlock %d, warpSize %d, regsPerBlock %d, regsPerMultiprocessor %d\n",
           p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.maxThreadsPerBlock, p.warpSize, p.regsPerBlock, p.regsPerMultiprocessor);
    printf("  sharedMemPerBlock %zu, sharedMemPerMultiprocessor %zu, sharedMemPerBlockOptin %zu, l2CacheSize %d, totalGlobalMem %zu, memoryClockRate %d, memoryBusWidth %d, clockRate %d\n",
           p.sharedMemPerBlock, p.sharedMemPerMultiprocessor, p.sharedMemPerBlockOptin, p.l2CacheSize, p.totalGlobalMem, p.memoryClockRate, p.memoryBusWidth, p.clockRate);
    printf("  maxThreadsDim %d %d %d, maxGridSize %d %d %d, maxBlocksPerMultiProcessor %d, ECCEnabled %d, computeMode %d, kernelExecTimeoutEnabled %d, integrated %d, canMapHostMemory %d\n",
           p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2], p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2], p.maxBlocksPerMultiProcessor,
           p.ECCEnabled, (int)p.computeMode, p.kernelExecTimeoutEnabled, p.integrated, p.canMapHostMemory);
    static const struct { cudaDeviceAttr id; const char* what; } attrs[] = {
        { cudaDevAttrComputeCapabilityMajor, "compute capability major" },
        { cudaDevAttrComputeCapabilityMinor, "compute capability minor" },
        { cudaDevAttrMaxSharedMemoryPerBlock, "max shared memory per block" },
        { cudaDevAttrMaxRegistersPerBlock, "max registers per block" },
        { cudaDevAttrMaxRegistersPerMultiprocessor, "max registers per multiprocessor" },
        { cudaDevAttrMultiProcessorCount, "multiprocessor count" },
        { cudaDevAttrMaxThreadsPerMultiProcessor, "max threads per multiprocessor" },
        { cudaDevAttrMaxBlocksPerMultiprocessor, "max blocks per multiprocessor" },
        { cudaDevAttrMaxSharedMemoryPerMultiprocessor, "max shared memory per multiprocessor" },
    };
    for (size_t i = 0; i < sizeof attrs / sizeof *attrs; i++) {
        int v = -1;
        cudaError_t e = cudaDeviceGetAttribute(&v, attrs[i].id, ordinal);
        printf("cudaDeviceGetAttribute(%s) -> %d %s: %d\n", attrs[i].what, (int)e, cudaGetErrorName(e), v);
    }
    // The same questions through the driver API, in this process.
    CUdevice dev;
    CKD(cuInit(0));
    CKD(cuDeviceGet(&dev, ordinal));
    int major = -1, minor = -1, v = -1;
    CUresult r = cuDeviceComputeCapability(&major, &minor, dev);
    printf("driver API, same process: cuDeviceComputeCapability -> %d: %d.%d\n", (int)r, major, minor);
    r = cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    printf("driver API, same process: cuDeviceGetAttribute(major) -> %d: %d\n", (int)r, v);
    r = cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    printf("driver API, same process: cuDeviceGetAttribute(minor) -> %d: %d\n", (int)r, v);
    return 0;
}
