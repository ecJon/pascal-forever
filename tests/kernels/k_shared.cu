// Kernels for the tests of the shared-memory limits of a block (the translation refuses a kernel
// whose static shared memory is more than the device gives a block: the unit tests of vf-sass,
// vf-lift and vf-adapt). k_shared_ok declares exactly the 49152 bytes a block of a Pascal GPU
// can be given; k_shared_big declares more, which no compiler emits.
//
// ptxas refuses to make code for a kernel whose static shared memory is past 49152 bytes on any
// architecture ("uses too much shared data"), so k_shared_big is made in two steps: compiled with
// 32768 bytes, and its `.nv.shared.k_shared_big` section raised from 32768 to 65536 bytes in the
// table of sections of the cubin. The section is SHT_NOBITS: it holds no bytes of the file, so
// the cubin stays a valid ELF, and the kernel is what the driver would be asked to run. The
// refusal reads only the size of the section — what the driver's answer for
// CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES is made of.
//
//   toolkits/cuda-13.5.0/bin/nvcc -arch=sm_75 -O0 -cubin -o k_shared.135.sm75.cubin k_shared.cu
//   python3 -c "import sys,struct; f=sys.argv[1]; data=bytearray(open(f,'rb').read()); \
//     shoff=struct.unpack_from('<Q',data,0x28)[0]; shnum=struct.unpack_from('<H',data,0x3c)[0]; \
//     strndx=struct.unpack_from('<H',data,0x3e)[0]; \
//     stroff=struct.unpack_from('<Q',data,shoff+64*strndx+24)[0]; names=data[stroff:]; \
//     [struct.pack_into('<Q',data,shoff+64*i+32,65536) \
//       for i in range(shnum) \
//       if names[struct.unpack_from('<I',data,shoff+64*i)[0]:].split(b'\0',1)[0] \
//          == b'.nv.shared.k_shared_big']; \
//     open(f,'wb').write(data)" k_shared.135.sm75.cubin

extern "C" __global__ void k_shared_ok(float *out) {
    __shared__ float big[12288]; // 49152 bytes: the most a block of a Pascal GPU can be given
    big[threadIdx.x] = threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = big[blockDim.x - 1 - threadIdx.x];
}

extern "C" __global__ void k_shared_big(float *out) {
    __shared__ float small[8192]; // 32768 bytes here; 65536 in the checked-in cubin
    small[threadIdx.x] = threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = small[blockDim.x - 1 - threadIdx.x];
}
