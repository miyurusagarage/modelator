// Unit test of mma.sync m16n8k16 s8 fragment layout against a CPU product, on every GPU.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__global__ void k_mma(const signed char* A /*16x16 row-major*/, const signed char* B /*16(k)x8(n), stored n-major [n][k]*/, int* C /*16x8*/) {
    const int lane = threadIdx.x, g = lane >> 2, tig = lane & 3;
    const int a0 = *(const int*)(A + g * 16 + tig * 4);
    const int a1 = *(const int*)(A + (g + 8) * 16 + tig * 4);
    const int b0 = *(const int*)(B + g * 16 + tig * 4);
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3) : "r"(a0), "r"(a1), "r"(b0));
    C[g * 8 + 2 * tig] = c0; C[g * 8 + 2 * tig + 1] = c1;
    C[(g + 8) * 8 + 2 * tig] = c2; C[(g + 8) * 8 + 2 * tig + 1] = c3;
}

int main() {
    signed char hA[256], hB[128];
    for (int i = 0; i < 256; ++i) hA[i] = (signed char)(rand() % 255 - 127);
    for (int i = 0; i < 128; ++i) hB[i] = (signed char)(rand() % 255 - 127);
    int ref[128];
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
        int s = 0; for (int k = 0; k < 16; ++k) s += hA[m * 16 + k] * hB[n * 16 + k];
        ref[m * 8 + n] = s;
    }
    int ndev; cudaGetDeviceCount(&ndev);
    for (int d = 0; d < ndev; ++d) {
        cudaSetDevice(d);
        signed char *dA, *dB; int* dC;
        cudaMalloc(&dA, 256); cudaMalloc(&dB, 128); cudaMalloc(&dC, 512);
        cudaMemcpy(dA, hA, 256, cudaMemcpyHostToDevice); cudaMemcpy(dB, hB, 128, cudaMemcpyHostToDevice);
        k_mma<<<1, 32>>>(dA, dB, dC);
        int hC[128]; cudaMemcpy(hC, dC, 512, cudaMemcpyDeviceToHost);
        int bad = 0; for (int i = 0; i < 128; ++i) bad += hC[i] != ref[i];
        printf("device %d: %s, %d mismatches of 128 (%s)\n", d, bad ? "FAIL" : "ok", bad, cudaGetErrorString(cudaGetLastError()));
    }
}
