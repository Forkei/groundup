#pragma once
#include "elements.h"
#include "budget.h"
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>

namespace ws {
inline void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

// WDDM work bounds per launch. Tune down for costlier rules or larger scenes.
constexpr u32 threads = 128;
constexpr u32 elements_per_launch = 65536;
constexpr u32 pixels_per_launch = 8192;
inline u32 blocks(u32 n) { return n/threads + (n%threads != 0); }

template<class Launch> void slices(u32 n, u32 limit, Launch launch) {
    for (u32 base=0; base<n;) {
        const u32 size = n-base < limit ? n-base : limit;
        launch(base,size);
        check(cudaGetLastError());
        base += size;
    }
}
template<class F> __global__ void apply_kernel(u32 base, u32 n, F f) {
    u32 i = blockIdx.x*threads + threadIdx.x;
    if (i<n) f(base+i);
}
__global__ void scan_blocks(Counts* a, Counts* sums, u32 n) {
    using Scan = cub::BlockScan<Counts,threads>;
    __shared__ typename Scan::TempStorage scratch;
    u32 i = blockIdx.x*threads + threadIdx.x;
    Counts value = i<n ? a[i] : Counts{};
    Counts result;
    Scan(scratch).InclusiveSum(value,result);
    if (i<n) a[i] = result;
    if (threadIdx.x==threads-1) sums[blockIdx.x] = result;
}
struct AddCarry {
    Counts *a, *sums;
    __device__ void operator()(u32 i) const {
        if (i>=threads) a[i] = a[i] + sums[i/threads-1];
    }
};
template<class F> __global__ void sum_kernel(u32 base, u32 n, F f, u64* total) {
    using Reduce = cub::BlockReduce<u64,threads>;
    __shared__ typename Reduce::TempStorage scratch;
    u32 i = blockIdx.x*threads + threadIdx.x;
    u64 sum = Reduce(scratch).Sum(i<n ? f(base+i) : 0ull);
    if (threadIdx.x==0) atomicAdd(total,sum);
}

struct Gpu {
    static void zero(void* p,u64 n) { check(cudaMemset(p,0,n)); }
    static void finish() { check(cudaDeviceSynchronize()); }
    static void* allocate(u64 bytes) {
        void* p;
        check(cudaMalloc(&p,bytes));
        return p;
    }
    static void release(void* p) { cudaFree(p); }
    static void upload(void* dst, const void* src, u64 bytes) {
        if (bytes) check(cudaMemcpy(dst,src,bytes,cudaMemcpyHostToDevice));
    }
    static void download(void* dst, const void* src, u64 bytes) {
        if (bytes) check(cudaMemcpy(dst,src,bytes,cudaMemcpyDeviceToHost));
    }
    template<class F> static void each(u32 n, F f, u32 limit=elements_per_launch) {
        slices(n,limit,[&](u32 base, u32 size) {
            apply_kernel<<<blocks(size),threads>>>(base,size,f);
        });
    }
    // Inclusive scan of each tile, recursive scan of tile totals, then carry.
    // Only the grand total crosses to the host for the capacity gate.
    static Counts scan(Counts* a, u32 n, Budget& budget) {
        static_assert(elements_per_launch % threads == 0);
        if (!n) return {};
        u32 tiles = blocks(n);
        Buffer<Gpu,Counts> sums(budget,"scan totals",tiles);
        slices(n,elements_per_launch,[&](u32 base, u32 size) {
            scan_blocks<<<blocks(size),threads>>>(a+base,sums.data+base/threads,size);
        });
        Counts total;
        if (tiles==1) download(&total,sums.data,sizeof(total));
        else {
            total = scan(sums.data,tiles,budget);
            each(n,AddCarry{a,sums.data});
        }
        return total;
    }
    template<class F> static u64 sum(u32 n, F f, Budget& budget) {
        Buffer<Gpu,u64> total(budget,"sum",1);
        check(cudaMemset(total.data,0,sizeof(u64)));
        slices(n,elements_per_launch,[&](u32 base, u32 size) {
            sum_kernel<<<blocks(size),threads>>>(base,size,f,total.data);
        });
        u64 value;
        download(&value,total.data,sizeof(value));
        return value;
    }
};
} // namespace ws
