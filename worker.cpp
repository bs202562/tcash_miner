// SPDX-License-Identifier: GPL-3.0-only
// Modified 2026-12-15: batched graph worker and standalone device enumeration.
// Graph runner for TCASH Equihash 200,9. Based on CUDA-DJEZO and TCASH's
// cuda_djezo.cpp self-test and canonicalization, miners/gpu/worker.cpp encoding.
#include <cuda.h>
#include <array>
#include <cstdlib>
#include <cstddef>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include "tcash_eh_blake3.h"
#include "tcash_round0.cuh"
#include "eqcuda.hpp"

namespace {
alignas(16) const unsigned char kernels[] = {
#include "kernels.inc"
};
void check(CUresult err,const char* call) {
    if (err == CUDA_SUCCESS) return;
    const char* descr = nullptr;
    cuGetErrorString(err,&descr);
    throw std::runtime_error(std::string(call) + ": " + (descr ? descr : std::to_string(err)));
}
#define DRIVER(fn, ...) check(fn(__VA_ARGS__), #fn)
void verify(CUmodule module, CUdeviceptr scratch) {
    if (tcash_eh_blake3_selftest() != 0) throw std::runtime_error("Host BLAKE3 self-test failed");
    uint8_t input[TCASH_EH_BLAKE3_INPUT_LEN];
    tcash_eh_blake3_v1_input(input);
    tcash_eh_blake3_ctx b3;
    tcash_eh_blake3_init_input(&b3, input);
    u32 state[11], gs[4], out[4 * 31];
    std::copy_n(b3.cv2, 8, state);
    std::copy_n(b3.tail, 3, state + 8);
    std::copy_n(TCASH_EH_BLAKE3_V1_G, 4, gs);
    CUdeviceptr indices = scratch + sizeof(state), result = indices + sizeof(gs);
    DRIVER(cuMemcpyHtoD_v2, scratch, state, sizeof(state));
    DRIVER(cuMemcpyHtoD_v2, indices, gs, sizeof(gs));
    CUfunction test;
    DRIVER(cuModuleGetFunction, &test, module, "blake3_check_kernel");
    void* args[] = {&scratch, &indices, &result};
    DRIVER(cuLaunchKernel, test, 1, 1, 1, 4, 1, 1, 0, nullptr, args, nullptr);
    DRIVER(cuMemcpyDtoH_v2, out, result, sizeof(out));
    for (int i = 0; i < 4; ++i) {
        u32 words[16], buckets[2], entries[2][8];
        tcash_eh_blake3_call_words(&b3, gs[i], words);
        tcash_r0_entries(words, gs[i], buckets, entries);
        const auto row = out + 31 * i;
        if (memcmp(row, words, TCASH_EH_BLAKE3_CALL_LEN) ||
            memcmp(row + 13, buckets, sizeof(buckets)) ||
            memcmp(row + 15, entries, sizeof(entries)))
            throw std::runtime_error("Device BLAKE3 self-test failed");
    }
}

#ifndef GRAPH_BATCH
#define GRAPH_BATCH 1
#endif
constexpr unsigned batch = GRAPH_BATCH;
static_assert(batch >= 1 && batch <= 8);
using G = Geometry<false>;
using State = G::State;
using Header = std::array<uint8_t,140>;
struct Staging { u32 state[11]; scontainerreal output; };
struct Frame { CUstream queue{}; CUdeviceptr table{}; Staging* host{}; CUgraphExec graph{}; CUevent done{}; };

void emit(scontainerreal& out) {
    constexpr char hex[] = "0123456789abcdef";
    std::string lines;
    lines.reserve(2700 * std::min<u32>(out.nsols,MAXREALSOLS) + 5);
    for (unsigned s=0; s<std::min<u32>(out.nsols,MAXREALSOLS); ++s) {
        u32* ids = out.sols[s];
        std::array<u32,PROOFSIZE> sorted;
        std::copy_n(ids,PROOFSIZE,sorted.begin());
        std::sort(sorted.begin(),sorted.end());
        if (std::adjacent_find(sorted.begin(),sorted.end()) != sorted.end()) continue;
        if (sorted.back() >= (1u<<21)) throw std::runtime_error("invalid Equihash index");
        for (unsigned w=1; w<PROOFSIZE; w*=2)
            for (unsigned i=0; i<PROOFSIZE; i+=2*w)
                if (ids[i] > ids[i+w]) std::swap_ranges(ids+i,ids+i+w,ids+i+w);
        lines += "solution ";
        u32 acc=0, n=0;
        for (u32 x : out.sols[s]) {
            acc = (acc<<21) | x;
            n+=21;
            while (n>=8) {
                n-=8;
                lines += hex[(acc>>(n+4)) & 15];
                lines += hex[(acc>>n) & 15];
            }
        }
        lines += '\n';
    }
    std::cout << lines << "done\n" << std::flush;
    if (!std::cout) throw std::runtime_error("output closed");
}

struct Solver {
    CUcontext ctx{};
    CUfunction rounds[10]{};
    Frame frames[4]{};
    size_t streams = 3;
    size_t width = batch;
    // The pool client keeps nine headers queued. Stay below that limit even
    // with more tables, and bound work lost when the pool replaces its job.
    void configure() {
        if (const char* opt = std::getenv("TCASH_STREAMS")) {
            if (opt[0] < '1' || opt[0] > '4' || opt[1] != 0)
                throw std::invalid_argument("TCASH_STREAMS must be 1, 2, 3 or 4");
            streams = opt[0] - '0';
        }
        width = std::min<size_t>(batch, 8 / streams);
    }
    ~Solver() {
        if (!ctx) return;
        for (auto& f : frames) if (f.queue) cuStreamSynchronize(f.queue);
        for (auto& f : frames) {
            if (f.graph) cuGraphExecDestroy(f.graph);
            if (f.done) cuEventDestroy(f.done);
            if (f.host) cuMemFreeHost(f.host);
            if (f.queue) cuStreamDestroy(f.queue);
            if (f.table) cuMemFree(f.table);
        }
        cuCtxDestroy(ctx);
    }
    void setup(int ordinal) {
        CUdevice dev;
        DRIVER(cuInit,0);
        DRIVER(cuDeviceGet,&dev,ordinal);
        DRIVER(cuCtxCreate,&ctx,CU_CTX_SCHED_AUTO,dev);
        CUmodule module;
        DRIVER(cuModuleLoadData,&module,kernels);
        for (unsigned i=0; i<10; ++i)
            DRIVER(cuModuleGetFunction,&rounds[i],module,("round"+std::to_string(i)).c_str());
        configure();
        // Keep an independent collision table per active stream. Frames never
        // share an in-flight GPU result, even if they finish out of order.
        for (size_t i=0; i<streams; ++i) {
            auto& frame=frames[i];
            DRIVER(cuMemAlloc,&frame.table,sizeof(State));
            DRIVER(cuStreamCreate,&frame.queue,CU_STREAM_NON_BLOCKING);
        }
        verify(module,frames[0].table);
        for (size_t i=0; i<streams; ++i) capture(frames[i]);
    }
    void capture(Frame& f) {
        auto stream=f.queue;
        auto memory=f.table;
        constexpr unsigned blocks=1u << (DIGITBITS-G::bits), rests=1u << G::bits;
        constexpr unsigned grid[]={NBLOCKS/FD_THREADS,4096,blocks,blocks,blocks,blocks,blocks,blocks,blocks,4096};
        constexpr unsigned block[]={FD_THREADS,512,G::threads,G::threads,G::threads,512,rests,rests,rests,128};
        DRIVER(cuMemAllocHost,reinterpret_cast<void**>(&f.host),sizeof(Staging)*width);
        DRIVER(cuEventCreate,&f.done,CU_EVENT_DISABLE_TIMING);
        DRIVER(cuStreamBeginCapture,stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
        for (unsigned n=0; n<width; ++n) {
            DRIVER(cuMemcpyHtoDAsync,memory+offsetof(State,blake_h32),f.host[n].state,sizeof(f.host[n].state),stream);
            DRIVER(cuMemsetD8Async,memory+offsetof(State,edata),0,sizeof(State::edata),stream);
            void* args[]={&memory};
            for (unsigned i=0; i<10; ++i)
                DRIVER(cuLaunchKernel,rounds[i],grid[i],1,1,block[i],1,1,0,stream,args,nullptr);
            DRIVER(cuMemcpyDtoHAsync,&f.host[n].output,memory+offsetof(State,edata.srealcont),sizeof(scontainerreal),stream);
        }
        CUgraph graph;
        DRIVER(cuStreamEndCapture,stream,&graph);
        DRIVER(cuGraphInstantiate,&f.graph,graph,0);
        DRIVER(cuGraphDestroy,graph);
    }
    void prepare(Frame& f, size_t n, const Header& header) {
        tcash_eh_blake3_ctx b3;
        tcash_eh_blake3_init_input(&b3,header.data());
        std::copy_n(b3.cv2,8,f.host[n].state);
        std::copy_n(b3.tail,3,f.host[n].state+8);
    }
    void submit(Frame& f) {
        DRIVER(cuGraphLaunch,f.graph,f.queue);
        DRIVER(cuEventRecord,f.done,f.queue);
    }
    void finish(Frame& f, size_t count=0) {
        DRIVER(cuEventSynchronize,f.done);
        for (unsigned n=0; n<(count ? count : width); ++n) emit(f.host[n].output);
    }
};
unsigned digit(char c) {
    if (c>='0' && c<='9') return c-'0';
    if (c>='a' && c<='f') return c-'a'+10;
    throw std::invalid_argument("invalid hex");
}
}
int main(int argc,char** argv) try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    if (argc!=2) throw std::invalid_argument("expected CUDA device index or --devices");
    if (std::string(argv[1])=="--devices") {
        DRIVER(cuInit,0);
        int count;
        DRIVER(cuDeviceGetCount,&count);
        for (int i=0; i<count; ++i) {
            CUdevice dev;
            int major,minor;
            char name[256]{};
            DRIVER(cuDeviceGet,&dev,i);
            DRIVER(cuDeviceGetName,name,sizeof(name),dev);
            DRIVER(cuDeviceGetAttribute,&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev);
            DRIVER(cuDeviceGetAttribute,&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev);
            std::cout << i << " " << major << "." << minor << " " << name << '\n';
        }
        return 0;
    }
    Solver gpu;
    gpu.setup(std::stoi(argv[1]));
    std::string line;
    size_t queued=0,completed=0,used=0;
    while (std::getline(std::cin,line)) {
        Header header;
        if (line.size()!=header.size()*2) throw std::invalid_argument("invalid header length");
        for (size_t i=0; i<header.size(); ++i)
            header[i]=static_cast<uint8_t>((digit(line[2*i])<<4)|digit(line[2*i+1]));
        gpu.prepare(gpu.frames[queued % gpu.streams],used++,header);
        if (used==gpu.width) {
            used=0;
            gpu.submit(gpu.frames[queued++ % gpu.streams]);
            if (queued-completed==gpu.streams) gpu.finish(gpu.frames[completed++ % gpu.streams]);
        }
    }
    while (completed<queued) gpu.finish(gpu.frames[completed++ % gpu.streams]);
    // The offline benchmark may end on a partial batch. Ignore padding outputs.
    if (used) {
        auto& tail=gpu.frames[queued % gpu.streams];
        for (size_t n=used; n<gpu.width; ++n) gpu.prepare(tail,n,Header{});
        gpu.submit(tail);
        gpu.finish(tail,used);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
