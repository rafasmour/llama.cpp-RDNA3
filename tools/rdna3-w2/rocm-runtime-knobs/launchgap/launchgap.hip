// launchgap: measures the per-launch idle between DEPENDENT kernels on this ROCm, in a normal stream and in a captured hipGraph.
//
//   launchgap [N=2000] [reps=5]
//
// N dependent kernels are launched back to back in one stream (in-order stream: every kernel waits for the previous one,
// like the kernels of one ggml graph). Then the same N launches are captured into a hipGraph and the graph is replayed.
// Three kernel flavours:
//   tiny    1 block x 64 threads, ~0 work       -> pure dispatch+barrier latency, one wave on one CU
//   full    4 blocks per CU x 256 threads, ~2 us of spinning each -> the whole GPU has to drain and refill (barrier+cache release)
//   bigarg  as tiny, but with a 512 byte by-value kernel argument -> exercises the kernarg copy path (HIP_FORCE_DEV_KERNARG,
//           ROC_USE_FGS_KERNARG, ROC_SKIP_KERNEL_ARG_COPY, DEBUG_CLR_BLIT_KERNARG_OPT)
// Per row it prints
//   host   us/launch the CPU needs to enqueue (stream: N hipLaunchKernelGGL calls; graph: one hipGraphLaunch for N nodes)
//   total  us/launch from the first enqueue to hipStreamSynchronize returning (wall clock)
//   gap    us idle between kernel i finishing and kernel i+1 starting, measured ON THE GPU with wall_clock64():
//          start_i+1 = earliest block start of kernel i+1, end_i = latest block end of kernel i. This is the number the knobs
//          are supposed to move. median / mean / p90 over all N-1 gaps and all reps.
// "work" is the in-kernel duration (end_i - start_i), printed so a change of total/launch can be split into gap and work.
// Run through gpurun.sh inside gpusmall.sh (see README). The program takes no lock itself and uses a few MB of VRAM.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d: %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(2); } } while (0)

typedef unsigned long long u64;

struct BigArg { float v[128]; };   // 512 bytes by value

struct Stamps { u64 * t0; u64 * t1; };   // per kernel: min start, max end (wall clock ticks)

static __device__ __forceinline__ void stamp_start(u64 * t0) { atomicMin(t0, (u64) wall_clock64()); }
static __device__ __forceinline__ void stamp_end  (u64 * t1) { atomicMax(t1, (u64) wall_clock64()); }

__global__ void k_tiny(Stamps s, int i) {
    if (threadIdx.x == 0) { stamp_start(s.t0 + i); stamp_end(s.t1 + i); }
}

// ~2 us of spinning per block; ticks = wall_clock_rate * 2 us
__global__ void k_full(Stamps s, int i, u64 spin) {
    if (threadIdx.x == 0) {
        u64 a = (u64) wall_clock64();
        stamp_start(s.t0 + i);
        while ((u64) wall_clock64() - a < spin) { }
        stamp_end(s.t1 + i);
    }
}

__global__ void k_bigarg(Stamps s, int i, BigArg a) {
    if (threadIdx.x == 0) { stamp_start(s.t0 + i); stamp_end(s.t1 + i); if (a.v[127] == 1234.5f) s.t1[i] = 0; }
}

enum Kind { TINY, FULL, BIGARG };
static const char * KN[] = { "tiny", "full", "bigarg" };

struct Ctx { int ncu; u64 spin; Stamps s; BigArg big; };

static void enqueue(Kind k, const Ctx & c, int i, hipStream_t st) {
    switch (k) {
        case TINY:   hipLaunchKernelGGL(k_tiny,   dim3(1),          dim3(64),  0, st, c.s, i); break;
        case FULL:   hipLaunchKernelGGL(k_full,   dim3(4 * c.ncu),  dim3(256), 0, st, c.s, i, c.spin); break;
        case BIGARG: hipLaunchKernelGGL(k_bigarg, dim3(1),          dim3(64),  0, st, c.s, i, c.big); break;
    }
}

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Res { std::vector<double> gap, work; double host = 0, total = 0; };

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (p * (v.size() - 1) + 0.5))];
}
static double mean(const std::vector<double> & v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / v.size(); }

static void collect(Res & r, int N, const Ctx & c, double ticks_per_us, std::vector<u64> & h0, std::vector<u64> & h1) {
    CK(hipMemcpy(h0.data(), c.s.t0, N * sizeof(u64), hipMemcpyDeviceToHost));
    CK(hipMemcpy(h1.data(), c.s.t1, N * sizeof(u64), hipMemcpyDeviceToHost));
    for (int i = 0; i < N; i++) {
        r.work.push_back((double) (long long) (h1[i] - h0[i]) / ticks_per_us);
        if (i + 1 < N) r.gap.push_back((double) (long long) (h0[i + 1] - h1[i]) / ticks_per_us);
    }
}

static void reset(int N, const Ctx & c) {
    std::vector<u64> a(N, ~0ULL), b(N, 0);
    CK(hipMemcpy(c.s.t0, a.data(), N * sizeof(u64), hipMemcpyHostToDevice));
    CK(hipMemcpy(c.s.t1, b.data(), N * sizeof(u64), hipMemcpyHostToDevice));
}

static void print_row(const char * kn, const char * mode, int N, const Res & r, int reps) {
    printf("%-7s %-7s N=%-5d host %7.3f  total %7.3f  gap med %6.2f mean %6.2f p90 %6.2f  work med %6.2f   (us/launch, %d reps)\n",
           kn, mode, N, r.host / reps, r.total / reps, pct(r.gap, 0.5), mean(r.gap), pct(r.gap, 0.9), pct(r.work, 0.5), reps);
    fflush(stdout);
}

int main(int argc, char ** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 2000;
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    if (N < 2 || reps < 1) { fprintf(stderr, "usage: %s [N>=2] [reps>=1]\n", argv[0]); return 1; }

    int dev = 0, ncu = 0, wc_khz = 0;
    CK(hipGetDevice(&dev));
    CK(hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev));
    CK(hipDeviceGetAttribute(&wc_khz, hipDeviceAttributeWallClockRate, dev));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
    double ticks_per_us = wc_khz / 1000.0;
    printf("device %s  CUs %d  wall clock %.1f MHz  N=%d reps=%d\n", prop.name, ncu, ticks_per_us, N, reps);
    const char * keys[] = { "HIP_FORCE_DEV_KERNARG", "DEBUG_CLR_AQL_BARRIER_OPT", "DEBUG_CLR_DIRECT_DOORBELL", "DEBUG_CLR_DOORBELL_SKIP",
        "ROC_USE_FGS_KERNARG", "DEBUG_CLR_BLIT_KERNARG_OPT", "ROC_SKIP_KERNEL_ARG_COPY", "GPU_USE_DEVICE_QUEUE", "ROC_AQL_QUEUE_SIZE",
        "DEBUG_CLR_BATCH_CPU_SYNC_SIZE", "DEBUG_CLR_MAX_BATCH_SIZE", "ROC_SYSTEM_SCOPE_SIGNAL", "ROC_CPU_WAIT_FOR_SIGNAL",
        "GPU_MAX_HW_QUEUES", "DEBUG_CLR_AQL_DEV_QUEUE", "AMD_DIRECT_DISPATCH", "DEBUG_HIP_GRAPH_CLASSIC_PATH" };
    printf("env:");
    for (const char * k : keys) if (getenv(k)) printf(" %s=%s", k, getenv(k));
    printf("\n");

    Ctx c; c.ncu = ncu; c.spin = (u64) (2.0 * ticks_per_us);
    CK(hipMalloc(&c.s.t0, N * sizeof(u64)));
    CK(hipMalloc(&c.s.t1, N * sizeof(u64)));
    memset(&c.big, 0, sizeof(c.big));
    std::vector<u64> h0(N), h1(N);

    hipStream_t st; CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));

    for (int ki = 0; ki < 3; ki++) {
        Kind k = (Kind) ki;

        // warm-up: code object load, queue creation
        reset(N, c);
        for (int i = 0; i < N; i++) enqueue(k, c, i, st);
        CK(hipStreamSynchronize(st));

        // 1) plain stream
        Res rs;
        for (int r = 0; r < reps; r++) {
            reset(N, c); CK(hipDeviceSynchronize());
            double t0 = now_us();
            for (int i = 0; i < N; i++) enqueue(k, c, i, st);
            double t1 = now_us();
            CK(hipStreamSynchronize(st));
            double t2 = now_us();
            rs.host += (t1 - t0) / N; rs.total += (t2 - t0) / N;
            collect(rs, N, c, ticks_per_us, h0, h1);
        }
        print_row(KN[ki], "stream", N, rs, reps);

        // 2) captured graph (a chain of N kernel nodes)
        hipGraph_t g; hipGraphExec_t ge;
        CK(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
        for (int i = 0; i < N; i++) enqueue(k, c, i, st);
        CK(hipStreamEndCapture(st, &g));
        CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CK(hipGraphLaunch(ge, st)); CK(hipStreamSynchronize(st));    // warm-up
        Res rg;
        for (int r = 0; r < reps; r++) {
            reset(N, c); CK(hipDeviceSynchronize());
            double t0 = now_us();
            CK(hipGraphLaunch(ge, st));
            double t1 = now_us();
            CK(hipStreamSynchronize(st));
            double t2 = now_us();
            rg.host += (t1 - t0) / N; rg.total += (t2 - t0) / N;
            collect(rg, N, c, ticks_per_us, h0, h1);
        }
        print_row(KN[ki], "graph", N, rg, reps);
        CK(hipGraphExecDestroy(ge)); CK(hipGraphDestroy(g));
    }

    CK(hipStreamDestroy(st));
    CK(hipFree(c.s.t0)); CK(hipFree(c.s.t1));
    return 0;
}
