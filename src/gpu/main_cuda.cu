// gpu-pdhg-cuda: the same restarted PDHG as src/cpu/pdhg.hpp, with the iteration loop on the GPU.
//
//   gpu-pdhg-cuda instance.bin --precision fp64|fp32|mixed --tol 1e-6 [--json]
//
// Design:
//  * Setup (Ruiz scaling, transpose, norm estimate) and every convergence check run on the
//    host in fp64, exactly as in the CPU solver. Only the iteration loop is on the device.
//  * Matrix-vector products are my own CSR kernels (2^k threads per row, chosen from the average row length), so TM (matrix storage type)
//    and TV (vector/accumulator type) are independent. A^T is stored explicitly, so there
//    are no atomics and the result is repeatable run to run.
//  * The per-element updates are fused: one kernel for the primal step + running average,
//    one for the dual step + running average.
//  * Every CUDA call is checked; a failure aborts with the file and line.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "../common/lp.hpp"
#include "../cpu/pdhg.hpp"

#define CUDA_OK(call)                                                                      \
    do {                                                                                   \
        cudaError_t e_ = (call);                                                           \
        if (e_ != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, \
                         cudaGetErrorString(e_));                                          \
            std::exit(3);                                                                  \
        }                                                                                  \
    } while (0)

// ---- device matrix --------------------------------------------------------------------
template <class TM>
struct DevCsr {
    int rows = 0;
    int* row_ptr = nullptr;
    int* col_idx = nullptr;
    TM* val = nullptr;
};

template <class TM>
DevCsr<TM> upload(const Csr<TM>& A) {
    DevCsr<TM> d;
    d.rows = A.rows;
    CUDA_OK(cudaMalloc(&d.row_ptr, A.row_ptr.size() * sizeof(int)));
    CUDA_OK(cudaMalloc(&d.col_idx, std::max<size_t>(A.col_idx.size(), 1) * sizeof(int)));
    CUDA_OK(cudaMalloc(&d.val, std::max<size_t>(A.val.size(), 1) * sizeof(TM)));
    CUDA_OK(cudaMemcpy(d.row_ptr, A.row_ptr.data(), A.row_ptr.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (!A.col_idx.empty()) {
        CUDA_OK(cudaMemcpy(d.col_idx, A.col_idx.data(), A.col_idx.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d.val, A.val.data(), A.val.size() * sizeof(TM), cudaMemcpyHostToDevice));
    }
    return d;
}
template <class TM>
void release(DevCsr<TM>& d) {
    cudaFree(d.row_ptr); cudaFree(d.col_idx); cudaFree(d.val);
}

// ---- kernels --------------------------------------------------------------------------
// y = A x with `tpr` threads (1,2,4,...,32) per row; partial sums accumulate in TV.
// Short rows (like the rows of A^T in a set-cover LP) use few threads so lanes are not wasted.
// No early return: every thread takes part in the full-mask shuffles.
template <class TM, class TV>
__global__ void spmv_kernel(int rows, int tpr, const int* __restrict__ rp, const int* __restrict__ ci,
                            const TM* __restrict__ val, const TV* __restrict__ x, TV* __restrict__ y) {
    long gid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    int row = (int)(gid / tpr);
    int lane = (int)(gid % tpr);
    TV s = TV(0);
    if (row < rows)
        for (int k = rp[row] + lane; k < rp[row + 1]; k += tpr) s += static_cast<TV>(val[k]) * x[ci[k]];
    for (int off = tpr >> 1; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off, tpr);
    if (lane == 0 && row < rows) y[row] = s;
}

// threads per row: smallest power of two >= the average row length, at most 32
static int pick_tpr(size_t nnz, int rows) {
    double avg = rows > 0 ? double(nnz) / rows : 1.0;
    int t = 1;
    while (t < 32 && t < avg) t <<= 1;
    return t;
}

// primal step, prediction and running average of the primal iterate
template <class TV>
__global__ void primal_kernel(int n, TV tau, double count, const TV* __restrict__ c,
                              const TV* __restrict__ Aty, const TV* __restrict__ x,
                              TV* __restrict__ xn, TV* __restrict__ xb, double* __restrict__ xa) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    TV v = x[j] - tau * (c[j] - Aty[j]);
    TV nx = v > TV(0) ? v : TV(0);
    xn[j] = nx;
    xb[j] = TV(2) * nx - x[j];
    xa[j] += (double(nx) - xa[j]) / count;  // average kept in double in every mode
}

// dual step and running average of the dual iterate
template <class TV>
__global__ void dual_kernel(int m, int m_eq, TV sigma, double count, const TV* __restrict__ b,
                            const TV* __restrict__ Ax, TV* __restrict__ y, double* __restrict__ ya) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    TV v = y[i] + sigma * (b[i] - Ax[i]);
    TV ny = (i < m_eq || v > TV(0)) ? v : TV(0);
    y[i] = ny;
    ya[i] += (double(ny) - ya[i]) / count;
}

// restart onto the average: x = (TV) xa
template <class TV>
__global__ void cast_kernel(int n, const double* __restrict__ src, TV* __restrict__ dst) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) dst[j] = static_cast<TV>(src[j]);
}

template <class T>
static T* dev_alloc(size_t n) {
    T* p = nullptr;
    CUDA_OK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    CUDA_OK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
    return p;
}
template <class T>
static void to_dev(T* d, const std::vector<T>& h) {
    CUDA_OK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template <class TM, class TV>
Result solve_pdhg_gpu(const LP& lp, const Options& opt) {
    using clock = std::chrono::steady_clock;
    auto secs = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const int m = lp.m, n = lp.n, m_eq = lp.m_eq;
    Result res;
    auto t_setup = clock::now();

    // ---- setup on host, fp64 (identical to the CPU solver) ----
    Csr<double> As = lp.A;
    std::vector<double> bs = lp.b, cs = lp.c, Dr(m, 1.0), Dc(n, 1.0);
    if (opt.scale) ruiz(As, Dr, Dc, opt.ruiz_passes);
    for (int i = 0; i < m; ++i) bs[i] *= Dr[i];
    for (int j = 0; j < n; ++j) cs[j] *= Dc[j];
    Csr<double> Ast = transpose(As);
    double nrm = 1.02 * estimate_norm(As, Ast);
    if (!(nrm > 0.0)) nrm = 1.0;
    double nb = norm2(bs), nc = norm2(cs);
    double omega = (nb > 0.0 && nc > 0.0) ? nc / nb : 1.0;
    const TV tau = static_cast<TV>(opt.eta / (omega * nrm));
    const TV sigma = static_cast<TV>(opt.eta * omega / nrm);

    Csr<TM> M = convert<TM>(As), Mt = convert<TM>(Ast);
    double cast_err = 0.0;
    for (size_t k = 0; k < As.nnz(); ++k)
        if (As.val[k] != 0.0)
            cast_err = std::max(cast_err, std::fabs(double(M.val[k]) - As.val[k]) / std::fabs(As.val[k]));

    // ---- device state ----
    DevCsr<TM> dM = upload(M), dMt = upload(Mt);
    std::vector<TV> hb(m), hc(n);
    for (int i = 0; i < m; ++i) hb[i] = static_cast<TV>(bs[i]);  // explicit narrowing for fp32
    for (int j = 0; j < n; ++j) hc[j] = static_cast<TV>(cs[j]);
    TV *d_b = dev_alloc<TV>(m), *d_c = dev_alloc<TV>(n);
    to_dev(d_b, hb);
    to_dev(d_c, hc);
    TV *d_x = dev_alloc<TV>(n), *d_xn = dev_alloc<TV>(n), *d_xb = dev_alloc<TV>(n), *d_Aty = dev_alloc<TV>(n);
    TV *d_y = dev_alloc<TV>(m), *d_Ax = dev_alloc<TV>(m);
    double *d_xa = dev_alloc<double>(n), *d_ya = dev_alloc<double>(m);

    const int BS = 256;
    const int gridN = (n + BS - 1) / BS, gridM = (m + BS - 1) / BS;
    const int tprAt = pick_tpr(Mt.nnz(), n), tprA = pick_tpr(M.nnz(), m);
    const int gridAt = (int)(((long)n * tprAt + BS - 1) / BS);  // A^T has n rows
    const int gridA = (int)(((long)m * tprA + BS - 1) / BS);    // A has m rows

    Evaluator ev(lp);
    std::vector<TV> hx(n), hy(m);
    std::vector<double> hxa(n), hya(m);
    std::vector<double> x0(n), y0(m);
    auto unscale = [&](const auto& xs, const auto& ys) {
        for (int j = 0; j < n; ++j) x0[j] = Dc[j] * double(xs[j]);
        for (int i = 0; i < m; ++i) y0[i] = Dr[i] * double(ys[i]);
        return ev.eval(x0, y0);
    };
    auto eval_iter = [&]() {  // current iterate d_x, d_y
        CUDA_OK(cudaMemcpy(hx.data(), d_x, n * sizeof(TV), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hy.data(), d_y, m * sizeof(TV), cudaMemcpyDeviceToHost));
        return unscale(hx, hy);
    };
    auto eval_avg = [&]() {  // running average d_xa, d_ya (double)
        CUDA_OK(cudaMemcpy(hxa.data(), d_xa, n * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hya.data(), d_ya, m * sizeof(double), cudaMemcpyDeviceToHost));
        return unscale(hxa, hya);
    };
    RestartRule rule;
    rule.err_last = eval_iter().score();
    const int check_every = opt.check_every > 0 ? opt.check_every : 1;
    CUDA_OK(cudaDeviceSynchronize());
    res.setup_seconds = secs(t_setup, clock::now());

    // ---- iterations (same control flow as src/cpu/pdhg.hpp) ----
    double count = 0.0;
    Kkt cur;
    bool converged = false;
    double check_seconds = 0.0;
    CUDA_OK(cudaDeviceSynchronize());
    auto t_loop = clock::now();
    long k = 1;
    for (; k <= opt.max_iter; ++k) {
        spmv_kernel<TM, TV><<<gridAt, BS>>>(n, tprAt, dMt.row_ptr, dMt.col_idx, dMt.val, d_y, d_Aty);
        count += 1.0;
        primal_kernel<TV><<<gridN, BS>>>(n, tau, count, d_c, d_Aty, d_x, d_xn, d_xb, d_xa);
        spmv_kernel<TM, TV><<<gridA, BS>>>(m, tprA, dM.row_ptr, dM.col_idx, dM.val, d_xb, d_Ax);
        dual_kernel<TV><<<gridM, BS>>>(m, m_eq, sigma, count, d_b, d_Ax, d_y, d_ya);
        std::swap(d_x, d_xn);

        if (k % check_every == 0) {
            CUDA_OK(cudaGetLastError());
            CUDA_OK(cudaDeviceSynchronize());  // queued iterations finish here and count as iteration time
            auto tc = clock::now();
            bool on_avg = false;
            if (opt.restart) {
                Kkt avg = eval_avg();
                Kkt now = eval_iter();  // evaluated last, so x0/y0 hold the current iterate
                on_avg = avg.score() < now.score();
                cur = on_avg ? avg : now;
            } else {
                cur = eval_iter();
            }
            converged = cur.worst() < opt.tol;
            if (converged) {
                if (on_avg) unscale(hxa, hya);  // return the (double) average
            } else if (opt.restart && rule.decide(cur.score(), k, opt)) {
                if (on_avg) {
                    cast_kernel<TV><<<gridN, BS>>>(n, d_xa, d_x);
                    cast_kernel<TV><<<gridM, BS>>>(m, d_ya, d_y);
                }
                CUDA_OK(cudaMemset(d_xa, 0, n * sizeof(double)));
                CUDA_OK(cudaMemset(d_ya, 0, m * sizeof(double)));
                CUDA_OK(cudaDeviceSynchronize());
                count = 0.0;
                ++res.restarts;
            }
            check_seconds += secs(tc, clock::now());
            if (converged) break;
        }
    }
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaGetLastError());
    double loop_seconds = secs(t_loop, clock::now());
    if (!converged) {
        k = opt.max_iter;
        cur = eval_iter();
    }

    res.converged = converged;
    res.iters = k;
    res.kkt = cur;
    res.check_seconds = check_seconds;
    res.iter_seconds = loop_seconds - check_seconds;
    res.matrix_bytes = M.bytes() + Mt.bytes();
    res.vector_bytes = (5 * size_t(n) + 3 * size_t(m)) * sizeof(TV) + (size_t(n) + size_t(m)) * sizeof(double);
    res.cast_rel_err = cast_err;
    res.norm_est = nrm;
    res.omega = omega;
    res.x = x0;
    res.y = y0;

    release(dM); release(dMt);
    cudaFree(d_b); cudaFree(d_c); cudaFree(d_x); cudaFree(d_xn); cudaFree(d_xb);
    cudaFree(d_xa); cudaFree(d_Aty); cudaFree(d_y); cudaFree(d_ya); cudaFree(d_Ax);
    return res;
}

static void usage() {
    std::fprintf(stderr,
                 "usage: gpu-pdhg-cuda <instance.bin> [--precision fp64|fp32|mixed] [--tol T]\n"
                 "                     [--max-iter N] [--check-every N] [--beta B] [--beta-necessary B]\n"
                 "                     [--artificial F] [--no-restart]\n"
                 "                     [--no-scale] [--json]\n");
}
static std::string base_name(const std::string& p) {
    size_t s = p.find_last_of("/\\");
    std::string f = s == std::string::npos ? p : p.substr(s + 1);
    size_t d = f.find_last_of('.');
    return d == std::string::npos ? f : f.substr(0, d);
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 2; }
    std::string path = argv[1], precision = "fp64";
    Options opt;
    bool json = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--precision") precision = next();
        else if (a == "--tol") opt.tol = std::atof(next());
        else if (a == "--max-iter") opt.max_iter = std::atol(next());
        else if (a == "--check-every") opt.check_every = std::atoi(next());
        else if (a == "--beta") opt.beta = std::atof(next());
        else if (a == "--beta-necessary") opt.beta_necessary = std::atof(next());
        else if (a == "--artificial") opt.artificial = std::atof(next());
        else if (a == "--no-restart") opt.restart = false;
        else if (a == "--no-scale") opt.scale = false;
        else if (a == "--json") json = true;
        else { usage(); return 2; }
    }
    try {
        cudaDeviceProp prop;
        CUDA_OK(cudaGetDeviceProperties(&prop, 0));
        CUDA_OK(cudaFree(0));  // create the context before timing anything
        LP lp = read_lp_bin(path);
        Result r;
        if (precision == "fp64") r = solve_pdhg_gpu<double, double>(lp, opt);
        else if (precision == "fp32") r = solve_pdhg_gpu<float, float>(lp, opt);
        else if (precision == "mixed") r = solve_pdhg_gpu<float, double>(lp, opt);
        else { usage(); return 2; }

        if (json) {
            std::printf(
                "{\"instance\":\"%s\",\"device\":\"gpu\",\"gpu_name\":\"%s\",\"precision\":\"%s\",\"tol\":%.3g,"
                "\"converged\":%s,\"iters\":%ld,\"restarts\":%ld,"
                "\"pres\":%.6e,\"dres\":%.6e,\"gap\":%.6e,\"obj\":%.12g,"
                "\"iter_seconds\":%.6f,\"check_seconds\":%.6f,\"setup_seconds\":%.6f,"
                "\"m\":%d,\"n\":%d,\"nnz\":%zu,\"matrix_bytes\":%zu,\"vector_bytes\":%zu,"
                "\"cast_rel_err\":%.3e,\"norm_est\":%.9g,\"omega\":%.6g,"
                "\"restart\":%s,\"scale\":%s}\n",
                base_name(path).c_str(), prop.name, precision.c_str(), opt.tol, r.converged ? "true" : "false",
                r.iters, r.restarts, r.kkt.pres, r.kkt.dres, r.kkt.gap, r.kkt.pobj, r.iter_seconds,
                r.check_seconds, r.setup_seconds, lp.m, lp.n, lp.A.nnz(), r.matrix_bytes,
                r.vector_bytes, r.cast_rel_err, r.norm_est, r.omega, opt.restart ? "true" : "false",
                opt.scale ? "true" : "false");
        } else {
            std::printf("%s on %s  m=%d n=%d nnz=%zu  precision=%s tol=%.1e\n", base_name(path).c_str(),
                        prop.name, lp.m, lp.n, lp.A.nnz(), precision.c_str(), opt.tol);
            std::printf("%s after %ld iterations (%ld restarts)\n",
                        r.converged ? "converged" : "NOT converged", r.iters, r.restarts);
            std::printf("residuals (fp64, original problem): primal %.2e  dual %.2e  gap %.2e\n",
                        r.kkt.pres, r.kkt.dres, r.kkt.gap);
            std::printf("objective %.10g\n", r.kkt.pobj);
            std::printf("time: iterations %.3fs  checks %.3fs  setup %.3fs\n", r.iter_seconds,
                        r.check_seconds, r.setup_seconds);
        }
        return r.converged ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
