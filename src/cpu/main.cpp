// gpu-pdhg (CPU build): restarted PDHG LP solver with fp64 / fp32 / mixed modes.
//
//   gpu-pdhg instance.bin --precision fp64|fp32|mixed --tol 1e-6 [--json]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "../common/lp.hpp"
#include "pdhg.hpp"

static void usage() {
    std::fprintf(stderr,
                 "usage: gpu-pdhg <instance.bin> [--precision fp64|fp32|mixed] [--tol T]\n"
                 "                [--max-iter N] [--check-every N] [--beta B] [--beta-necessary B]\n"
                 "                [--artificial F] [--no-restart]\n"
                 "                [--no-scale] [--csv file] [--json]\n");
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
        else if (a == "--csv") opt.csv = next();
        else if (a == "--json") json = true;
        else { usage(); return 2; }
    }
    try {
        LP lp = read_lp_bin(path);
        Result r;
        if (precision == "fp64") r = solve_pdhg<double, double>(lp, opt);
        else if (precision == "fp32") r = solve_pdhg<float, float>(lp, opt);
        else if (precision == "mixed") r = solve_pdhg<float, double>(lp, opt);
        else { usage(); return 2; }

        if (json) {
            std::printf(
                "{\"instance\":\"%s\",\"device\":\"cpu\",\"precision\":\"%s\",\"tol\":%.3g,"
                "\"converged\":%s,\"iters\":%ld,\"restarts\":%ld,"
                "\"pres\":%.6e,\"dres\":%.6e,\"gap\":%.6e,\"obj\":%.12g,"
                "\"iter_seconds\":%.6f,\"check_seconds\":%.6f,\"setup_seconds\":%.6f,"
                "\"m\":%d,\"n\":%d,\"nnz\":%zu,\"matrix_bytes\":%zu,\"vector_bytes\":%zu,"
                "\"cast_rel_err\":%.3e,\"norm_est\":%.9g,\"omega\":%.6g,"
                "\"restart\":%s,\"scale\":%s}\n",
                base_name(path).c_str(), precision.c_str(), opt.tol, r.converged ? "true" : "false",
                r.iters, r.restarts, r.kkt.pres, r.kkt.dres, r.kkt.gap, r.kkt.pobj, r.iter_seconds,
                r.check_seconds, r.setup_seconds, lp.m, lp.n, lp.A.nnz(), r.matrix_bytes,
                r.vector_bytes, r.cast_rel_err, r.norm_est, r.omega, opt.restart ? "true" : "false",
                opt.scale ? "true" : "false");
        } else {
            std::printf("%s  m=%d n=%d nnz=%zu  precision=%s tol=%.1e\n", base_name(path).c_str(), lp.m,
                        lp.n, lp.A.nnz(), precision.c_str(), opt.tol);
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
