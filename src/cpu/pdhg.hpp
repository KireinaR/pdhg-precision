// Restarted PDHG for  min c^T x  s.t. Ax = b (first m_eq rows), Ax >= b (rest), x >= 0.
//
// Two type parameters control the precision study:
//   TM  value type of the stored matrix (and its stored transpose)
//   TV  type of the iterates, vectors and sums
//     fp64   : TM = double, TV = double
//     fp32   : TM = float,  TV = float   (everything in float, including sums)
//     mixed  : TM = float,  TV = double  (float matrix, double vectors and sums)
//
// Scaling, the norm estimate and every convergence check run in fp64 against
// the ORIGINAL (unscaled) problem data, so a low-precision run cannot grade
// its own homework.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../common/csr.hpp"
#include "../common/lp.hpp"
#include "../common/scaling.hpp"

struct Options {
    double tol = 1e-4;       // relative KKT tolerance (all three residuals)
    long max_iter = 200000;
    int check_every = 64;    // iterations between convergence/restart checks
    // Restart rule (same three conditions and defaults as cuPDLP.jl, which applies PDLP's scheme to a KKT score):
    // the candidate is the better of the current iterate and the running average; restart to it if
    //   (1) score <= beta * score at last restart                      (sufficient decay), or
    //   (2) score <= beta_necessary * last AND score got worse since the previous check (stalled), or
    //   (3) iterations since last restart >= artificial * total iterations (artificial restart).
    double beta = 0.2;
    double beta_necessary = 0.8;
    double artificial = 0.36;
    bool restart = true;
    bool scale = true;
    int ruiz_passes = 10;
    double eta = 0.9;        // step factor: tau * sigma * ||A||^2 = eta^2 < 1
    std::string csv;         // optional per-check log
};

// Shared by the CPU and GPU solvers so both make identical restart decisions.
struct RestartRule {
    double err_last = 0.0;  // score at the last restart (or at the start)
    double prev = 1e300;    // candidate score at the previous check
    long k_last = 0;        // iteration of the last restart
    bool decide(double s, long k, const Options& o) {
        bool r = s <= o.beta * err_last || (s <= o.beta_necessary * err_last && s > prev) ||
                 double(k - k_last) >= o.artificial * double(k);
        prev = r ? 1e300 : s;
        if (r) { err_last = s; k_last = k; }
        return r;
    }
};

struct Kkt {
    double pres = 0, dres = 0, gap = 0, pobj = 0, dobj = 0;
    double worst() const { return std::max({pres, dres, gap}); }
    double score() const { return std::sqrt(pres * pres + dres * dres + gap * gap); }
};

struct Result {
    bool converged = false;
    long iters = 0;
    long restarts = 0;
    Kkt kkt;                      // residuals of the returned point, fp64, original problem
    double iter_seconds = 0;      // time in the PDHG iterations
    double check_seconds = 0;     // time in fp64 checks
    double setup_seconds = 0;     // scaling, transpose, norm estimate, casts
    size_t matrix_bytes = 0;      // stored A and A^T in TM
    size_t vector_bytes = 0;      // iterate vectors in TV
    double cast_rel_err = 0;      // worst relative error from casting matrix values to TM
    double norm_est = 0;
    double omega = 1;
    std::vector<double> x, y;     // solution in original units
};

// fp64 evaluation of the three relative KKT residuals on the original problem.
class Evaluator {
public:
    explicit Evaluator(const LP& lp)
        : lp_(lp), Ax_(lp.m), Aty_(lp.n), nb_(norm2(lp.b)), nc_(norm2(lp.c)) {}

    Kkt eval(const std::vector<double>& x, const std::vector<double>& y) {
        spmv(lp_.A, x.data(), Ax_.data());
        spmv_transpose_scatter(lp_.A, y.data(), Aty_.data());
        double p = 0.0, d = 0.0, cx = 0.0, by = 0.0;
        for (int i = 0; i < lp_.m; ++i) {
            double r = lp_.b[i] - Ax_[i];                  // positive = requirement not met
            if (i < lp_.m_eq || r > 0.0) p += r * r;       // equality: any miss; inequality: shortfall only
            by += lp_.b[i] * y[i];
        }
        for (int j = 0; j < lp_.n; ++j) {
            double t = lp_.c[j] - Aty_[j];                 // negative = variable underpriced
            if (t < 0.0) d += t * t;
            cx += lp_.c[j] * x[j];
        }
        Kkt k;
        k.pres = std::sqrt(p) / (1.0 + nb_);
        k.dres = std::sqrt(d) / (1.0 + nc_);
        k.gap = std::fabs(cx - by) / (1.0 + std::fabs(cx) + std::fabs(by));
        k.pobj = cx + lp_.obj_const;
        k.dobj = by + lp_.obj_const;
        return k;
    }

private:
    const LP& lp_;
    std::vector<double> Ax_, Aty_;
    double nb_, nc_;
};

template <class TM, class TV>
Result solve_pdhg(const LP& lp, const Options& opt) {
    using clock = std::chrono::steady_clock;
    auto secs = [](clock::time_point a, clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    const int m = lp.m, n = lp.n, m_eq = lp.m_eq;
    Result res;
    auto t_setup = clock::now();

    // ---- setup, always in fp64 ----
    Csr<double> As = lp.A;
    std::vector<double> bs = lp.b, cs = lp.c, Dr(m, 1.0), Dc(n, 1.0);
    if (opt.scale) ruiz(As, Dr, Dc, opt.ruiz_passes);
    for (int i = 0; i < m; ++i) bs[i] *= Dr[i];
    for (int j = 0; j < n; ++j) cs[j] *= Dc[j];
    Csr<double> Ast = transpose(As);
    double nrm = 1.02 * estimate_norm(As, Ast);  // small safety margin
    if (!(nrm > 0.0)) nrm = 1.0;
    double nb = norm2(bs), nc = norm2(cs);
    double omega = (nb > 0.0 && nc > 0.0) ? nc / nb : 1.0;  // fixed primal weight
    const TV tau = static_cast<TV>(opt.eta / (omega * nrm));
    const TV sigma = static_cast<TV>(opt.eta * omega / nrm);

    Csr<TM> M = convert<TM>(As), Mt = convert<TM>(Ast);
    double cast_err = 0.0;
    for (size_t k = 0; k < As.nnz(); ++k)
        if (As.val[k] != 0.0)
            cast_err = std::max(cast_err, std::fabs(double(M.val[k]) - As.val[k]) / std::fabs(As.val[k]));

    std::vector<TV> b(m), c(n);
    for (int i = 0; i < m; ++i) b[i] = static_cast<TV>(bs[i]);  // explicit narrowing for fp32
    for (int j = 0; j < n; ++j) c[j] = static_cast<TV>(cs[j]);
    std::vector<TV> x(n, TV(0)), xn(n), xb(n), Aty(n);
    std::vector<TV> y(m, TV(0)), Ax(m);
    // Running averages are kept in double in every mode: in float, (x - xa)/count is absorbed by
    // rounding once count is large, which would add an artifact unrelated to the PDHG arithmetic.
    std::vector<double> xa(n, 0.0), ya(m, 0.0);

    Evaluator ev(lp);
    std::vector<double> x0(n), y0(m);
    auto eval_state = [&](const auto& xs, const auto& ys) {
        for (int j = 0; j < n; ++j) x0[j] = Dc[j] * double(xs[j]);  // undo scaling
        for (int i = 0; i < m; ++i) y0[i] = Dr[i] * double(ys[i]);
        return ev.eval(x0, y0);
    };
    RestartRule rule;
    rule.err_last = eval_state(x, y).score();
    const int check_every = opt.check_every > 0 ? opt.check_every : 1;
    res.setup_seconds = secs(t_setup, clock::now());

    FILE* csv = nullptr;
    if (!opt.csv.empty()) {
        csv = std::fopen(opt.csv.c_str(), "w");
        if (csv) std::fprintf(csv, "iter,pres,dres,gap,obj,iter_seconds\n");
    }

    // ---- iterations ----
    double count = 0.0;
    Kkt cur;
    bool converged = false;
    double check_seconds = 0.0;
    auto t_loop = clock::now();
    long k = 1;
    for (; k <= opt.max_iter; ++k) {
        // plan reacts to prices
        spmv(Mt, y.data(), Aty.data());
        for (int j = 0; j < n; ++j) {
            TV v = x[j] - tau * (c[j] - Aty[j]);
            xn[j] = v > TV(0) ? v : TV(0);
            xb[j] = TV(2) * xn[j] - x[j];  // prediction
        }
        // prices react to the predicted plan
        spmv(M, xb.data(), Ax.data());
        for (int i = 0; i < m; ++i) {
            TV v = y[i] + sigma * (b[i] - Ax[i]);
            y[i] = (i < m_eq || v > TV(0)) ? v : TV(0);
        }
        x.swap(xn);
        // running averages since the last restart (double)
        count += 1.0;
        for (int j = 0; j < n; ++j) xa[j] += (double(x[j]) - xa[j]) / count;
        for (int i = 0; i < m; ++i) ya[i] += (double(y[i]) - ya[i]) / count;

        if (k % check_every == 0) {
            auto tc = clock::now();
            bool on_avg = false;
            if (opt.restart) {
                Kkt avg = eval_state(xa, ya);
                Kkt now = eval_state(x, y);  // evaluated last, so x0/y0 hold the current iterate
                on_avg = avg.score() < now.score();
                cur = on_avg ? avg : now;
            } else {
                cur = eval_state(x, y);
            }
            converged = cur.worst() < opt.tol;
            if (converged) {
                if (on_avg) eval_state(xa, ya);  // return the (double) average, not the iterate
            } else if (opt.restart && rule.decide(cur.score(), k, opt)) {
                if (on_avg) {
                    for (int j = 0; j < n; ++j) x[j] = static_cast<TV>(xa[j]);
                    for (int i = 0; i < m; ++i) y[i] = static_cast<TV>(ya[i]);
                }
                std::fill(xa.begin(), xa.end(), 0.0);
                std::fill(ya.begin(), ya.end(), 0.0);
                count = 0.0;
                ++res.restarts;
            }
            double dt = secs(tc, clock::now());
            check_seconds += dt;
            if (csv)
                std::fprintf(csv, "%ld,%.6e,%.6e,%.6e,%.12g,%.6f\n", k, cur.pres, cur.dres, cur.gap,
                             cur.pobj, secs(t_loop, clock::now()) - check_seconds);
            if (converged) break;
        }
    }
    double loop_seconds = secs(t_loop, clock::now());
    if (!converged) {
        k = opt.max_iter;
        cur = eval_state(x, y);  // residuals of the final iterate
    }
    if (csv) std::fclose(csv);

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
    return res;
}
