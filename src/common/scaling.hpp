// Ruiz equilibration and the operator-norm estimate. Both always run in fp64;
// the scaled matrix is only cast down to fp32 afterwards.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "csr.hpp"

// Repeatedly divide row i by sqrt(max |a_ij|) and column j by sqrt(max |a_ij|).
// Dr and Dc accumulate the multipliers, so that
//   A_scaled = diag(Dr) * A_original * diag(Dc).
inline void ruiz(Csr<double>& A, std::vector<double>& Dr, std::vector<double>& Dc, int passes) {
    Dr.assign(A.rows, 1.0);
    Dc.assign(A.cols, 1.0);
    std::vector<double> r(A.rows), c(A.cols);
    for (int p = 0; p < passes; ++p) {
        std::fill(r.begin(), r.end(), 0.0);
        std::fill(c.begin(), c.end(), 0.0);
        for (int i = 0; i < A.rows; ++i)
            for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
                double a = std::fabs(A.val[k]);
                r[i] = std::max(r[i], a);
                c[A.col_idx[k]] = std::max(c[A.col_idx[k]], a);
            }
        for (double& v : r) v = v > 0.0 ? std::sqrt(v) : 1.0;  // empty row: leave alone
        for (double& v : c) v = v > 0.0 ? std::sqrt(v) : 1.0;  // empty column: leave alone
        for (int i = 0; i < A.rows; ++i)
            for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) A.val[k] /= r[i] * c[A.col_idx[k]];
        for (int i = 0; i < A.rows; ++i) Dr[i] /= r[i];
        for (int j = 0; j < A.cols; ++j) Dc[j] /= c[j];
    }
}

// Power iteration on A^T A. Uses only A v and A^T u (the two kernels the
// solver needs anyway). Returns an estimate of the largest singular value,
// which never exceeds the true value by more than rounding.
inline double estimate_norm(const Csr<double>& A, const Csr<double>& At, int iters = 300) {
    std::vector<double> v(A.cols), u(A.rows), w(A.cols);
    unsigned long long s = 88172645463325252ULL;  // fixed seed: reproducible
    for (double& e : v) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        e = 0.5 + double(s % 1000003ULL) / 1000003.0;
    }
    double nv = norm2(v);
    for (double& e : v) e /= nv;
    double est = 0.0;
    for (int it = 0; it < iters; ++it) {
        spmv(A, v.data(), u.data());
        spmv(At, u.data(), w.data());
        double nw = norm2(w);  // ~ sigma_max^2 once v has converged
        if (nw == 0.0) return 0.0;
        est = std::sqrt(nw);
        for (int j = 0; j < A.cols; ++j) v[j] = w[j] / nw;
    }
    return est;
}
