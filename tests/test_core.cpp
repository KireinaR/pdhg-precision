// Core correctness checks. Run before trusting any benchmark number.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../src/common/csr.hpp"
#include "../src/common/lp.hpp"
#include "../src/common/scaling.hpp"
#include "../src/cpu/pdhg.hpp"

static int failures = 0;
static void check(bool ok, const char* name, double value = 0.0) {
    std::printf("[%s] %s  (%.3e)\n", ok ? "PASS" : "FAIL", name, value);
    if (!ok) ++failures;
}

// The 4x5 example matrix used in the study guide.
static Csr<double> example_matrix() {
    Csr<double> A;
    A.rows = 4; A.cols = 5;
    A.val = {5, 2, 3, 1, 4, 6, 7};
    A.col_idx = {0, 3, 1, 0, 2, 4, 3};
    A.row_ptr = {0, 2, 3, 6, 7};
    return A;
}

static Csr<double> random_matrix(int m, int n, double density, unsigned long long seed) {
    Csr<double> A;
    A.rows = m; A.cols = n; A.row_ptr.push_back(0);
    auto rnd = [&]() {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        return double(seed % 1000003ULL) / 1000003.0;
    };
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j)
            if (rnd() < density) {
                A.col_idx.push_back(j);
                A.val.push_back((rnd() - 0.5) * std::pow(10.0, 4.0 * rnd() - 2.0));  // wide range of sizes
            }
        A.row_ptr.push_back((int)A.val.size());
    }
    return A;
}

template <class TM, class TV>
static double adjoint_error(const Csr<TM>& A) {
    std::vector<TV> x(A.cols), y(A.rows), Ax(A.rows), Aty(A.cols);
    unsigned long long s = 12345;
    auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return double(s % 1000003ULL) / 1000003.0 - 0.5; };
    for (auto& v : x) v = TV(rnd());
    for (auto& v : y) v = TV(rnd());
    spmv(A, x.data(), Ax.data());
    spmv_transpose_scatter(A, y.data(), Aty.data());
    double lhs = 0, rhs = 0, scale = 0;
    for (int i = 0; i < A.rows; ++i) { lhs += double(Ax[i]) * double(y[i]); scale += std::fabs(double(Ax[i]) * double(y[i])); }
    for (int j = 0; j < A.cols; ++j) rhs += double(x[j]) * double(Aty[j]);
    return std::fabs(lhs - rhs) / scale;
}

int main() {
    // 1. Known values for the study-guide matrix.
    {
        Csr<double> A = example_matrix();
        std::vector<double> ones5(5, 1.0), ones4(4, 1.0), Ax(4), Aty(5);
        spmv(A, ones5.data(), Ax.data());
        spmv_transpose_scatter(A, ones4.data(), Aty.data());
        bool ok = Ax == std::vector<double>{7, 3, 11, 7} && Aty == std::vector<double>{6, 3, 4, 9, 6};
        check(ok, "spmv / transpose on the 4x5 example (7 3 11 7 | 6 3 4 9 6)");
    }
    // 2. Adjoint identity <Ax,y> = <x,A^T y>, fp64 and fp32.
    {
        Csr<double> R = random_matrix(200, 300, 0.05, 99);
        double e64 = adjoint_error<double, double>(R);
        check(e64 < 1e-13, "adjoint identity, fp64", e64);
        Csr<float> Rf = convert<float>(R);
        double e32 = adjoint_error<float, float>(Rf);
        check(e32 < 1e-4, "adjoint identity, fp32", e32);
    }
    // 3. Explicit transpose gives the same A^T y as the scatter version.
    {
        Csr<double> R = random_matrix(120, 90, 0.08, 7);
        Csr<double> Rt = transpose(R);
        std::vector<double> y(R.rows), a(R.cols), b(R.cols);
        for (int i = 0; i < R.rows; ++i) y[i] = std::sin(i + 1.0);
        spmv_transpose_scatter(R, y.data(), a.data());
        spmv(Rt, y.data(), b.data());
        double d = 0;
        for (int j = 0; j < R.cols; ++j) d = std::max(d, std::fabs(a[j] - b[j]));
        check(d < 1e-12, "stored transpose matches scatter", d);
    }
    // 4. Ruiz: row/column maxima near 1, and the scaling is recoverable.
    {
        Csr<double> R = random_matrix(150, 200, 0.06, 5), S = R;
        std::vector<double> Dr, Dc;
        ruiz(S, Dr, Dc, 10);
        std::vector<double> rmax(S.rows, 0.0), cmax(S.cols, 0.0);
        double rec = 0.0;
        for (int i = 0; i < S.rows; ++i)
            for (int k = S.row_ptr[i]; k < S.row_ptr[i + 1]; ++k) {
                double a = std::fabs(S.val[k]);
                rmax[i] = std::max(rmax[i], a);
                cmax[S.col_idx[k]] = std::max(cmax[S.col_idx[k]], a);
                rec = std::max(rec, std::fabs(S.val[k] / (Dr[i] * Dc[S.col_idx[k]]) - R.val[k]) / std::fabs(R.val[k]));
            }
        double worst = 0.0;
        for (int i = 0; i < S.rows; ++i) if (rmax[i] > 0) worst = std::max(worst, std::fabs(std::log(rmax[i])));
        for (int j = 0; j < S.cols; ++j) if (cmax[j] > 0) worst = std::max(worst, std::fabs(std::log(cmax[j])));
        check(worst < 0.5, "Ruiz: row and column maxima within a factor 1.65 of 1", std::exp(worst));
        check(rec < 1e-12, "Ruiz: scaling is recoverable", rec);
        Csr<double> B;
        B.rows = 2; B.cols = 2; B.val = {100, 1, 1, 1}; B.col_idx = {0, 1, 0, 1}; B.row_ptr = {0, 2, 4};
        ruiz(B, Dr, Dc, 1);
        check(std::fabs(B.val[0] - 1) + std::fabs(B.val[1] - 0.1) + std::fabs(B.val[2] - 0.1) + std::fabs(B.val[3] - 1) < 1e-14,
              "Ruiz one pass: [[100,1],[1,1]] -> [[1,.1],[.1,1]]");
    }
    // 5. Norm estimate on the diet matrix: 2 + sqrt(2).
    {
        Csr<double> G;
        G.rows = 2; G.cols = 2; G.val = {1, 1, 1, 3}; G.col_idx = {0, 1, 0, 1}; G.row_ptr = {0, 2, 4};
        double est = estimate_norm(G, transpose(G));
        check(std::fabs(est - (2 + std::sqrt(2.0))) < 1e-9, "power iteration gives 3.41421356 on the diet matrix", est);
    }
    // 6. End to end on the diet problem: x = (3,1), y = (1.5,0.5), cost 9.
    {
        LP lp;
        lp.m = 2; lp.n = 2; lp.m_eq = 0;
        lp.A.rows = 2; lp.A.cols = 2; lp.A.val = {1, 1, 1, 3}; lp.A.col_idx = {0, 1, 0, 1}; lp.A.row_ptr = {0, 2, 4};
        lp.b = {4, 6}; lp.c = {2, 3};
        Options opt;
        opt.tol = 1e-9;
        Result r = solve_pdhg<double, double>(lp, opt);
        check(r.converged && std::fabs(r.x[0] - 3) < 1e-6 && std::fabs(r.x[1] - 1) < 1e-6, "diet LP fp64: x = (3, 1)", r.x[0]);
        check(std::fabs(r.kkt.pobj - 9.0) < 1e-6, "diet LP fp64: cost 9", r.kkt.pobj);
        opt.tol = 1e-5;
        Result r32 = solve_pdhg<float, float>(lp, opt);
        check(r32.converged && std::fabs(r32.kkt.pobj - 9.0) < 1e-3, "diet LP fp32: cost 9", r32.kkt.pobj);
        Result rm = solve_pdhg<float, double>(lp, opt);
        check(rm.converged && std::fabs(rm.kkt.pobj - 9.0) < 1e-3, "diet LP mixed: cost 9", rm.kkt.pobj);
        // With scaling and restarts switched off the same problem must still solve (slower).
        Options plain; plain.tol = 1e-6; plain.restart = false; plain.scale = false;
        Result rp = solve_pdhg<double, double>(lp, plain);
        check(rp.converged && std::fabs(rp.kkt.pobj - 9.0) < 1e-4, "diet LP plain PDHG (no restart, no scaling)", rp.kkt.pobj);
        std::printf("      rounds: restarted %ld (restarts %ld), plain %ld\n", r.iters, r.restarts, rp.iters);
    }
    std::printf("%s (%d failures)\n", failures ? "SOME TESTS FAILED" : "ALL TESTS PASSED", failures);
    return failures ? 1 : 0;
}
