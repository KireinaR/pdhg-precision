// The LP form the solver works on, and a reader for the binary file written
// by tools/convert_mps.py.
//
//   minimise    c^T x + obj_const
//   subject to  (A x)_i  = b_i   for the first m_eq rows
//               (A x)_i >= b_i   for the remaining rows
//               x >= 0
//
// Dual: y free on equality rows, y >= 0 on inequality rows.
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "csr.hpp"

struct LP {
    int m = 0, n = 0, m_eq = 0;
    Csr<double> A;
    std::vector<double> b, c;
    double obj_const = 0.0;
};

namespace lp_io {
inline void read_exact(FILE* f, void* dst, size_t bytes, const char* what) {
    if (bytes && std::fread(dst, 1, bytes, f) != bytes)
        throw std::runtime_error(std::string("short read while reading ") + what);
}
}  // namespace lp_io

// File layout (little endian):
//   int32 magic(0x50444831) m n m_eq nnz | float64 obj_const
//   int32 row_ptr[m+1] | int32 col_idx[nnz] | float64 val[nnz]
//   float64 b[m] | float64 c[n]
inline LP read_lp_bin(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    struct Closer { FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    int32_t hdr[5];
    lp_io::read_exact(f, hdr, sizeof(hdr), "header");
    if (hdr[0] != 0x50444831) throw std::runtime_error("bad magic in " + path);
    LP lp;
    lp.m = hdr[1];
    lp.n = hdr[2];
    lp.m_eq = hdr[3];
    int nnz = hdr[4];
    lp_io::read_exact(f, &lp.obj_const, sizeof(double), "obj_const");
    lp.A.rows = lp.m;
    lp.A.cols = lp.n;
    lp.A.row_ptr.resize(lp.m + 1);
    lp.A.col_idx.resize(nnz);
    lp.A.val.resize(nnz);
    lp.b.resize(lp.m);
    lp.c.resize(lp.n);
    lp_io::read_exact(f, lp.A.row_ptr.data(), sizeof(int) * (lp.m + 1), "row_ptr");
    lp_io::read_exact(f, lp.A.col_idx.data(), sizeof(int) * nnz, "col_idx");
    lp_io::read_exact(f, lp.A.val.data(), sizeof(double) * nnz, "val");
    lp_io::read_exact(f, lp.b.data(), sizeof(double) * lp.m, "b");
    lp_io::read_exact(f, lp.c.data(), sizeof(double) * lp.n, "c");
    if (lp.A.row_ptr[lp.m] != nnz) throw std::runtime_error("row_ptr/nnz mismatch in " + path);
    return lp;
}
