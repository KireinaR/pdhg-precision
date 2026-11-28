// Compressed sparse row (CSR) matrix and the two products the solver needs.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

template <class T>
struct Csr {
    int rows = 0, cols = 0;
    std::vector<int> row_ptr;  // size rows + 1; row i is [row_ptr[i], row_ptr[i+1])
    std::vector<int> col_idx;  // size nnz
    std::vector<T> val;        // size nnz

    size_t nnz() const { return val.size(); }
    size_t bytes() const {
        return row_ptr.size() * sizeof(int) + col_idx.size() * sizeof(int) + val.size() * sizeof(T);
    }
};

// y = A x. Every row writes only its own y[i], so rows are independent
// (this is what makes it easy to parallelise). The sum is accumulated in TV.
template <class TM, class TV>
void spmv(const Csr<TM>& A, const TV* x, TV* y) {
    for (int i = 0; i < A.rows; ++i) {
        TV s = TV(0);
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k)
            s += static_cast<TV>(A.val[k]) * x[A.col_idx[k]];
        y[i] = s;
    }
}

// out = A^T y using only A's own CSR arrays. Different rows can write to the
// same out[j], so this does not parallelise without atomics. Used as a
// reference and for fp64 residual evaluation on the host.
template <class TM, class TV>
void spmv_transpose_scatter(const Csr<TM>& A, const TV* y, TV* out) {
    std::fill(out, out + A.cols, TV(0));
    for (int i = 0; i < A.rows; ++i)
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k)
            out[A.col_idx[k]] += static_cast<TV>(A.val[k]) * y[i];
}

// Explicit transpose, itself stored as CSR. A^T y then becomes an ordinary
// row-by-row product (extra memory, repeatable results).
template <class T>
Csr<T> transpose(const Csr<T>& A) {
    Csr<T> B;
    B.rows = A.cols;
    B.cols = A.rows;
    B.row_ptr.assign(B.rows + 1, 0);
    for (size_t k = 0; k < A.nnz(); ++k) B.row_ptr[A.col_idx[k] + 1]++;
    for (int j = 0; j < B.rows; ++j) B.row_ptr[j + 1] += B.row_ptr[j];
    B.col_idx.resize(A.nnz());
    B.val.resize(A.nnz());
    std::vector<int> next(B.row_ptr.begin(), B.row_ptr.end() - 1);
    for (int i = 0; i < A.rows; ++i)
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            int pos = next[A.col_idx[k]]++;
            B.col_idx[pos] = i;
            B.val[pos] = A.val[k];
        }
    return B;
}

// Copy a matrix into another value type (the structure is unchanged).
template <class TD, class TS>
Csr<TD> convert(const Csr<TS>& A) {
    Csr<TD> B;
    B.rows = A.rows;
    B.cols = A.cols;
    B.row_ptr = A.row_ptr;
    B.col_idx = A.col_idx;
    B.val.resize(A.val.size());
    for (size_t k = 0; k < A.val.size(); ++k) B.val[k] = static_cast<TD>(A.val[k]);
    return B;
}

template <class T>
double norm2(const std::vector<T>& v) {
    double s = 0.0;
    for (T e : v) s += double(e) * double(e);
    return std::sqrt(s);
}
