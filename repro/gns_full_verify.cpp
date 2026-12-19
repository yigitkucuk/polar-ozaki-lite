#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

// ============================================================================
// Exact IEEE-754 FP16 (native ARM64 _Float16) and exact RNE BF16 arithmetic.
// Every GEMM accumulates in FP32 and rounds outputs once to the target dtype,
// matching Hopper/Blackwell Tensor Core GEMM semantics.
// ============================================================================

struct FP16 {
    using storage = _Float16;
    static inline float r(float x) { return static_cast<float>(static_cast<_Float16>(x)); }
    static inline const char* name() { return "FP16"; }
};

struct BF16 {
    static inline float r(float x) {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        if ((u & 0x7f800000u) == 0x7f800000u) return x; // NaN/Inf passthrough
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7fffu + lsb; // round-to-nearest-even
        u &= 0xffff0000u;
        float y;
        std::memcpy(&y, &u, 4);
        return y;
    }
    static inline const char* name() { return "BF16"; }
};

using Mat = std::vector<float>;
using MatD = std::vector<double>;

// C = alpha * op(A) * op(B) + beta * C, rounded once to dtype T.
// sym_mode: 0 = full GEMM, 1 = compute lower triangle (i>=j) and mirror to upper (matches QuACK TriangularTileScheduler),
//           2 = compute upper triangle (i<=j) and mirror to lower.
template <typename T>
void gemm_f32acc(const Mat& A, const Mat& B, Mat& C,
                 int M, int N, int K,
                 bool tA, bool tB,
                 float alpha, float beta,
                 const Mat* Cin, int sym_mode, float diag_shift = 0.0f) {
    Mat out(M * N, 0.0f);
    for (int i = 0; i < M; ++i) {
        int j_start = 0, j_end = N;
        if (sym_mode == 1) { j_start = 0; j_end = i + 1; }
        else if (sym_mode == 2) { j_start = i; j_end = N; }
        for (int j = j_start; j < j_end; ++j) {
            float acc = 0.0f;
            if (!tA && !tB) {
                const float* arow = &A[i * K];
                for (int k = 0; k < K; ++k) acc += arow[k] * B[k * N + j];
            } else if (!tA && tB) {
                const float* arow = &A[i * K];
                const float* brow = &B[j * K];
                for (int k = 0; k < K; ++k) acc += arow[k] * brow[k];
            } else if (tA && !tB) {
                for (int k = 0; k < K; ++k) acc += A[k * M + i] * B[k * N + j];
            } else {
                for (int k = 0; k < K; ++k) acc += A[k * M + i] * B[j * K + k];
            }
            float val = alpha * acc;
            if (Cin && beta != 0.0f) val += beta * (*Cin)[i * N + j];
            if (i == j && diag_shift != 0.0f) val += diag_shift;
            float rv = T::r(val);
            out[i * N + j] = rv;
            if (sym_mode != 0 && i != j) out[j * M + i] = rv;
        }
    }
    C.swap(out);
}

// Ozaki 2-limb split: X = X_h + X_l where X_h = T::r(X), X_l = T::r(X - X_h).
// Note: if matrix is stored in FP32 and split into two T limbs (matching 2-buffer fused epilogue split).
template <typename T>
static inline void split_mat(const Mat& X, Mat& Xh, Mat& Xl) {
    Xh.resize(X.size());
    Xl.resize(X.size());
    for (size_t i = 0; i < X.size(); ++i) {
        float h = T::r(X[i]);
        Xh[i] = h;
        Xl[i] = T::r(X[i] - h);
    }
}

// 3-GEMM Karatsuba-style Ozaki product: (Ah+Al)*(Bh+Bl) ~= Ah*Bh + Ah*Bl + Al*Bh
// Computed in FP32 accumulation and returned in FP32 (before split or rounding).
template <typename T>
void gemm_oz3_f32out(const Mat& Ah, const Mat& Al, const Mat& Bh, const Mat& Bl,
                     Mat& out, int M, int N, int K, bool tA, bool tB,
                     float alpha, float beta, const Mat* Cin, int sym_mode, float diag_shift = 0.0f) {
    Mat C(M * N, 0.0f);
    for (int i = 0; i < M; ++i) {
        int j0 = (sym_mode == 2) ? i : 0;
        int j1 = (sym_mode == 1) ? (i + 1) : N;
        for (int j = j0; j < j1; ++j) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            for (int k = 0; k < K; ++k) {
                int ia = tA ? (k * M + i) : (i * K + k);
                int ib = tB ? (j * K + k) : (k * N + j);
                s0 += Ah[ia] * Bh[ib];
                s1 += Ah[ia] * Bl[ib];
                s2 += Al[ia] * Bh[ib];
            }
            float val = alpha * (s0 + s1 + s2);
            if (Cin && beta != 0.0f) val += beta * (*Cin)[i * N + j];
            if (i == j && diag_shift != 0.0f) val += diag_shift;
            C[i * N + j] = val;
            if (sym_mode != 0 && i != j) C[j * M + i] = val;
        }
    }
    out.swap(C);
}

// Note: on GPU, Polar-Ozaki computes each of the 3 products separately on Tensor Cores:
// P0 = (Ah @ Bh) in FP32 (or rounded? Wait: on Tensor Core MMA accumulators stay FP32 inside fused kernel!
// If split into 3 separate GEMM calls, each accumulates in FP32 and can sum in FP32 register/epilogue,
// which is exact to FP32). What if output is 2 limbs (h, l)? Sum in FP32 then split into (h, l).
template <typename T>
void gemm_oz3_split(const Mat& Ah, const Mat& Al, const Mat& Bh, const Mat& Bl,
                    Mat& Ch, Mat& Cl, int M, int N, int K, bool tA, bool tB,
                    float alpha, float beta, const Mat* Cin, int sym_mode, float diag_shift = 0.0f) {
    Mat C;
    gemm_oz3_f32out<T>(Ah, Al, Bh, Bl, C, M, N, K, tA, tB, alpha, beta, Cin, sym_mode, diag_shift);
    split_mat<T>(C, Ch, Cl);
}

// Also: 1-limb Gram matrix XX^T with 2-limb output? No, XX^T takes 1-limb X, outputs exact FP32 accumulated into 2 limbs (Gh, Gl) = (T::r(G), T::r(G-Gh))!
// That costs only 1*alpha*n^3!
template <typename T>
void gram_f32_to_split(const Mat& X, Mat& Gh, Mat& Gl, int n, int m, bool tall_skinny) {
    Mat G(n * n, 0.0f);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            float acc = 0.0f;
            if (!tall_skinny) {
                for (int k = 0; k < m; ++k) acc += X[i * m + k] * X[j * m + k];
            } else {
                for (int k = 0; k < m; ++k) acc += X[k * n + i] * X[k * n + j];
            }
            G[i * n + j] = acc;
            G[j * n + i] = acc;
        }
    }
    split_mat<T>(G, Gh, Gl);
}

// ============================================================================
// Exact FP64 Jacobi SVD / symmetric eigendecomposition for metrics (n <= 256).
// ============================================================================
static double max_sv_power(const Mat& A, int rows, int cols, int iters = 40) {
    for (float v : A) if (!std::isfinite(v)) return INFINITY;
    bool wide = (rows <= cols);
    int n = wide ? rows : cols;
    int m = wide ? cols : rows;
    std::vector<double> G(n * n, 0.0);
    // Compute smaller Gram in FP64 (Wait: avoid overflow in squaring by scaling first!)
    double scale = 0.0;
    for (float v : A) scale = std::max(scale, std::abs((double)v));
    if (scale == 0.0) return 0.0;
    if (!std::isfinite(scale)) return INFINITY;
    std::vector<double> As(A.size());
    for (size_t i = 0; i < A.size(); ++i) As[i] = (double)A[i] / scale;
    // Power iteration directly on As (no Gram squaring loss of small SV; for largest SV this is very accurate)
    std::vector<double> u(n, 0.0), v(m, 0.0);
    std::mt19937_64 rng(12345);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (int i = 0; i < n; ++i) u[i] = nd(rng);
    double nrm = 0.0;
    for (double x : u) nrm += x * x;
    nrm = std::sqrt(nrm);
    for (double& x : u) x /= nrm;
    double sv = 0.0;
    for (int it = 0; it < iters; ++it) {
        std::fill(v.begin(), v.end(), 0.0);
        if (wide) {
            for (int i = 0; i < n; ++i) {
                double ui = u[i];
                for (int j = 0; j < m; ++j) v[j] += ui * As[i * m + j];
            }
        } else {
            for (int i = 0; i < m; ++i) {
                double s = 0.0;
                for (int j = 0; j < n; ++j) s += As[i * n + j] * u[j];
                v[i] = s;
            }
        }
        double vn = 0.0;
        for (double x : v) vn += x * x;
        vn = std::sqrt(vn);
        if (vn == 0.0) return 0.0;
        for (double& x : v) x /= vn;
        std::fill(u.begin(), u.end(), 0.0);
        if (wide) {
            for (int i = 0; i < n; ++i) {
                double s = 0.0;
                for (int j = 0; j < m; ++j) s += As[i * m + j] * v[j];
                u[i] = s;
            }
        } else {
            for (int i = 0; i < m; ++i) {
                double vi = v[i];
                for (int j = 0; j < n; ++j) u[j] += As[i * n + j] * vi;
            }
        }
        double un = 0.0;
        for (double x : u) un += x * x;
        un = std::sqrt(un);
        if (un == 0.0) return 0.0;
        sv = un;
        for (double& x : u) x /= un;
    }
    return sv * scale;
}

static void random_orthonormal(std::mt19937_64& rng, int rows, int cols, MatD& Q) {
    // Generate rows x cols matrix with orthonormal columns (rows >= cols) via MGS twice.
    std::normal_distribution<double> nd(0.0, 1.0);
    Q.assign(rows * cols, 0.0);
    for (int i = 0; i < rows * cols; ++i) Q[i] = nd(rng);
    for (int j = 0; j < cols; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < j; ++k) {
                double dot = 0.0;
                for (int i = 0; i < rows; ++i) dot += Q[i * cols + k] * Q[i * cols + j];
                for (int i = 0; i < rows; ++i) Q[i * cols + j] -= dot * Q[i * cols + k];
            }
        }
        double nrm = 0.0;
        for (int i = 0; i < rows; ++i) nrm += Q[i * cols + j] * Q[i * cols + j];
        nrm = std::sqrt(nrm);
        for (int i = 0; i < rows; ++i) Q[i * cols + j] /= nrm;
    }
}

struct TestMat {
    int rows, cols, n, m;
    bool tall;
    Mat X0;       // normalized by ||X||_F + 1e-7 in FP32
    MatD U, V;    // U: n x n (for wide, left singular vectors of X; for tall, right), V: m x n
    // Convention: if wide (n x m), X = U * diag(s) * V^T. If tall (m x n), X = V * diag(s) * U^T.
};

static TestMat make_matrix(uint64_t seed, int n, int m, bool tall, const std::vector<double>& spec, bool spec_norm = false) {
    std::mt19937_64 rng(seed);
    TestMat tm;
    tm.n = n; tm.m = m; tm.tall = tall;
    tm.rows = tall ? m : n;
    tm.cols = tall ? n : m;
    random_orthonormal(rng, n, n, tm.U);
    random_orthonormal(rng, m, n, tm.V);
    MatD Xd(tm.rows * tm.cols, 0.0);
    double fn2 = 0.0, smax = 0.0;
    for (double s : spec) { fn2 += s * s; smax = std::max(smax, s); }
    double denom = spec_norm ? (smax + 1e-7) : (std::sqrt(fn2) + 1e-7);
    if (!tall) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < m; ++j) {
                double acc = 0.0;
                for (int k = 0; k < n; ++k) acc += tm.U[i * n + k] * (spec[k] / denom) * tm.V[j * n + k];
                Xd[i * m + j] = acc;
            }
    } else {
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                double acc = 0.0;
                for (int k = 0; k < n; ++k) acc += tm.V[i * n + k] * (spec[k] / denom) * tm.U[j * n + k];
                Xd[i * n + j] = acc;
            }
    }
    tm.X0.resize(Xd.size());
    for (size_t i = 0; i < Xd.size(); ++i) tm.X0[i] = static_cast<float>(Xd[i]);
    return tm;
}

struct Metrics {
    double spec = 0;
    double off_spec = 0;
    double off_fro = 0;
    double polar_err = 0;
    double diag_min = 0, diag_max = 0;
    bool finite = true;
};

static Metrics eval_metrics(const TestMat& tm, const Mat& Xout) {
    Metrics mt;
    for (float v : Xout) {
        if (!std::isfinite(v)) {
            mt.finite = false;
            mt.spec = mt.off_spec = mt.off_fro = mt.polar_err = INFINITY;
            return mt;
        }
    }
    int n = tm.n, m = tm.m;
    // Compute Y = U^T Xout V (wide) or U^T Xout^T V (tall) in FP64 -> n x n
    // First T = Xout * V (n x n) for wide, or V^T * Xout (n x n) for tall
    MatD Y(n * n, 0.0);
    if (!tm.tall) {
        MatD T(n * n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < n; ++k) {
                double acc = 0.0;
                for (int j = 0; j < m; ++j) acc += (double)Xout[i * m + j] * tm.V[j * n + k];
                T[i * n + k] = acc;
            }
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < n; ++k) {
                double acc = 0.0;
                for (int i = 0; i < n; ++i) acc += tm.U[i * n + r] * T[i * n + k];
                Y[r * n + k] = acc;
            }
    } else {
        MatD T(n * n, 0.0);
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < n; ++j) {
                double acc = 0.0;
                for (int i = 0; i < m; ++i) acc += tm.V[i * n + k] * (double)Xout[i * n + j];
                T[k * n + j] = acc;
            }
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < n; ++k) {
                double acc = 0.0;
                for (int j = 0; j < n; ++j) acc += tm.U[j * n + r] * T[k * n + j];
                Y[r * n + k] = acc;
            }
    }
    double off2 = 0.0, dmin = 1e30, dmax = -1e30;
    Mat offM(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) {
                dmin = std::min(dmin, Y[i * n + j]);
                dmax = std::max(dmax, Y[i * n + j]);
            } else {
                off2 += Y[i * n + j] * Y[i * n + j];
                offM[i * n + j] = (float)Y[i * n + j];
            }
        }
    }
    mt.diag_min = dmin;
    mt.diag_max = dmax;
    mt.off_fro = std::sqrt(off2 / n);
    mt.off_spec = max_sv_power(offM, n, n, 35);
    mt.spec = max_sv_power(Xout, tm.rows, tm.cols, 40);
    // polar_err = ||Xout - polar(X0)||_F / sqrt(n)
    double perr2 = 0.0;
    if (!tm.tall) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < m; ++j) {
                double p = 0.0;
                for (int k = 0; k < n; ++k) p += tm.U[i * n + k] * tm.V[j * n + k];
                double d = (double)Xout[i * m + j] - p;
                perr2 += d * d;
            }
    } else {
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                double p = 0.0;
                for (int k = 0; k < n; ++k) p += tm.V[i * n + k] * tm.U[j * n + k];
                double d = (double)Xout[i * n + j] - p;
                perr2 += d * d;
            }
    }
    mt.polar_err = std::sqrt(perr2 / n);
    return mt;
}

// ============================================================================
// Polynomial coefficient sets (verified directly from repo files).
// ============================================================================
struct Coeff { double a, b, c; };

static std::vector<Coeff> make_pe_coeffs(double sf, bool center_last, double center_factor = 1.0795859163621828) {
    static const Coeff raw[5] = {
        {8.28721201814563, -23.595886519098837, 17.300387312530933},
        {4.107059111542203, -2.9478499167379106, 0.5448431082926601},
        {3.9486908534822946, -2.908902115962949, 0.5518191394370137},
        {3.3184196573706015, -2.488488024314874, 0.51004894012372},
        {2.300652019954817, -1.6689039845747493, 0.4188073119525673},
    };
    std::vector<Coeff> out(5);
    for (int i = 0; i < 5; ++i) {
        out[i] = {raw[i].a / sf, raw[i].b / std::pow(sf, 3), raw[i].c / std::pow(sf, 5)};
    }
    if (center_last) {
        out[4].a *= center_factor;
        out[4].b *= center_factor;
        out[4].c *= center_factor;
    }
    return out;
}

static std::vector<Coeff> make_stress_coeffs() {
    // Exact coeffs from Dao-AILab/gram-newton-schulz/tests/stress_test.py (sf=1.01 on first 4, last raw)
    static const Coeff raw[5] = {
        {8.28721201814563, -23.595886519098837, 17.300387312530933},
        {4.107059111542203, -2.9478499167379106, 0.5448431082926601},
        {3.9486908534822946, -2.908902115962949, 0.5518191394370137},
        {3.3184196573706015, -2.488488024314874, 0.51004894012372},
        {2.300652019954817, -1.6689039845747493, 0.4188073119525673},
    };
    std::vector<Coeff> out(5);
    for (int i = 0; i < 4; ++i)
        out[i] = {raw[i].a / 1.01, raw[i].b / std::pow(1.01, 3), raw[i].c / std::pow(1.01, 5)};
    out[4] = raw[4];
    return out;
}

// Compute exact final upper bound of a 5-step quintic composition on [0.001, 1]
static double exact_upper_bound(const std::vector<Coeff>& cs) {
    double hi = 0.0;
    for (int k = 1; k <= 10000; ++k) {
        double x = (k <= 2000) ? (0.001 * std::pow(1000.0, (double)(k - 1) / 1999.0))
                               : ((double)(k - 2000) / 8000.0);
        for (const auto& cf : cs) {
            double x2 = x * x;
            x = x * (cf.a + x2 * (cf.b + x2 * cf.c));
        }
        hi = std::max(hi, x);
    }
    return hi;
}

// ============================================================================
// GNS runner with configurable order, sym modes, explicit +aI vs implicit +aQ.
// ============================================================================
struct GNSConfig {
    std::string label;
    bool q_left_z;       // true: Q @ Z ; false: Z @ Q
    int q_sym;           // 0 full, 1 symL, 2 symU
    int rz_sym;          // 0 full, 1 symL, 2 symU
    int r_sym;           // 0 full, 1 symL, 2 symU
    bool explicit_aI;    // true: form Z_hat = Z + a*I rounded to T, then Q = Q_old @ Z_hat (or Z_hat @ Q_old)
    bool rz_left_z;      // false: R @ Z ; true: Z @ R
    std::vector<int> resets;
};

template <typename T>
Mat run_gns(const TestMat& tm, const std::vector<Coeff>& cs, const GNSConfig& cfg) {
    int n = tm.n, m = tm.m;
    bool tall = tm.tall;
    Mat X(tm.X0.size());
    for (size_t i = 0; i < X.size(); ++i) X[i] = T::r(tm.X0[i]);

    auto make_gram = [&](const Mat& Xcur, Mat& R) {
        if (tall) gemm_f32acc<T>(Xcur, Xcur, R, n, n, m, true, false, 1.0f, 0.0f, nullptr, 1);
        else      gemm_f32acc<T>(Xcur, Xcur, R, n, n, m, false, true, 1.0f, 0.0f, nullptr, 1);
    };
    auto is_reset = [&](int i) {
        for (int r : cfg.resets) if (r == i) return true;
        return false;
    };

    Mat R, Q, Z, RZ;
    make_gram(X, R);

    for (int i = 0; i < (int)cs.size(); ++i) {
        float a = (float)cs[i].a, b = (float)cs[i].b, c = (float)cs[i].c;
        if (i != 0 && is_reset(i)) {
            if (tall) gemm_f32acc<T>(X, Q, X, m, n, n, false, false, 1.0f, 0.0f, nullptr, 0);
            else      gemm_f32acc<T>(Q, X, X, n, m, n, false, false, 1.0f, 0.0f, nullptr, 0);
            make_gram(X, R);
            Q.clear();
        }
        bool fresh = (i == 0 || is_reset(i));
        if (cfg.explicit_aI) {
            gemm_f32acc<T>(R, R, Z, n, n, n, false, false, c, b, &R, 1, a);
            if (fresh) {
                Q = Z;
            } else {
                if (cfg.q_left_z) gemm_f32acc<T>(Q, Z, Q, n, n, n, false, false, 1.0f, 0.0f, nullptr, cfg.q_sym);
                else              gemm_f32acc<T>(Z, Q, Q, n, n, n, false, false, 1.0f, 0.0f, nullptr, cfg.q_sym);
            }
            if (i < (int)cs.size() - 1 && !is_reset(i + 1)) {
                if (!cfg.rz_left_z) gemm_f32acc<T>(R, Z, RZ, n, n, n, false, false, 1.0f, 0.0f, nullptr, cfg.rz_sym);
                else                gemm_f32acc<T>(Z, R, RZ, n, n, n, false, false, 1.0f, 0.0f, nullptr, cfg.rz_sym);
                gemm_f32acc<T>(Z, RZ, R, n, n, n, false, false, 1.0f, 0.0f, nullptr, cfg.r_sym);
            }
        } else {
            gemm_f32acc<T>(R, R, Z, n, n, n, false, false, c, b, &R, 1, 0.0f);
            if (fresh) {
                Q.resize(n * n);
                for (int r = 0; r < n; ++r)
                    for (int col = 0; col < n; ++col)
                        Q[r * n + col] = T::r(Z[r * n + col] + (r == col ? a : 0.0f));
            } else {
                if (cfg.q_left_z) gemm_f32acc<T>(Q, Z, Q, n, n, n, false, false, 1.0f, a, &Q, cfg.q_sym);
                else              gemm_f32acc<T>(Z, Q, Q, n, n, n, false, false, 1.0f, a, &Q, cfg.q_sym);
            }
            if (i < (int)cs.size() - 1 && !is_reset(i + 1)) {
                if (!cfg.rz_left_z) gemm_f32acc<T>(R, Z, RZ, n, n, n, false, false, 1.0f, a, &R, cfg.rz_sym);
                else                gemm_f32acc<T>(Z, R, RZ, n, n, n, false, false, 1.0f, a, &R, cfg.rz_sym);
                gemm_f32acc<T>(Z, RZ, R, n, n, n, false, false, 1.0f, a, &RZ, cfg.r_sym);
            }
        }
    }
    if (tall) gemm_f32acc<T>(X, Q, X, m, n, n, false, false, 1.0f, 0.0f, nullptr, 0);
    else      gemm_f32acc<T>(Q, X, X, n, m, n, false, false, 1.0f, 0.0f, nullptr, 0);
    return X;
}

// Standard Newton-Schulz (Polar Express) baseline
template <typename T>
Mat run_standard_pe(const TestMat& tm, const std::vector<Coeff>& cs) {
    int n = tm.n, m = tm.m;
    bool tall = tm.tall;
    Mat X(tm.X0.size());
    for (size_t i = 0; i < X.size(); ++i) X[i] = T::r(tm.X0[i]);
    Mat A, B;
    for (const auto& cf : cs) {
        float a = (float)cf.a, b = (float)cf.b, c = (float)cf.c;
        if (tall) gemm_f32acc<T>(X, X, A, n, n, m, true, false, 1.0f, 0.0f, nullptr, 1);
        else      gemm_f32acc<T>(X, X, A, n, n, m, false, true, 1.0f, 0.0f, nullptr, 1);
        gemm_f32acc<T>(A, A, B, n, n, n, false, false, c, b, &A, 1);
        if (tall) gemm_f32acc<T>(X, B, X, m, n, n, false, false, 1.0f, a, &X, 0);
        else      gemm_f32acc<T>(B, X, X, n, m, n, false, false, 1.0f, a, &X, 0);
    }
    return X;
}

// Exact PS3-55 coefficients from zhehangdu/polar-switch/polar_switch/coefficients.py
struct PSStep { int w, i, r; double a, b, c; };
static const PSStep PS3_55_C1[5] = {
    {1, 0, 0, -1, 1.0372630529657008, -0.0011080641835321228},
    {2, 1, 1, -169.7011946136095, 50.90200678616221, -0.0004999998950287138},
    {1, 2, 2, -1, 4.259459173066772, -2.9027674651455544},
    {2, 1, 2, 1, 0.6326518033906352, -3.1055845493128005},
    {0, 2, 0, 1, -0.5157563645706955, 0.5614111759107233},
};
static const PSStep PS3_55_C2[5] = {
    {1, 0, 0, 7.281110320128563, -7.974535412410232, 0.041676558977155734},
    {2, 1, 1, 1, 2.6715673993971243, 1.495553622588639},
    {0, 2, 0, 1, -1.103759381672208, -0.3426296621352286},
    {1, 0, 1, 1, -0.39530569914337854, -1.172904844980118},
    {0, 1, 0, 1, 2.6713299568702316, 3.4991981111096626},
};

template <typename T>
Mat run_ps3_55(const TestMat& tm) {
    int n = tm.n, m = tm.m;
    bool tall = tm.tall;
    Mat X(tm.X0.size());
    for (size_t i = 0; i < X.size(); ++i) X[i] = T::r(tm.X0[i]);
    Mat B[3];
    for (int outer = 0; outer < 2; ++outer) {
        if (tall) gemm_f32acc<T>(X, X, B[0], n, n, m, true, false, 1.0f, 0.0f, nullptr, 1);
        else      gemm_f32acc<T>(X, X, B[0], n, n, m, false, true, 1.0f, 0.0f, nullptr, 1);
        const PSStep* steps = (outer == 0) ? PS3_55_C1 : PS3_55_C2;
        for (int s = 0; s < 5; ++s) {
            const auto& st = steps[s];
            gemm_f32acc<T>(B[st.i], B[st.i], B[st.w], n, n, n, false, false,
                           (float)st.a, (float)st.b, &B[st.r], 1, (float)st.c);
        }
        if (tall) gemm_f32acc<T>(X, B[0], X, m, n, n, false, false, 1.0f, 0.0f, nullptr, 0);
        else      gemm_f32acc<T>(B[0], X, X, n, m, n, false, false, 1.0f, 0.0f, nullptr, 0);
    }
    return X;
}

// Polar-Ozaki-55 (T=1, single rectangular pass!).
// mode: 0 = 2-limb C1 + full Y,G1 + full M=B2@B1
//       1 = 2-limb C1 + symL Y,G1 + full M=B2@B1  (exact (3a+28)n^3 count!)
//       2 = 2-limb C1 + symL Y,G1 + symL M=B2@B1  (BROKEN: violates Theorem!)
//       3 = 1-limb C1 + full Y,G1 + full M=B2@B1  (ablation: no 2-limb!)
//       4 = 2-limb C1 + symL Y,G1 + full M=B1@B2  (BROKEN: wrong order!)
//       5 = 2-limb C1 + 1-limb Y,G1 + full M=B2@B1 (ablation: G1 in 1-limb!)
//       6 = 2-limb C1 + full G1 (exact B1*(G0*B1))? Wait, mode 1 uses 3*alpha+28 only if Y=G0*B1 (sym? NO, Y is NOT symmetric!).
//       CHECK CAREFULLY: Y = G0 @ B1 is NOT symmetric even in exact arithmetic!!
//       Only G1 = B1 @ (G0 @ B1) = B1 @ Y IS symmetric!
//       So: Y = G0 @ B1 costs 2*3 = 6 n^3 (2-limb full) or 2 n^3 (1-limb full)!
//           G1 = symL(B1 @ Y) costs 1*3 = 3 n^3 (2-limb sym) or 1 n^3 (1-limb sym)!
//           Circuit 1 (5 sym squares, 2-limb): 5 * 3 = 15 n^3!
//           Circuit 2 (5 sym squares, 1-limb): 5 * 1 = 5 n^3!
//           M = B2 @ B1 (full, 1-limb): 2 n^3!
//           G0 = symL(X X^T) (1-limb, split FP32 accum -> (G0h, G0l)): 1*alpha*n^3!
//           Xout = M @ X (1-limb full): 2*alpha*n^3!
//       TOTAL (mode 1): (3*alpha + 15 + 6 + 3 + 5 + 2) n^3 = (3*alpha + 31) n^3!
//       WAIT! Good catch checking symmetry of Y = G0 @ B1!!
//       Let's also check mode 7: 1-limb G1 (B1 stored in 1-limb, Y = G0*B1 1-limb (2n^3), G1 = symL(B1*Y) 1-limb (1n^3)) -> (3*alpha + 15 + 2 + 1 + 5 + 2) = (3*alpha + 25) n^3!
//       And mode 8: 2-limb C1 (15) + 1-limb full Y (2) + 1-limb sym G1 (1) + split G1? Wait G1 is from FP32 accum so it's (3a+25)n^3!
template <typename T>
Mat run_polar_ozaki_55(const TestMat& tm, int mode) {
    int n = tm.n, m = tm.m;
    bool tall = tm.tall;
    Mat X(tm.X0.size());
    for (size_t i = 0; i < X.size(); ++i) X[i] = T::r(tm.X0[i]);

    // Step 1: Gram G0 = X X^T in FP32 accum, split into (G0h, G0l)
    Mat G0h, G0l;
    gram_f32_to_split<T>(X, G0h, G0l, n, m, tall);

    // Step 2: Circuit 1 -> B1 = B[0]
    Mat Bh[3], Bl[3];
    Bh[0] = G0h; Bl[0] = G0l;
    if (mode == 3) {
        // 1-limb ablation
        Mat B1_arr[3] = {G0h, {}, {}};
        for (int s = 0; s < 5; ++s) {
            const auto& st = PS3_55_C1[s];
            gemm_f32acc<T>(B1_arr[st.i], B1_arr[st.i], B1_arr[st.w], n, n, n, false, false,
                           (float)st.a, (float)st.b, &B1_arr[st.r], 1, (float)st.c);
        }
        Bh[0] = B1_arr[0];
        Bl[0].assign(n * n, 0.0f);
    } else {
        Bh[0] = G0h; Bl[0] = G0l;
        for (int s = 0; s < 5; ++s) {
            const auto& st = PS3_55_C1[s];
            Mat Br(n * n);
            for (size_t idx = 0; idx < Br.size(); ++idx) Br[idx] = Bh[st.r][idx] + Bl[st.r][idx];
            Mat tmp;
            gemm_oz3_f32out<T>(Bh[st.i], Bl[st.i], Bh[st.i], Bl[st.i],
                               tmp, n, n, n, false, false,
                               (float)st.a, (float)st.b, &Br, 1, (float)st.c);
            split_mat<T>(tmp, Bh[st.w], Bl[st.w]);
        }
    }
    Mat B1h = Bh[0], B1l = Bl[0];

    // Step 3: G1 = B1 @ G0 @ B1
    Mat G1;
    if (mode == 0 || mode == 1 || mode == 2 || mode == 4) {
        int g1_sym = (mode == 0) ? 0 : 1;
        Mat Yh, Yl;
        // Y = G0 @ B1 is NOT symmetric! Always full (mode 0,1,2,4).
        gemm_oz3_split<T>(G0h, G0l, B1h, B1l, Yh, Yl, n, n, n, false, false, 1.0f, 0.0f, nullptr, 0);
        gemm_oz3_f32out<T>(B1h, B1l, Yh, Yl, G1, n, n, n, false, false, 1.0f, 0.0f, nullptr, g1_sym);
        for (float& v : G1) v = T::r(v);
    } else if (mode == 3 || mode == 5) {
        // 1-limb Y = G0h @ B1h (full, 2n^3), 1-limb G1 = symL(B1h @ Y) (1n^3) -> total (3a + 25)n^3 for mode 5!
        Mat Y;
        gemm_f32acc<T>(G0h, B1h, Y, n, n, n, false, false, 1.0f, 0.0f, nullptr, 0);
        gemm_f32acc<T>(B1h, Y, G1, n, n, n, false, false, 1.0f, 0.0f, nullptr, (mode == 5) ? 1 : 0);
    } else if (mode == 6) {
        // 1-limb Y = G0h @ B1h (full, FP32 output split?), no test 2-limb G0/B1 with 1-limb B1_h rounded -> same as 5
        // Test: G1 computed via 2-limb Y (6) + 1-limb G1 symL (1) -> (3a + 29)n^3!
        Mat Yh, Yl, Y;
        gemm_oz3_f32out<T>(G0h, G0l, B1h, B1l, Y, n, n, n, false, false, 1.0f, 0.0f, nullptr, 0);
        for (float& v : Y) v = T::r(v);
        gemm_f32acc<T>(B1h, Y, G1, n, n, n, false, false, 1.0f, 0.0f, nullptr, 1);
    }

    // Step 4: Circuit 2 (1-limb) -> B2 = C[0]
    Mat C[3];
    C[0] = G1;
    for (int s = 0; s < 5; ++s) {
        const auto& st = PS3_55_C2[s];
        gemm_f32acc<T>(C[st.i], C[st.i], C[st.w], n, n, n, false, false,
                       (float)st.a, (float)st.b, &C[st.r], 1, (float)st.c);
    }
    Mat B2 = C[0];

    // Step 5: M = B2 @ B1 (wide) or B1 @ B2 (tall)
    Mat M;
    if (mode == 2) {
        gemm_f32acc<T>(B2, B1h, M, n, n, n, false, false, 1.0f, 0.0f, nullptr, 1); // broken sym
    } else if (mode == 4) {
        gemm_f32acc<T>(B1h, B2, M, n, n, n, false, false, 1.0f, 0.0f, nullptr, 0); // broken order
    } else {
        if (!tall) gemm_f32acc<T>(B2, B1h, M, n, n, n, false, false, 1.0f, 0.0f, nullptr, 0);
        else       gemm_f32acc<T>(B1h, B2, M, n, n, n, false, false, 1.0f, 0.0f, nullptr, 0);
    }

    // Step 6: Single rectangular output apply!
    Mat Xout;
    if (!tall) gemm_f32acc<T>(M, X, Xout, n, m, n, false, false, 1.0f, 0.0f, nullptr, 0);
    else       gemm_f32acc<T>(X, M, Xout, m, n, n, false, false, 1.0f, 0.0f, nullptr, 0);
    return Xout;
}

// Spectrum builder
static std::vector<double> make_spectrum(int kind, int n, uint64_t seed = 0) {
    std::vector<double> s(n, 0.0);
    auto linspace = [&](int start, int cnt, double a, double b) {
        for (int i = 0; i < cnt; ++i)
            s[start + i] = (cnt == 1) ? a : (a + (b - a) * (double)i / (double)(cnt - 1));
    };
    auto logspace = [&](int start, int cnt, double ea, double eb) {
        for (int i = 0; i < cnt; ++i)
            s[start + i] = std::pow(10.0, (cnt == 1) ? ea : (ea + (eb - ea) * (double)i / (double)(cnt - 1)));
    };
    switch (kind) {
        case 0: linspace(0, n, 0.0, 0.5); break;
        case 1: logspace(0, n, 0.0, -3.0); break;
        case 2: logspace(0, n, 0.0, -5.0); break;
        case 3: logspace(0, n, 0.0, -7.0); break;
        case 4: logspace(0, n, 0.0, -9.0); break;
        case 5: logspace(0, n / 2, 0.0, -2.0); break; // half_log + zeros
        case 6: logspace(0, std::min(10, n), 0.0, -1.0); break; // rank10
        case 7: logspace(0, std::min(2, n), 0.0, -0.5); break; // rank2
        case 8: logspace(0, std::min(2, n), 0.0, -0.5); logspace(2, n - 2, -4.0, -7.0); break; // 2_plus_tail
        case 9: {
            int k = n - n / 11;
            logspace(0, k, 0.0, -10.0);
            logspace(k, n - k, -4.0, -10.0);
            break;
        }
        case 10: {
            std::mt19937_64 rng(seed + 999);
            std::gamma_distribution<double> gd(3.0, 2.0); // rate=0.5 => scale=2.0
            for (int i = 0; i < n; ++i) s[i] = gd(rng);
            break;
        }
    }
    return s;
}

static const char* SPEC_NAMES[11] = {
    "linspace(0,0.5)", "logspace(0,-3)", "logspace(0,-5)", "logspace(0,-7)", "logspace(0,-9)",
    "half_log+0", "rank10+0", "rank2+0", "2+tail(-4,-7)", "mix(-10)+(-4,-10)", "Gamma(3,0.5)"
};

// Parallel map helper
template <typename Fn>
static void par_for(int N, int nthreads, Fn fn) {
    std::atomic<int> next(0);
    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) {
        ts.emplace_back([&]() {
            while (true) {
                int i = next.fetch_add(1);
                if (i >= N) break;
                fn(i);
            }
        });
    }
    for (auto& th : ts) th.join();
}

struct Agg {
    double sum_spec = 0, max_spec = 0;
    double sum_off_spec = 0, sum_off_fro = 0, sum_perr = 0;
    int over3 = 0, over30 = 0, over300 = 0, ninf = 0;
    int count = 0;
    void add(const Metrics& m, double bound) {
        count++;
        if (!m.finite) { ninf++; max_spec = INFINITY; return; }
        sum_spec += m.spec;
        max_spec = std::max(max_spec, m.spec);
        sum_off_spec += m.off_spec;
        sum_off_fro += m.off_fro;
        sum_perr += m.polar_err;
        if (m.spec > 1.03 * bound) over3++;
        if (m.spec > 1.30 * bound) over30++;
        if (m.spec > 4.00 * bound) over300++;
    }
    void print(const char* name) const {
        int fin = count - ninf;
        double ms = fin ? sum_spec / fin : INFINITY;
        double mo = fin ? sum_off_spec / fin : INFINITY;
        double mf = fin ? sum_off_fro / fin : INFINITY;
        double mp = fin ? sum_perr / fin : INFINITY;
        std::printf("  %-18s | spec mean %.4f max %.4f | >3%%:%2d >30%%:%2d >300%%:%2d inf:%2d | mix2 %.5f mixF %.5f | perr %.5f\n",
                    name, ms, max_spec, over3, over30, over300, ninf, mo, mf, mp);
    }
};

// ============================================================================
// Run a comparison suite over `trials` matrices in parallel.
// ============================================================================
template <typename T>
static void run_suite(const char* title, int n, int m, bool tall, int spec_kind,
                      int trials, const std::vector<Coeff>& cs, double bound,
                      const std::vector<GNSConfig>& cfgs, bool inc_pe, bool inc_ps3,
                      bool spec_norm = false, int nthreads = 10) {
    int nm = (int)cfgs.size() + (inc_pe ? 1 : 0) + (inc_ps3 ? 1 : 0);
    std::vector<std::vector<Metrics>> all(nm, std::vector<Metrics>(trials));
    par_for(trials, nthreads, [&](int t) {
        auto sp = make_spectrum(spec_kind, n, 10000 + t);
        auto tm = make_matrix(42000 + (uint64_t)spec_kind * 1000 + t + (tall ? 500000 : 0), n, m, tall, sp, spec_norm);
        int idx = 0;
        for (const auto& cfg : cfgs) {
            Mat out = run_gns<T>(tm, cs, cfg);
            all[idx++][t] = eval_metrics(tm, out);
        }
        if (inc_pe) {
            Mat out = run_standard_pe<T>(tm, cs);
            all[idx++][t] = eval_metrics(tm, out);
        }
        if (inc_ps3) {
            Mat out = run_ps3_55<T>(tm);
            all[idx++][t] = eval_metrics(tm, out);
        }
    });
    std::printf("\n=== %s [%s %dx%d %s, %d trials, U=%.6f] ===\n",
                title, T::name(), tall ? m : n, tall ? n : m, SPEC_NAMES[spec_kind], trials, bound);
    int idx = 0;
    for (const auto& cfg : cfgs) {
        Agg a;
        for (int t = 0; t < trials; ++t) a.add(all[idx][t], bound);
        a.print(cfg.label.c_str());
        idx++;
    }
    if (inc_pe) {
        Agg a;
        for (int t = 0; t < trials; ++t) a.add(all[idx][t], bound);
        a.print("PE_std");
        idx++;
    }
    if (inc_ps3) {
        Agg a;
        for (int t = 0; t < trials; ++t) a.add(all[idx][t], 1.080954);
        a.print("PS3-55(U=1.081)");
        idx++;
    }
}

int main(int argc, char** argv) {
    int nthreads = 10;
    auto cs_gns = make_pe_coeffs(1.05, true);       // exact Polar Switch Table 4 GNS (U=1.212979)
    auto cs_pe105 = make_pe_coeffs(1.05, false);    // exact repo POLAR_EXPRESS_COEFFICIENTS
    auto cs_pe102 = make_pe_coeffs(1.02, false);    // exact blog post Sec "Computing Matrix Quadratics"
    auto cs_stress = make_stress_coeffs();          // exact tests/stress_test.py coeffs

    double U_gns = exact_upper_bound(cs_gns);
    double U_pe105 = exact_upper_bound(cs_pe105);
    double U_pe102 = exact_upper_bound(cs_pe102);
    double U_stress = exact_upper_bound(cs_stress);
    std::printf("Exact bounds: U_gns=%.6f  U_pe105=%.6f  U_pe102=%.6f  U_stress=%.6f\n",
                U_gns, U_pe105, U_pe102, U_stress);

    // Select experiments via argv[1], or "all"
    std::string which = (argc > 1) ? argv[1] : "all";

    std::vector<GNSConfig> std_wide_cfgs = {
        {"OFF_QuACK(sL QZ)", true,  1, 1, 1, false, false, {2}},
        {"OFF_Torch(f  QZ)", true,  0, 0, 0, false, false, {2}},
        {"SYM_ZQ(sL ZQ)",    false, 1, 1, 1, false, false, {2}},
        {"FIX1(f ZQ+sL R)",  false, 0, 1, 1, false, false, {2}},
        {"FIX3(f ZQ,RZ+sR)", false, 0, 0, 1, false, false, {2}},
        {"FIX2(f ZQ,RZ,R)",  false, 0, 0, 0, false, false, {2}},
    };
    std::vector<GNSConfig> std_tall_cfgs = {
        {"OFF_QuACK(sL QZ)", true,  1, 1, 1, false, false, {2}},
        {"OFF_Torch(f  QZ)", true,  0, 0, 0, false, false, {2}},
        {"BAD_symZQ(sL ZQ)", false, 1, 1, 1, false, false, {2}},
        {"BAD_fullZQ(f ZQ)", false, 0, 0, 0, false, false, {2}},
        {"FIX_tall(f QZ,R)", true,  0, 0, 0, false, false, {2}},
    };

    if (which == "all" || which == "exp2") {
        // Exp 2: 100 trials FP16 wide & tall, BF16 wide & tall
        for (int sp : {0, 1}) {
            run_suite<FP16>("EXP2_FP16_WIDE", 64, 256, false, sp, 100, cs_gns, U_gns, std_wide_cfgs, true, true, false, nthreads);
            run_suite<FP16>("EXP2_FP16_TALL", 64, 256, true,  sp, 100, cs_gns, U_gns, std_tall_cfgs, false, false, false, nthreads);
            run_suite<BF16>("EXP2_BF16_WIDE", 64, 256, false, sp, 50,  cs_gns, U_gns, std_wide_cfgs, true, true, false, nthreads);
            run_suite<BF16>("EXP2_BF16_TALL", 64, 256, true,  sp, 50,  cs_gns, U_gns, std_tall_cfgs, false, false, false, nthreads);
        }
        // Also uncentered exact repo POLAR_EXPRESS_COEFFICIENTS spot check (50 trials)
        run_suite<FP16>("EXP2_PE105_WIDE", 64, 256, false, 1, 50, cs_pe105, U_pe105, std_wide_cfgs, false, false, false, nthreads);
    }

    if (which == "all" || which == "exp3") {
        // Exp 3: Reproduce exact GNS blog post "Computing Matrix Quadratics" failure (sf=1.02, reset=[3])!
        std::vector<GNSConfig> blog_wide = {
            {"exp+sL+QZ (bad)", true,  1, 1, 1, true,  false, {3}},
            {"exp+f +QZ (bad)", true,  0, 0, 0, true,  false, {3}},
            {"exp+sL+ZQ (bad)", false, 1, 1, 1, true,  false, {3}},
            {"exp+f +ZQ (FIX)", false, 0, 0, 0, true,  false, {3}},
            {"imp+sL+QZ (OFF)", true,  1, 1, 1, false, false, {3}},
            {"imp+f +QZ (TOR)", true,  0, 0, 0, false, false, {3}},
            {"imp+sL+ZQ (bad)", false, 1, 1, 1, false, false, {3}},
            {"imp+f +ZQ (FIX)", false, 0, 0, 0, false, false, {3}},
            {"exp+f+ZQ+sR",     false, 0, 1, 1, true,  false, {3}},
            {"imp+f+ZQ+sR",     false, 0, 1, 1, false, false, {3}},
        };
        std::vector<GNSConfig> blog_tall = {
            {"exp+sL+QZ (bad)", true,  1, 1, 1, true,  false, {3}},
            {"exp+f +QZ (OK!)", true,  0, 0, 0, true,  false, {3}},
            {"imp+sL+QZ (OFF)", true,  1, 1, 1, false, false, {3}},
            {"imp+f +QZ (OK!)", true,  0, 0, 0, false, false, {3}},
            {"imp+f+QZ+sR",     true,  0, 1, 1, false, false, {3}},
        };
        for (int sp : {0, 1, 2}) {
            run_suite<FP16>("EXP3_BLOG_WIDE_sf102_r3", 64, 256, false, sp, 40, cs_pe102, U_pe102, blog_wide, false, false, false, nthreads);
            run_suite<FP16>("EXP3_BLOG_TALL_sf102_r3", 64, 256, true,  sp, 40, cs_pe102, U_pe102, blog_tall, false, false, false, nthreads);
        }
    }

    if (which == "all" || which == "exp4") {
        // Exp 4: Larger n=128x512 (FP16 & BF16) + n=256x1024 (FP16) check of FIX1 vs FIX2 vs FIX3!
        for (int sp : {0, 1, 2, 10}) {
            run_suite<FP16>("EXP4_N128_WIDE", 128, 512, false, sp, 20, cs_gns, U_gns, std_wide_cfgs, false, false, false, nthreads);
        }
        for (int sp : {0, 1, 2}) {
            run_suite<BF16>("EXP4_N128_BF16_WIDE", 128, 512, false, sp, 10, cs_gns, U_gns, std_wide_cfgs, false, false, false, nthreads);
        }
        // Quick n=256x1024 spot check (3 trials, FP16)
        run_suite<FP16>("EXP4_N256_WIDE", 256, 1024, false, 1, 3, cs_gns, U_gns,
                        {std_wide_cfgs[0], std_wide_cfgs[1], std_wide_cfgs[3], std_wide_cfgs[5]},
                        false, false, false, nthreads);
    }

    if (which == "all" || which == "exp5") {
        // Exp 5: Restart sweep (reset=[], [1], [2], [3], [4], [2,4]) for OFF_QuACK vs FIX1 vs FIX2
        std::vector<std::pair<const char*, std::vector<int>>> rsets = {
            {"r=[]", {}}, {"r=[1]", {1}}, {"r=[2]", {2}}, {"r=[3]", {3}}, {"r=[4]", {4}}, {"r=[2,4]", {2,4}}
        };
        for (const auto& [rname, rs] : rsets) {
            std::vector<GNSConfig> cfgs = {
                {std::string("OFF_Q ") + rname, true,  1, 1, 1, false, false, rs},
                {std::string("FIX1  ") + rname, false, 0, 1, 1, false, false, rs},
                {std::string("FIX2  ") + rname, false, 0, 0, 0, false, false, rs},
            };
            run_suite<FP16>("EXP5_RESTART_FP16_log3", 64, 256, false, 1, 20, cs_gns, U_gns, cfgs, false, false, false, nthreads);
        }
        for (const auto& [rname, rs] : rsets) {
            std::vector<GNSConfig> cfgs = {
                {std::string("OFF_Q ") + rname, true,  1, 1, 1, false, false, rs},
                {std::string("FIX1  ") + rname, false, 0, 1, 1, false, false, rs},
                {std::string("FIX2  ") + rname, false, 0, 0, 0, false, false, rs},
            };
            run_suite<BF16>("EXP5_RESTART_BF16_lin", 64, 256, false, 0, 20, cs_gns, U_gns, cfgs, false, false, false, nthreads);
        }
    }

    if (which == "all" || which == "exp6") {
        // Exp 6: All 11 exact stress_test.py spectra with exact stress_test.py coeffs (sf=1.01), wide 96x384 FP16 (5 seeds)
        std::vector<GNSConfig> cfgs = {
            {"OFF_QuACK(sL QZ)", true,  1, 1, 1, false, false, {2}},
            {"OFF_Torch(f  QZ)", true,  0, 0, 0, false, false, {2}},
            {"FIX1(f ZQ+sL R)",  false, 0, 1, 1, false, false, {2}},
            {"FIX2(f ZQ,RZ,R)",  false, 0, 0, 0, false, false, {2}},
        };
        std::printf("\n=== EXP6: ALL 11 stress_test.py SPECTRA (WIDE 96x384, FP16, sf=1.01, U=%.6f, 5 trials each) ===\n", U_stress);
        for (int sp = 0; sp < 11; ++sp) {
            run_suite<FP16>("EXP6", 96, 384, false, sp, 5, cs_stress, U_stress, cfgs, false, false, false, nthreads);
        }
    }

    if (which == "all" || which == "exp7") {
        // Exp 7: Polar-Ozaki-55 (T=1 single rectangular pass) ablation & comparison!
        const char* oz_names[7] = {
            "Oz55_fullG1_fM",
            "Oz55_symG1_fM",
            "Oz55_symG1_BADsymM",
            "Oz55_1limb_all",
            "Oz55_symG1_BADordM",
            "Oz55_2C1_1Y_1G1",
            "Oz55_2C1_2Y_1G1",
        };
        for (int s_norm = 0; s_norm <= 1; ++s_norm) {
            for (int alpha : {4, 8}) {
                int n = 64, m = 64 * alpha, trials = 20;
                std::vector<std::vector<Metrics>> res(7, std::vector<Metrics>(trials));
                std::vector<Metrics> r_ps3(trials), r_fix1(trials), r_off(trials);
                par_for(trials, nthreads, [&](int t) {
                    auto sp = make_spectrum(1, n, 70000 + t); // logspace(0, -3)
                    auto tm = make_matrix(90000 + alpha * 1000 + t, n, m, false, sp, s_norm != 0);
                    for (int md = 0; md < 7; ++md) {
                        res[md][t] = eval_metrics(tm, run_polar_ozaki_55<FP16>(tm, md));
                    }
                    r_ps3[t] = eval_metrics(tm, run_ps3_55<FP16>(tm));
                    r_fix1[t] = eval_metrics(tm, run_gns<FP16>(tm, cs_gns, std_wide_cfgs[3]));
                    r_off[t] = eval_metrics(tm, run_gns<FP16>(tm, cs_gns, std_wide_cfgs[0]));
                });
                std::printf("\n=== EXP7_OZ55_FP16 [%dx%d alpha=%d %s logspace(0,-3), %d trials] ===\n",
                            n, m, alpha, s_norm ? "||X||2=1" : "||X||F=1", trials);
                for (int md = 0; md < 7; ++md) {
                    Agg a;
                    for (int t = 0; t < trials; ++t) a.add(res[md][t], 1.080954);
                    a.print(oz_names[md]);
                }
                { Agg a; for (auto& x : r_ps3) a.add(x, 1.080954); a.print("PS3-55(6a+10)"); }
                { Agg a; for (auto& x : r_fix1) a.add(x, U_gns); a.print("FIX1_GNS(6a+17)"); }
                { Agg a; for (auto& x : r_off) a.add(x, U_gns); a.print("OFF_GNS(6a+14)"); }
            }
        }
        // BF16x2 Polar-Ozaki-55 test!
        {
            int n = 64, m = 256, trials = 20;
            std::vector<Metrics> r_oz1(trials), r_oz2(trials), r_ps3(trials), r_fix1(trials), r_off(trials);
            par_for(trials, nthreads, [&](int t) {
                auto sp = make_spectrum(1, n, 80000 + t);
                auto tm = make_matrix(95000 + t, n, m, false, sp, false);
                r_oz1[t] = eval_metrics(tm, run_polar_ozaki_55<BF16>(tm, 1));
                r_oz2[t] = eval_metrics(tm, run_polar_ozaki_55<BF16>(tm, 2));
                r_ps3[t] = eval_metrics(tm, run_ps3_55<BF16>(tm));
                r_fix1[t] = eval_metrics(tm, run_gns<BF16>(tm, cs_gns, std_wide_cfgs[3]));
                r_off[t] = eval_metrics(tm, run_gns<BF16>(tm, cs_gns, std_wide_cfgs[0]));
            });
            std::printf("\n=== EXP7_OZ55_BF16x2 [64x256 alpha=4 ||X||F=1 logspace(0,-3), 20 trials] ===\n");
            { Agg a; for (auto& x : r_oz1) a.add(x, 1.080954); a.print("Oz55_BF16x2_ok"); }
            { Agg a; for (auto& x : r_oz2) a.add(x, 1.080954); a.print("Oz55_BF16x2_badM"); }
            { Agg a; for (auto& x : r_ps3) a.add(x, 1.080954); a.print("PS3-55_BF16"); }
            { Agg a; for (auto& x : r_fix1) a.add(x, U_gns); a.print("FIX1_GNS_BF16"); }
            { Agg a; for (auto& x : r_off) a.add(x, U_gns); a.print("OFF_GNS_BF16"); }
        }
    }
    return 0;
}
