// Sim3D 时间推进内核的 C++ 版（backend='cpp'）。算法与 fdtd3d_numba.py 中 pml_split='pml' 路径相同：
// H、D 只存完整场 F，分裂部分 S（第一个导数方向 b1）只在 PML 格点更新；非 PML 格点做普通 Yee 更新。
// 与 numba 的不同只在实现：按行（最内层 k 轴）先算好导数行缓冲，再按"PML / 非 PML"把 k 切成连续段，
// 每段内是无分支的直线循环，便于编译器向量化。运算次序与 numba 内核一致（编译时 -ffp-contract=off），
// 结果与 numba 一致到舍入。
// 场类型 T 为 double（实数场）或 cplx（Bloch 周期轴的复数场；y、z 方向，x 方向分块不能周期）。系数始终为实数，
// 实数 × 复数按分量算（与 numba 把实数提升为复数后相乘逐位相同）；复数乘除按 numba / CPython 的同一算法（cmul、cdiv）。
// 复数版导出函数名带 _c 后缀。
// 编译：g++ -O3 -ffp-contract=off -fPIC -shared -std=c++17 fdtd3d_kernels_omp.cpp -o liblfdtd3d.so
#include <algorithm>
#include <cmath>
#include <xmmintrin.h>
#include <emmintrin.h>
#include <cstdint>
#include <cstdlib>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef int64_t I;

// OpenMP（-fopenmp 编译）：t_upd3 / t_upd3hd / t_offdiag / ee_sync 按 (i, j) 行分给线程。
// 每行的运算与串行完全相同，各行写的位置互不重叠、读的是本阶段不写的数组，结果逐位相同。
// 线程数只由 LFDTD_NT 决定（缺省 = OMP_NUM_THREADS），好让 numpy/numba 的线程数继续由 OMP_NUM_THREADS 掌管。
// 线程数为 1 时走原来的串行代码。FTZ/DAZ（MXCSR）只设在调用线程上，故每个并行区开头把它抄给各线程。
static inline int nthr() {
#ifdef _OPENMP
    static int n = -1;
    if (n < 0) {
        const char* e = std::getenv("LFDTD_NT");
        n = e != nullptr ? std::atoi(e) : omp_get_max_threads();
        if (n < 1) n = 1;
    }
    return n;
#else
    return 1;
#endif
}

// 复数（与 numpy complex128 同布局：实部、虚部相邻）
struct cplx {
    double re, im;
};
static inline cplx operator+(cplx a, cplx b) { return {a.re + b.re, a.im + b.im}; }
static inline cplx operator-(cplx a, cplx b) { return {a.re - b.re, a.im - b.im}; }
static inline cplx operator*(double s, cplx a) { return {s * a.re, s * a.im}; }
static inline cplx operator*(cplx a, double s) { return {a.re * s, a.im * s}; }
static inline cplx operator/(cplx a, double s) { return {a.re / s, a.im / s}; }
// numba complex_mul_impl / numpy：(ac − bd) + (ad + bc)i
static inline cplx cmul(cplx a, cplx b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
// numba complex_div（CPython _Py_c_quot 的算法）
static inline cplx cdiv(cplx a, cplx b) {
    if (std::fabs(b.re) >= std::fabs(b.im)) {
        const double ratio = b.im / b.re;
        const double denom = b.re + b.im * ratio;
        return {(a.re + a.im * ratio) / denom, (a.im - a.re * ratio) / denom};
    }
    const double ratio = b.re / b.im;
    const double denom = b.re * ratio + b.im;
    return {(a.re * ratio + a.im) / denom, (a.im * ratio - a.re) / denom};
}
static inline double cmul(double a, double b) { return a * b; }
static inline double cdiv(double a, double b) { return a / b; }
template <class T> static inline T zero_of();
template <> inline double zero_of<double>() { return 0.0; }
template <> inline cplx zero_of<cplx>() { return {0.0, 0.0}; }
template <class T> static inline T ph_of(const double* p);
template <> inline double ph_of<double>(const double* p) { return p[0]; }
template <> inline cplx ph_of<cplx>(const double* p) { return {p[0], p[1]}; }

// 非临时存储（E 只写不读：绕过缓存，免去写分配读取）
static inline void nt_store(double* e, I n, const double* iv, const double* f) {
    I k = 0;
    for (; k < n && (reinterpret_cast<uintptr_t>(e + k) & 15u); k++) e[k] = iv[k] * f[k];
    for (; k + 1 < n; k += 2) _mm_stream_pd(e + k, _mm_set_pd(iv[k + 1] * f[k + 1], iv[k] * f[k]));
    for (; k < n; k++) e[k] = iv[k] * f[k];
}
static inline void nt_store(cplx* e, I n, const double* iv, const cplx* f) {
    if (reinterpret_cast<uintptr_t>(e) & 15u) {
        for (I k = 0; k < n; k++) e[k] = iv[k] * f[k];
        return;
    }
    for (I k = 0; k < n; k++) {
        const cplx v = iv[k] * f[k];
        _mm_stream_pd(reinterpret_cast<double*>(e + k), _mm_set_pd(v.im, v.re));
    }
}

static inline I pick(I i, I j, I k, int b) { return b == 0 ? i : (b == 1 ? j : k); }
static inline I stride_of(const I* s, int b) { return b == 0 ? s[1] * s[2] : (b == 1 ? s[2] : 1); }

// 行 (i, j) 上"两个导数方向都在 σ = 0 区间内"的 k 段 [klo, khi)；不存在时返回 [0, 0)
static inline void kseg(I i, I j, I n2, int b1, int b2, const I* box, I& klo, I& khi) {
    klo = 0;
    khi = n2;
    bool in = true;
    const int bs[2] = {b1, b2};
    for (int q = 0; q < 2; q++) {
        const I lo = box[2 * q], hi = box[2 * q + 1];
        const int b = bs[q];
        if (b == 0)
            in = in && i >= lo && i < hi;
        else if (b == 1)
            in = in && j >= lo && j < hi;
        else {
            klo = std::max(klo, lo);
            khi = std::min(khi, hi);
        }
    }
    if (!in || klo >= khi) {
        klo = 0;
        khi = 0;
    }
}

// 系数行：b == 2 时随 k 变化（预先填好一次），否则整行同一个值（m 变化时重填）
struct CoefRow {
    std::vector<double> a, c;   // a = ca[m]，c = sg·cb[m]
    I last = -1;
    CoefRow(I n2, int b, const double* ca, const double* cb, double sg) : a(n2), c(n2) {
        if (b == 2)
            for (I k = 0; k < n2; k++) {
                a[k] = ca[k];
                c[k] = sg * cb[k];
            }
    }
    inline void fill(I m, I n2, const double* ca, const double* cb, double sg) {
        if (m == last) return;
        last = m;
        const double av = ca[m], cv = sg * cb[m];
        for (I k = 0; k < n2; k++) {
            a[k] = av;
            c[k] = cv;
        }
    }
};

// 分裂/非分裂两种更新（H：sgn = −1，D：sgn = +1），F、S 为当前行指针
template <class T>
static inline void row_update(T* f, T* s, const T* g1, const T* g2, const CoefRow& r1, const CoefRow& r2, I n2,
                              I klo, I khi, bool plus) {
    const double* a1 = r1.a.data();
    const double* c1 = r1.c.data();
    const double* a2 = r2.a.data();
    const double* c2 = r2.c.data();
    if (plus) {
        for (I k = 0; k < klo; k++) {
            T h1 = s[k];
            T h2 = f[k] - h1;
            h1 = a1[k] * h1 + c1[k] * g1[k];
            h2 = a2[k] * h2 + c2[k] * g2[k];
            s[k] = h1;
            f[k] = h1 + h2;
        }
        for (I k = klo; k < khi; k++) f[k] = f[k] + c1[k] * g1[k] + c2[k] * g2[k];
        for (I k = khi; k < n2; k++) {
            T h1 = s[k];
            T h2 = f[k] - h1;
            h1 = a1[k] * h1 + c1[k] * g1[k];
            h2 = a2[k] * h2 + c2[k] * g2[k];
            s[k] = h1;
            f[k] = h1 + h2;
        }
    } else {
        for (I k = 0; k < klo; k++) {
            T h1 = s[k];
            T h2 = f[k] - h1;
            h1 = a1[k] * h1 - c1[k] * g1[k];
            h2 = a2[k] * h2 - c2[k] * g2[k];
            s[k] = h1;
            f[k] = h1 + h2;
        }
        for (I k = klo; k < khi; k++) f[k] = f[k] - c1[k] * g1[k] - c2[k] * g2[k];
        for (I k = khi; k < n2; k++) {
            T h1 = s[k];
            T h2 = f[k] - h1;
            h1 = a1[k] * h1 - c1[k] * g1[k];
            h2 = a2[k] * h2 - c2[k] * g2[k];
            s[k] = h1;
            f[k] = h1 + h2;
        }
    }
}

// CFS 拉伸坐标 PML（pml_disp='cfs'）：s 存 ψ_b1、r 存 ψ_b2。
// 内层段 [klo, khi) 与 row_update 逐式相同；其余格点 ψ_d' = cψ_d·ψ_d + cg_d·g_d（q1/q2：a = cψ，c = cg），
// f' = f ± k_d·(g_d − ψ_d')，k_d = s_d·Δt（同 fdtd3d_numba.upd_fwd2c/upd_bwd2c）。
template <class T>
static inline void row_update_cfs(T* f, T* s, T* r, const T* g1, const T* g2, const CoefRow& r1, const CoefRow& r2,
                                  const CoefRow& q1, const CoefRow& q2, double k1, double k2, I n2, I klo, I khi,
                                  bool plus) {
    const double* c1 = r1.c.data();
    const double* c2 = r2.c.data();
    const double* p1 = q1.a.data();
    const double* e1 = q1.c.data();
    const double* p2 = q2.a.data();
    const double* e2 = q2.c.data();
    for (I seg = 0; seg < 2; seg++) {
        const I k0 = seg == 0 ? 0 : khi, kk = seg == 0 ? klo : n2;
        for (I k = k0; k < kk; k++) {
            const T u1 = p1[k] * s[k] + e1[k] * g1[k];
            const T u2 = p2[k] * r[k] + e2[k] * g2[k];
            s[k] = u1;
            r[k] = u2;
            if (plus)
                f[k] = f[k] + k1 * (g1[k] - u1) + k2 * (g2[k] - u2);
            else
                f[k] = f[k] - k1 * (g1[k] - u1) - k2 * (g2[k] - u2);
        }
    }
    if (plus)
        for (I k = klo; k < khi; k++) f[k] = f[k] + c1[k] * g1[k] + c2[k] * g2[k];
    else
        for (I k = klo; k < khi; k++) f[k] = f[k] - c1[k] * g1[k] - c2[k] * g2[k];
}

// 节点 → 半节点差分行：g[k] = (E[k + o] − E[k]) / d[m]（周期轴上 E 带像层，无需特殊处理）
template <class T>
static inline void grad_fwd(T* g, const T* e, I o, int b, I mi, const double* d, I n2) {
    if (b == 2)
        for (I k = 0; k < n2; k++) g[k] = (e[k + 1] - e[k]) / d[k];
    else {
        const double dd = d[mi];
        for (I k = 0; k < n2; k++) g[k] = (e[k + o] - e[k]) / dd;
    }
}

// 半节点 → 节点差分行：g[k] = (H[m] − H[m−1]) / dual[m]。端点 m = 0、N：PEC 为 0；
// 周期（per，相位 ph）：g0 = (H[0] − H[N−1]/ph)/dual[0]，m = 0 取 g0，m = N 取 g0·ph（与 numba _gbwd 同式）。
// b ≠ 2 且 m 为端点时 h 指向 H 的第 0 行。
template <class T>
static inline void grad_bwd(T* g, const T* h, I o, int b, I mi, I N, const double* dual, I n2, int per, T ph) {
    if (b == 2) {
        if (per) {
            const T g0 = (h[0] - cdiv(h[n2 - 2], ph)) / dual[0];
            g[0] = g0;
            g[n2 - 1] = cmul(g0, ph);
        } else {
            g[0] = zero_of<T>();
            g[n2 - 1] = zero_of<T>();
        }
        for (I k = 1; k < n2 - 1; k++) g[k] = (h[k] - h[k - 1]) / dual[k];
    } else if (mi >= 1 && mi <= N - 1) {
        const double dd = dual[mi];
        for (I k = 0; k < n2; k++) g[k] = (h[k] - h[k - o]) / dd;
    } else if (per) {
        const T* hl = h + (N - 1) * o;
        if (mi == 0)
            for (I k = 0; k < n2; k++) g[k] = (h[k] - cdiv(hl[k], ph)) / dual[0];
        else
            for (I k = 0; k < n2; k++) g[k] = cmul((h[k] - cdiv(hl[k], ph)) / dual[0], ph);
    } else {
        for (I k = 0; k < n2; k++) g[k] = zero_of<T>();
    }
}

template <class T>
static void t_upd_fwd2(T* F, T* S, const I* fs, const T* E1, const I* e1s, int b1, const double* ca1,
                       const double* cb1, const double* d1, double sg1, const T* E2, const I* e2s, int b2,
                       const double* ca2, const double* cb2, const double* d2, double sg2, const I* box, I i0, I i1) {
    const I n1 = fs[1], n2 = fs[2];
    const I o1 = stride_of(e1s, b1), o2 = stride_of(e2s, b2);
    std::vector<T> g1(n2), g2(n2);
    CoefRow r1(n2, b1, ca1, cb1, sg1), r2(n2, b2, ca2, cb2, sg2);
    for (I i = i0; i < i1; i++)
        for (I j = 0; j < n1; j++) {
            T* f = F + (i * n1 + j) * n2;
            T* s = S + (i * n1 + j) * n2;
            const I m1 = pick(i, j, 0, b1), m2 = pick(i, j, 0, b2);
            grad_fwd(g1.data(), E1 + (i * e1s[1] + j) * e1s[2], o1, b1, m1, d1, n2);
            grad_fwd(g2.data(), E2 + (i * e2s[1] + j) * e2s[2], o2, b2, m2, d2, n2);
            if (b1 != 2) r1.fill(m1, n2, ca1, cb1, sg1);
            if (b2 != 2) r2.fill(m2, n2, ca2, cb2, sg2);
            I klo, khi;
            kseg(i, j, n2, b1, b2, box, klo, khi);
            row_update(f, s, g1.data(), g2.data(), r1, r2, n2, klo, khi, false);
        }
}

// 色散时 E = ε⁻¹·(D − ΣP)：DM（可空）为包围盒 bx = (i0, i1, j0, j1, k0, k1) 内的 D − ΣP，盒内读 DM，盒外读 D
template <class T>
static inline T dget(const T* D, const I* ds, const T* DM, const I* bx, I i, I j, I k) {
    if (DM != nullptr && i >= bx[0] && i < bx[1] && j >= bx[2] && j < bx[3] && k >= bx[4] && k < bx[5])
        return DM[((i - bx[0]) * (bx[3] - bx[2]) + (j - bx[2])) * (bx[5] - bx[4]) + (k - bx[4])];
    return D[(i * ds[1] + j) * ds[2] + k];
}

// 节点 nd = (i, j, k) 处 D_b(n+½e_b) + D_b(n−½e_b)。端点：非周期只取一侧；周期 s = D[0] + D[N−1]/ph，
// m = N 时 s·ph（与 numba _psum 同式）
template <class T>
static inline T psum(const T* D, const I* ds, const T* DM, const I* bx, int b, I i, I j, I k, int per, T ph) {
    const I m = pick(i, j, k, b), N = ds[b];
    if (m >= 1 && m <= N - 1)
        return dget(D, ds, DM, bx, i, j, k) + dget(D, ds, DM, bx, i - (b == 0), j - (b == 1), k - (b == 2));
    const I i0 = b == 0 ? 0 : i, j0 = b == 1 ? 0 : j, k0 = b == 2 ? 0 : k;
    const I il = b == 0 ? N - 1 : i, jl = b == 1 ? N - 1 : j, kl = b == 2 ? N - 1 : k;
    const T d0 = dget(D, ds, DM, bx, i0, j0, k0);
    const T dl = dget(D, ds, DM, bx, il, jl, kl);
    if (per) {
        const T s = d0 + cdiv(dl, ph);
        return m == 0 ? s : cmul(s, ph);
    }
    return m == 0 ? d0 : dl;
}

// E_a(n) += [T(n_a) + T(n_a+1)]/(4 d_a)·mask，T(节点) = (u_ab1·P_b1 + u_ab2·P_b2)·dual_a；box 内计算。
// DM1/bx1、DM2/bx2：色散时 D1、D2 在极化包围盒内的 D − ΣP（可空）
template <class T>
static void t_offdiag(T* E, const I* es, int a, const T* D1, const I* d1s, int b1, const double* u1, const T* D2,
                      const I* d2s, int b2, const double* u2, const I* us, const double* dual, const double* d,
                      const double* mask, const I* box, const T* DM1, const I* bx1, const T* DM2, const I* bx2,
                      int per1, T ph1, int per2, T ph2) {
    const I ou = stride_of(us, a);
#ifdef _OPENMP
    if (nthr() > 1) {       // 每个 E 点只写一次、只读 D/DM：按 (i, j) 行并行，逐位不变
        const I nj = box[3] - box[2], nr = (box[1] - box[0]) * nj;
        const unsigned int csr = _mm_getcsr();
#pragma omp parallel num_threads(nthr())
        {
            _mm_setcsr(csr);
#pragma omp for schedule(static, 4)
            for (I r = 0; r < nr; r++) {
                const I i = box[0] + r / nj, j = box[2] + r % nj;
                for (I k = box[4]; k < box[5]; k++) {
                    const I na = pick(i, j, k, a);
                    const I iu = (i * us[1] + j) * us[2] + k;
                    const I ia = (a == 0) ? 1 : 0, ja = (a == 1) ? 1 : 0, ka = (a == 2) ? 1 : 0;
                    const T T0 = (u1[iu] * psum(D1, d1s, DM1, bx1, b1, i, j, k, per1, ph1) +
                                  u2[iu] * psum(D2, d2s, DM2, bx2, b2, i, j, k, per2, ph2)) * dual[na];
                    const T T1 = (u1[iu + ou] * psum(D1, d1s, DM1, bx1, b1, i + ia, j + ja, k + ka, per1, ph1) +
                                  u2[iu + ou] * psum(D2, d2s, DM2, bx2, b2, i + ia, j + ja, k + ka, per2, ph2)) *
                                 dual[na + 1];
                    const I ie = (i * es[1] + j) * es[2] + k;
                    E[ie] = E[ie] + (T0 + T1) / (4.0 * d[na]) * mask[ie];
                }
            }
        }
        return;
    }
#endif
    for (I i = box[0]; i < box[1]; i++)
        for (I j = box[2]; j < box[3]; j++)
            for (I k = box[4]; k < box[5]; k++) {
                const I na = pick(i, j, k, a);
                const I iu = (i * us[1] + j) * us[2] + k;
                const I ia = (a == 0) ? 1 : 0, ja = (a == 1) ? 1 : 0, ka = (a == 2) ? 1 : 0;
                const T T0 = (u1[iu] * psum(D1, d1s, DM1, bx1, b1, i, j, k, per1, ph1) +
                              u2[iu] * psum(D2, d2s, DM2, bx2, b2, i, j, k, per2, ph2)) * dual[na];
                const T T1 = (u1[iu + ou] * psum(D1, d1s, DM1, bx1, b1, i + ia, j + ja, k + ka, per1, ph1) +
                              u2[iu + ou] * psum(D2, d2s, DM2, bx2, b2, i + ia, j + ja, k + ka, per2, ph2)) *
                             dual[na + 1];
                const I ie = (i * es[1] + j) * es[2] + k;
                E[ie] = E[ie] + (T0 + T1) / (4.0 * d[na]) * mask[ie];
            }
}

// 通量面 DFT 累加：acc[f, q, r] += ph[f]·v[q, r]，v[q, r] = F(idx)（interp = 0）或 wm·F(idx − e_a) + wp·F(idx)
// （interp = 1，H 从两侧半节点插值到面上），idx[a] = k、idx[b] = ib[q]、idx[c] = jc[r]，(b, c) = (a+1, a+2) 循环。
// acc、ph 为复数。只取用到的选区，不对整个面插值。实数场与 numba 写法（v 为虚部 0 的复数）逐位一致。
static inline void acc_add(cplx* af, cplx p, double v) {
    af->re += p.re * v;
    af->im += p.im * v;
}
static inline void acc_add(cplx* af, cplx p, cplx v) { *af = *af + cmul(p, v); }

template <class T>
static void t_dft_plane(cplx* acc, const cplx* ph, I nf, const T* F, const I* fs, int a, I k, const I* ib, I nb,
                        const I* jc, I nc, double wm, double wp, int interp, int xsel, I xlo, I xhi) {
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    const I sa = stride_of(fs, a), sb = stride_of(fs, b), sc = stride_of(fs, c);
    std::vector<T> v(nb * nc);
    for (I q = 0; q < nb; q++) {
        const I base = k * sa + ib[q] * sb;
        for (I r = 0; r < nc; r++) {
            const I id = base + jc[r] * sc;
            v[q * nc + r] = interp ? wm * F[id - sa] + wp * F[id] : F[id];
        }
    }
    const I np_ = nb * nc;
    if (xsel < 0) {
        for (I f = 0; f < nf; f++) {
            cplx* af = acc + f * np_;
            for (I q = 0; q < np_; q++) acc_add(af + q, ph[f], v[q]);
        }
        return;
    }
    // 只累加 x 下标在 [xlo, xhi) 内的点（xsel = 0：x 是 ib 那一维；1：x 是 jc 那一维）。各点的累加互相独立，分开累加逐位不变
    for (I f = 0; f < nf; f++) {
        cplx* af = acc + f * np_;
        for (I q = 0; q < nb; q++)
            for (I r = 0; r < nc; r++) {
                const I x = xsel == 0 ? ib[q] : jc[r];
                if (x >= xlo && x < xhi) acc_add(af + q * nc + r, ph[f], v[q * nc + r]);
            }
    }
}

// 一个 E 分量上的全部色散极化（顺序与 Sim3D.pols 相同）。第 q 个极化只在包围盒 box[6q..6q+6) 内存
// P^n、P^{n−1}（场类型 T）与强度 s（实数）（盒形 C 连续数组），coef[4q..4q+4) = (γ₁⁻¹, γ₁, ω0²Δt²·[Lorentz], ω0²Δt²)。
// DM（可空，场类型 T）：各极化包围盒之并 dmbox 内的 D − ΣP（非对角项与 MPI 交换用）。
// 2026-12（色散推进减流量，结果逐位不变）：
//   rc[q]（可空）：极化 q 包围盒内每行 (i, j) 的类别：0 = 该行 s 全为 0（P 恒为 0，整行跳过，P/Pp/s 都不读）；
//                  1 = 该行 s 为常数 rv[q][行]（不读 s 数组）；2 = 一般（逐点读 s）。
//   pp = 1：乒乓存储，新值 P^{n+1} 写进 Pp 数组（不再把 P^n 复制到 Pp），由 Python 在每步 D 更新之后交换 P/Pp 的角色。
//   dmneed（可空）：dmbox 内每行是否要写 DM（只有非对角项与 MPI 交换会读 DM）；空则全写（旧行为）。
struct PolSet {
    I nq;
    void* const* P;
    void* const* Pp;
    const double* const* s;
    const I* box;
    const double* coef;
    void* DM;
    const I* dmbox;
    const unsigned char* const* rc;
    const double* const* rv;
    const unsigned char* dmneed;
    I pp;
};

// E 不落地（EE）：一个 E 分量的"读视图"。store[i·n1 + j] = 1 的行（非对角项/色散包围盒内、MPI 交换来的层）E 存在数组里；
// 其余行 E = ε⁻¹·D 在用到时现算（与 D 内核融合写 E 时同式：模板行或整行 ε⁻¹ × D，逐位相同），D 内核不再写这些行的 E。
struct EView {
    const void* E;
    const void* D;
    const double* inv;
    const double* urow;
    const unsigned char* uflag;
    const unsigned char* store;
    const I* es;
};

// 三分量融合：一次遍历 (i, j) 行，依次更新三个分量在该行的值（各分量的逐元素运算与 upd_fwd2 / upd_bwd2e 完全相同），
// 使同一行的 E（或 H）源场被两个分量用到时只从内存读一次。kind = 0：H（前向差分）；1：D（后向差分，可融合 E = ε⁻¹·D）。
// pol 非空时（色散），极化包围盒内的行：先用旧 E^n 按 CD 式更新 P（与 Meep lorentzian_susceptibility::update_P、
// fdtd3d_numba.pol_cd 同式同序），再 E = ε⁻¹·(D − ΣP)（按极化顺序依次减），D 本身不改。
// 周期轴（per1/per2 对应导数方向 b1/b2，相位 ph1/ph2 = (实部, 虚部)）：D 行更新后立即写像
// （y 向：像行 j = N 取第 0 行 × 相位；然后 z 向：f[N] = f[0] × 相位，与 Sim3D._image 的轴序相同），E 由写像后的 D 算出。
// EE：H 分量的 ev1/ev2 非空时从 EView 取源 E 行；D 分量的 estore 非空时只写 estore 行的 E。
struct CompArgs {
    void* F;
    void* S;
    const I* fs;
    const void* X1;
    const I* x1s;
    const double* ca1;
    const double* cb1;
    const double* d1;
    const void* X2;
    const I* x2s;
    const double* ca2;
    const double* cb2;
    const double* d2;
    const I* box;
    void* Eout;
    const double* inv;
    const double* urow;
    const unsigned char* uflag;
    const PolSet* pol;
    double sg1, sg2;
    I i0, i1;
    int b1, b2;
    int per1, per2;
    double ph1[2], ph2[2];
    const EView* ev1;
    const EView* ev2;
    const unsigned char* estore;
    // CFS（LFDTD_PML_DISP='cfs'）：R 非空时 S 存 ψ_b1、R 存 ψ_b2，cp/cg 为 ψ 递推系数（一维，沿 b1/b2），k = s_d·Δt；
    // R 为空即原分裂场写法（逐位不变）
    void* R;
    const double* cp1;
    const double* cg1;
    const double* cp2;
    const double* cg2;
    double k1, k2;
};

// EE：E 分量在行 (i, j) 的值（存的行直接给指针，否则现算到 buf）
template <class T>
static inline const T* erow(const EView& v, I i, I j, T* buf) {
    const I n1 = v.es[1], n2 = v.es[2], r = i * n1 + j;
    if (v.store[r]) return static_cast<const T*>(v.E) + r * n2;
    const T* d = static_cast<const T*>(v.D) + r * n2;
    const double* iv = v.uflag[r] ? v.urow : v.inv + r * n2;
    for (I k = 0; k < n2; k++) buf[k] = iv[k] * d[k];
    return buf;
}

// EE 的前向差分行：b = 2 时行内差分；b = 0、1 时为 (i, j) 与 (i+1, j) 或 (i, j+1) 两行之差（与 grad_fwd 同式）
template <class T>
static inline void grad_fwd_ee(T* g, const EView& v, int b, I i, I j, I mi, const double* d, I n2, T* b0, T* b1) {
    const T* e0 = erow(v, i, j, b0);
    if (b == 2) {
        for (I k = 0; k < n2; k++) g[k] = (e0[k + 1] - e0[k]) / d[k];
        return;
    }
    const T* e1 = b == 0 ? erow(v, i + 1, j, b1) : erow(v, i, j + 1, b1);
    const double dd = d[mi];
    for (I k = 0; k < n2; k++) g[k] = (e1[k] - e0[k]) / dd;
}

// 色散行：dm = D − ΣP（k ∈ [k0, k1)），同时推进该行上各极化的 P；e 为该行旧 E（只读）
template <class T>
static inline void pol_row(const PolSet& p, I i, I j, const T* f, const T* e, T* dm) {
    const I k0 = p.dmbox[4], k1 = p.dmbox[5];
    for (I k = k0; k < k1; k++) dm[k] = f[k];
    for (I q = 0; q < p.nq; q++) {
        const I* b = p.box + 6 * q;
        if (i < b[0] || i >= b[1] || j < b[2] || j >= b[3]) continue;
        const I row = (i - b[0]) * (b[3] - b[2]) + (j - b[2]);
        const unsigned char cls = p.rc != nullptr ? p.rc[q][row] : 2;
        if (cls == 0) continue;                       // s ≡ 0：P 恒为 0，dm − 0 = dm
        const I base = row * (b[5] - b[4]) - b[4];
        T* P = static_cast<T*>(p.P[q]);
        T* Pp = static_cast<T*>(p.Pp[q]);
        const double ginv = p.coef[4 * q], g1 = p.coef[4 * q + 1], oden = p.coef[4 * q + 2], o = p.coef[4 * q + 3];
        if (cls == 1) {                               // 行内 s 为常数（与逐点读出的值逐位相同）
            const double sv = p.rv[q][row];
            if (p.pp) {
                for (I k = b[4]; k < b[5]; k++) {
                    const T pn = ginv * (P[base + k] * (2 - oden) - g1 * Pp[base + k] + o * (sv * e[k]));
                    Pp[base + k] = pn;
                    dm[k] = dm[k] - pn;
                }
            } else {
                for (I k = b[4]; k < b[5]; k++) {
                    const T pc = P[base + k];
                    const T pn = ginv * (pc * (2 - oden) - g1 * Pp[base + k] + o * (sv * e[k]));
                    Pp[base + k] = pc;
                    P[base + k] = pn;
                    dm[k] = dm[k] - pn;
                }
            }
            continue;
        }
        const double* sq = p.s[q];
        if (p.pp) {
            for (I k = b[4]; k < b[5]; k++) {
                const T pn = ginv * (P[base + k] * (2 - oden) - g1 * Pp[base + k] + o * (sq[base + k] * e[k]));
                Pp[base + k] = pn;
                dm[k] = dm[k] - pn;
            }
        } else {
            for (I k = b[4]; k < b[5]; k++) {
                const T pc = P[base + k];
                const T pn = ginv * (pc * (2 - oden) - g1 * Pp[base + k] + o * (sq[base + k] * e[k]));
                Pp[base + k] = pc;
                P[base + k] = pn;
                dm[k] = dm[k] - pn;
            }
        }
    }
}

static inline bool pol_has_row(const PolSet* p, I i, I j) {
    return p != nullptr && i >= p->dmbox[0] && i < p->dmbox[1] && j >= p->dmbox[2] && j < p->dmbox[3];
}

template <class T>
static inline void dm_store(const PolSet& p, I i, I j, const T* dm) {
    if (p.DM == nullptr) return;
    const I* db = p.dmbox;
    if (p.dmneed != nullptr && !p.dmneed[(i - db[0]) * (db[3] - db[2]) + (j - db[2])]) return;
    T* D_ = static_cast<T*>(p.DM) + ((i - db[0]) * (db[3] - db[2]) + (j - db[2])) * (db[5] - db[4]) - db[4];
    for (I k = db[4]; k < db[5]; k++) D_[k] = dm[k];
}

// 有 E 源的 x 层加源之后重算 E（P 已是新值，不再推进）：E = ε⁻¹·(D − ΣP)，并更新 DM。i 为该层下标，n1、n2 为 E 的后两维
template <class T>
static void t_pol_reE(const PolSet* p, I i, I n1, I n2, const T* D, const double* inv, T* E) {
    std::vector<T> dm(n2);
    for (I j = 0; j < n1; j++) {
        const T* f = D + (i * n1 + j) * n2;
        const double* iv = inv + (i * n1 + j) * n2;
        T* e = E + (i * n1 + j) * n2;
        if (!pol_has_row(p, i, j)) {
            for (I k = 0; k < n2; k++) e[k] = iv[k] * f[k];
            continue;
        }
        const I k0 = p->dmbox[4], k1 = p->dmbox[5];
        for (I k = k0; k < k1; k++) dm[k] = f[k];
        for (I q = 0; q < p->nq; q++) {
            const I* b = p->box + 6 * q;
            if (i < b[0] || i >= b[1] || j < b[2] || j >= b[3]) continue;
            const I row = (i - b[0]) * (b[3] - b[2]) + (j - b[2]);
            if (p->rc != nullptr && p->rc[q][row] == 0) continue;
            const I base = row * (b[5] - b[4]) - b[4];
            const T* P = static_cast<const T*>(p->P[q]);      // 调用时 Python 已交换过 P/Pp，P 为最新值
            for (I k = b[4]; k < b[5]; k++) dm[k] = dm[k] - P[base + k];
        }
        for (I k = 0; k < k0; k++) e[k] = iv[k] * f[k];
        for (I k = k0; k < k1; k++) e[k] = iv[k] * dm[k];
        for (I k = k1; k < n2; k++) e[k] = iv[k] * f[k];
        dm_store(*p, i, j, dm.data());
    }
}

// 一个分量的逐行工作状态（导数行缓冲、系数行、相位、写像标志）
template <class T>
struct St {
    std::vector<T> g1, g2, dm, e1, e2;
    CoefRow r1, r2;
    CoefRow q1, q2;      // CFS 的 ψ 系数行（a = cψ，c = cg）；R 为空时不用
    I o1, o2, N1, N2;
    T ph1, ph2;
    int py, pz;          // 该分量（D）在 y、z 方向要写像：0 否，1 用 ph1，2 用 ph2
    St(const CompArgs& a)
        : g1(a.fs[2]), g2(a.fs[2]), dm(a.fs[2]), e1(a.fs[2] + 1), e2(a.fs[2] + 1), r1(a.fs[2], a.b1, a.ca1, a.cb1, a.sg1),
          r2(a.fs[2], a.b2, a.ca2, a.cb2, a.sg2), q1(a.fs[2], a.R ? a.b1 : -1, a.cp1, a.cg1, 1.0),
          q2(a.fs[2], a.R ? a.b2 : -1, a.cp2, a.cg2, 1.0), o1(stride_of(a.x1s, a.b1)), o2(stride_of(a.x2s, a.b2)),
          N1(a.fs[a.b1] - 1), N2(a.fs[a.b2] - 1), ph1(ph_of<T>(a.ph1)), ph2(ph_of<T>(a.ph2)) {
        py = (a.b1 == 1 && a.per1) ? 1 : ((a.b2 == 1 && a.per2) ? 2 : 0);
        pz = (a.b1 == 2 && a.per1) ? 1 : ((a.b2 == 2 && a.per2) ? 2 : 0);
    }
};

// 分量 a 在行 (i, j) 上的更新：kind = 0 为 H，1 为 D（写像、色散、融合 E）
template <class T>
static inline void comp_row(const CompArgs& a, St<T>& s_, int kind, I i, I j) {
    const I n1 = a.fs[1], n2 = a.fs[2];
    T* F = static_cast<T*>(a.F);
    T* f = F + (i * n1 + j) * n2;
    T* s = static_cast<T*>(a.S) + (i * n1 + j) * n2;
    const T* X1 = static_cast<const T*>(a.X1);
    const T* X2 = static_cast<const T*>(a.X2);
    const I m1 = pick(i, j, 0, a.b1), m2 = pick(i, j, 0, a.b2);
    if (kind == 0) {
        if (a.ev1 != nullptr) {          // EE：源 E 行不落地的由 ε⁻¹·D 现算（只是乘法，读的 D 行多在缓存里）
            grad_fwd_ee(s_.g1.data(), *a.ev1, a.b1, i, j, m1, a.d1, n2, s_.e1.data(), s_.e2.data());
            grad_fwd_ee(s_.g2.data(), *a.ev2, a.b2, i, j, m2, a.d2, n2, s_.e1.data(), s_.e2.data());
        } else {
            grad_fwd(s_.g1.data(), X1 + (i * a.x1s[1] + j) * a.x1s[2], s_.o1, a.b1, m1, a.d1, n2);
            grad_fwd(s_.g2.data(), X2 + (i * a.x2s[1] + j) * a.x2s[2], s_.o2, a.b2, m2, a.d2, n2);
        }
    } else {
        // 沿 b1（b2）为 i 或 j 时，行指针用 H 自己的下标；端点 m = N 时指向第 0 行（PEC 不读；周期读第 0、N−1 行）
        const I i1 = (a.b1 == 0 && m1 >= s_.N1) ? 0 : i, j1 = (a.b1 == 1 && m1 >= s_.N1) ? 0 : j;
        const I i2 = (a.b2 == 0 && m2 >= s_.N2) ? 0 : i, j2 = (a.b2 == 1 && m2 >= s_.N2) ? 0 : j;
        grad_bwd(s_.g1.data(), X1 + (i1 * a.x1s[1] + j1) * a.x1s[2], s_.o1, a.b1, m1, s_.N1, a.d1, n2, a.per1,
                 s_.ph1);
        grad_bwd(s_.g2.data(), X2 + (i2 * a.x2s[1] + j2) * a.x2s[2], s_.o2, a.b2, m2, s_.N2, a.d2, n2, a.per2,
                 s_.ph2);
    }
    if (a.b1 != 2) s_.r1.fill(m1, n2, a.ca1, a.cb1, a.sg1);
    if (a.b2 != 2) s_.r2.fill(m2, n2, a.ca2, a.cb2, a.sg2);
    I klo, khi;
    kseg(i, j, n2, a.b1, a.b2, a.box, klo, khi);
    if (a.R != nullptr) {
        if (a.b1 != 2) s_.q1.fill(m1, n2, a.cp1, a.cg1, 1.0);
        if (a.b2 != 2) s_.q2.fill(m2, n2, a.cp2, a.cg2, 1.0);
        row_update_cfs(f, s, static_cast<T*>(a.R) + (i * n1 + j) * n2, s_.g1.data(), s_.g2.data(), s_.r1, s_.r2,
                       s_.q1, s_.q2, a.k1, a.k2, n2, klo, khi, kind != 0);
    } else
        row_update(f, s, s_.g1.data(), s_.g2.data(), s_.r1, s_.r2, n2, klo, khi, kind != 0);
    if (kind == 0) return;
    if (s_.py && j == n1 - 1) {       // y 向像行
        const T* f0 = F + (i * n1) * n2;
        const T p = s_.py == 1 ? s_.ph1 : s_.ph2;
        for (I k = 0; k < n2; k++) f[k] = cmul(f0[k], p);
    }
    if (s_.pz) f[n2 - 1] = cmul(f[0], s_.pz == 1 ? s_.ph1 : s_.ph2);
    if (a.Eout == nullptr) return;
    const I r = i * n1 + j;
    if (a.estore != nullptr && !a.estore[r]) return;      // EE：这一行的 E 不落地（用到时由 ε⁻¹·D 现算）
    T* e = static_cast<T*>(a.Eout) + r * n2;
    const double* iv = (a.uflag != nullptr && a.uflag[r]) ? a.urow : a.inv + r * n2;
    if (pol_has_row(a.pol, i, j)) {      // 色散行：先用旧 E 推进 P，再写 E（普通存储）
        const PolSet& p = *a.pol;
        T* dm = s_.dm.data();
        pol_row(p, i, j, f, e, dm);
        const I k0 = p.dmbox[4], k1 = p.dmbox[5];
        for (I k = 0; k < k0; k++) e[k] = iv[k] * f[k];
        for (I k = k0; k < k1; k++) e[k] = iv[k] * dm[k];
        for (I k = k1; k < n2; k++) e[k] = iv[k] * f[k];
        dm_store(p, i, j, dm);
        return;
    }
    nt_store(e, n2, iv, f);
}

// 并行版：行 (i, j) 按 [ilo, ihi) × [0, jhi) 展平，静态小块轮转分给线程（色散盒内的行更贵，小块使之摊匀）。
// 每线程自带 St（导数行缓冲、系数行缓存）。
template <class T>
static void tu_rows_par(const CompArgs* A, int kind, I ilo, I ihi, I jhi) {
#ifdef _OPENMP
    const unsigned int csr = _mm_getcsr();
    const I nr = (ihi - ilo) * jhi;
#pragma omp parallel num_threads(nthr())
    {
        _mm_setcsr(csr);
        St<T> st0(A[0]), st1(A[1]), st2(A[2]);
        St<T>* st[3] = {&st0, &st1, &st2};
#pragma omp for schedule(static, 4)
        for (I r = 0; r < nr; r++) {
            const I i = ilo + r / jhi, j = r % jhi;
            for (int q = 0; q < 3; q++) {
                const CompArgs& a = A[q];
                if (i < a.i0 || i >= a.i1 || j >= a.fs[1]) continue;
                comp_row(a, *st[q], kind, i, j);
            }
        }
        _mm_sfence();
    }
#else
    (void)A, (void)kind, (void)ilo, (void)ihi, (void)jhi;
#endif
}

template <class T>
static void t_upd3(const CompArgs* A, int kind) {
    St<T> st0(A[0]), st1(A[1]), st2(A[2]);
    St<T>* st[3] = {&st0, &st1, &st2};
    I ilo = A[0].i0, ihi = A[0].i1, jhi = 0;
    for (int q = 0; q < 3; q++) {
        if (A[q].i1 > A[q].i0) {
            ilo = std::min(ilo, A[q].i0);
            ihi = std::max(ihi, A[q].i1);
        }
        jhi = std::max(jhi, A[q].fs[1]);
    }
    // y 向写像（周期 D）：行 n1−1 读同层第 0 行更新后的值，行间有依赖，保持串行
    const bool img = kind != 0 && (st0.py || st1.py || st2.py);
    if (nthr() > 1 && !img && ihi > ilo) {
        tu_rows_par<T>(A, kind, ilo, ihi, jhi);
        return;
    }
    for (I i = ilo; i < ihi; i++)
        for (I j = 0; j < jhi; j++)
            for (int q = 0; q < 3; q++) {
                const CompArgs& a = A[q];
                if (i < a.i0 || i >= a.i1 || j >= a.fs[1]) continue;
                comp_row(a, *st[q], kind, i, j);
            }
    _mm_sfence();
}

// 单遍 H + D：按 x 层 i 升序，先算三个 H 分量在层 i 的全部行（ih0 ≤ i < ih1），再算三个 D（+E）分量在层 i 的全部行
// （id0 ≤ i < id1）。D(i) 只用到 H(i−1)、H(i)（前面已算好），H(i) 只用到 E(i)、E(i+1)（D(i)、D(i+1) 之前，仍是旧值），
// 所以每个格点的输入与"先全部 H 再全部 D"完全相同，结果逐位相同；层 i 的 H 刚写完就被 D 读走（还在缓存里）。
// 整层 H 在 D 之前（而不是逐行交替），周期 y 轴上 D 第 0 行要读 H 的最后一行。AH、AD 的 i0/i1 为各分量的全部范围。
template <class T>
static void t_upd3hd(const CompArgs* AH, const CompArgs* AD, I ih0, I ih1, I id0, I id1) {
    St<T> h0(AH[0]), h1(AH[1]), h2(AH[2]), d0(AD[0]), d1(AD[1]), d2(AD[2]);
    St<T>* sh[3] = {&h0, &h1, &h2};
    St<T>* sd[3] = {&d0, &d1, &d2};
    I jh = 0, jd = 0;
    for (int q = 0; q < 3; q++) {
        jh = std::max(jh, AH[q].fs[1]);
        jd = std::max(jd, AD[q].fs[1]);
    }
    const bool eh = ih1 <= ih0, ed = id1 <= id0;
    // 多线程：整遍 H 之后整遍 D（每个格点的输入与单遍相同，见上），两遍各自按行并行
    if (nthr() > 1 && !(d0.py || d1.py || d2.py)) {
        if (!eh) tu_rows_par<T>(AH, 0, ih0, ih1, jh);
        if (!ed) tu_rows_par<T>(AD, 1, id0, id1, jd);
        return;
    }
    const I lo = eh ? id0 : (ed ? ih0 : std::min(ih0, id0));
    const I hi = eh ? id1 : (ed ? ih1 : std::max(ih1, id1));
    for (I i = lo; i < hi; i++) {
        if (i >= ih0 && i < ih1)
            for (I j = 0; j < jh; j++)
                for (int q = 0; q < 3; q++) {
                    const CompArgs& a = AH[q];
                    if (i < a.i0 || i >= a.i1 || j >= a.fs[1]) continue;
                    comp_row(a, *sh[q], 0, i, j);
                }
        if (i >= id0 && i < id1)
            for (I j = 0; j < jd; j++)
                for (int q = 0; q < 3; q++) {
                    const CompArgs& a = AD[q];
                    if (i < a.i0 || i >= a.i1 || j >= a.fs[1]) continue;
                    comp_row(a, *sd[q], 1, i, j);
                }
    }
    _mm_sfence();
}

extern "C" {

// 次正规数清零（FTZ + DAZ，MXCSR 位 15、6）：波前前方的场会衰减到 1e-308 以下的次正规数，x86 上运算极慢。
// 只影响绝对值 < 2.2e-308 的数，对结果无可见影响。设置作用于调用线程（Python 主线程），之后一直有效。
int set_ftz(int on) {
    unsigned int m = _mm_getcsr();
    m = on ? (m | 0x8040u) : (m & ~0x8040u);
    _mm_setcsr(m);
    return (int)((_mm_getcsr() & 0x8040u) == 0x8040u);
}

// 只更新 i ∈ [i0, i1)（MPI 时为本进程拥有的 x 层；串行为 [0, n0)）。
// H_c：两部分 (b1) −sg1·∂_b1 E1，(b2) −sg2·∂_b2 E2。fs、e1s、e2s：F、E1、E2 的形状。（实数、非融合的旧接口）
void upd_fwd2(double* F, double* S, const I* fs, const double* E1, const I* e1s, int b1, const double* ca1,
              const double* cb1, const double* d1, double sg1, const double* E2, const I* e2s, int b2,
              const double* ca2, const double* cb2, const double* d2, double sg2, const I* box, I i0, I i1) {
    t_upd_fwd2(F, S, fs, E1, e1s, b1, ca1, cb1, d1, sg1, E2, e2s, b2, ca2, cb2, d2, sg2, box, i0, i1);
}

// D_c：两部分 (b1) +sg1·∂_b1 H1，(b2) +sg2·∂_b2 H2。H1 形状与 F 相同，只是沿 b1 少 1。
// Eout、inv 非空时在同一遍里算 E_c = inv·D_c（融合 mul2）。（实数、非周期、非融合的旧接口）
void upd_bwd2e(double* F, double* S, const I* fs, const double* H1, const I* h1s, int b1, const double* ca1,
               const double* cb1, const double* dual1, double sg1, const double* H2, const I* h2s, int b2,
               const double* ca2, const double* cb2, const double* dual2, double sg2, const I* box, I i0, I i1,
               double* Eout, const double* inv, const double* urow, const unsigned char* uflag) {
    const I n1 = fs[1], n2 = fs[2];
    const I o1 = stride_of(h1s, b1), o2 = stride_of(h2s, b2);
    const I N1 = fs[b1] - 1, N2 = fs[b2] - 1;
    std::vector<double> g1(n2), g2(n2);
    CoefRow r1(n2, b1, ca1, cb1, sg1), r2(n2, b2, ca2, cb2, sg2);
    for (I i = i0; i < i1; i++)
        for (I j = 0; j < n1; j++) {
            double* f = F + (i * n1 + j) * n2;
            double* s = S + (i * n1 + j) * n2;
            const I m1 = pick(i, j, 0, b1), m2 = pick(i, j, 0, b2);
            const I i1_ = (b1 == 0 && m1 >= N1) ? 0 : i, j1 = (b1 == 1 && m1 >= N1) ? 0 : j;
            const I i2 = (b2 == 0 && m2 >= N2) ? 0 : i, j2 = (b2 == 1 && m2 >= N2) ? 0 : j;
            grad_bwd(g1.data(), H1 + (i1_ * h1s[1] + j1) * h1s[2], o1, b1, m1, N1, dual1, n2, 0, 1.0);
            grad_bwd(g2.data(), H2 + (i2 * h2s[1] + j2) * h2s[2], o2, b2, m2, N2, dual2, n2, 0, 1.0);
            if (b1 != 2) r1.fill(m1, n2, ca1, cb1, sg1);
            if (b2 != 2) r2.fill(m2, n2, ca2, cb2, sg2);
            I klo, khi;
            kseg(i, j, n2, b1, b2, box, klo, khi);
            row_update(f, s, g1.data(), g2.data(), r1, r2, n2, klo, khi, true);
            if (Eout != nullptr) {      // 融合 E = ε⁻¹·D（与 mul2 同式，逐位相同）
                // 该行 ε⁻¹ 与模板行完全相同（远离介质的行）时读模板（常驻缓存），否则读整行
                const double* iv = (uflag != nullptr && uflag[i * n1 + j]) ? urow : inv + (i * n1 + j) * n2;
                nt_store(Eout + (i * n1 + j) * n2, n2, iv, f);
            }
        }
    _mm_sfence();
}

// 兼容旧调用：不融合
void upd_bwd2(double* F, double* S, const I* fs, const double* H1, const I* h1s, int b1, const double* ca1,
              const double* cb1, const double* dual1, double sg1, const double* H2, const I* h2s, int b2,
              const double* ca2, const double* cb2, const double* dual2, double sg2, const I* box, I i0, I i1) {
    upd_bwd2e(F, S, fs, H1, h1s, b1, ca1, cb1, dual1, sg1, H2, h2s, b2, ca2, cb2, dual2, sg2, box, i0, i1,
              nullptr, nullptr, nullptr, nullptr);
}

void mul2(double* out, const double* A, const double* B, I n) {
    for (I q = 0; q < n; q++) out[q] = A[q] * B[q];
}

// 复数场：out = A（实数 ε⁻¹）× B（复数 D），按分量
void mul2_c(cplx* out, const double* A, const cplx* B, I n) {
    for (I q = 0; q < n; q++) out[q] = A[q] * B[q];
}

void offdiag(double* E, const I* es, int a, const double* D1, const I* d1s, int b1, const double* u1,
             const double* D2, const I* d2s, int b2, const double* u2, const I* us, const double* dual,
             const double* d, const double* mask, const I* box, const double* DM1, const I* bx1,
             const double* DM2, const I* bx2) {
    t_offdiag(E, es, a, D1, d1s, b1, u1, D2, d2s, b2, u2, us, dual, d, mask, box, DM1, bx1, DM2, bx2, 0, 1.0, 0, 1.0);
}

// 复数版：per1/per2 为 D1、D2 方向 b1、b2 是否周期，ph1/ph2 为 (实部, 虚部)
void offdiag_c(cplx* E, const I* es, int a, const cplx* D1, const I* d1s, int b1, const double* u1, const cplx* D2,
               const I* d2s, int b2, const double* u2, const I* us, const double* dual, const double* d,
               const double* mask, const I* box, const cplx* DM1, const I* bx1, const cplx* DM2, const I* bx2,
               int per1, const double* ph1, int per2, const double* ph2) {
    t_offdiag(E, es, a, D1, d1s, b1, u1, D2, d2s, b2, u2, us, dual, d, mask, box, DM1, bx1, DM2, bx2, per1,
              ph_of<cplx>(ph1), per2, ph_of<cplx>(ph2));
}

void dft_plane(cplx* acc, const cplx* ph, I nf, const double* F, const I* fs, int a, I k, const I* ib, I nb,
               const I* jc, I nc, double wm, double wp, int interp) {
    t_dft_plane(acc, ph, nf, F, fs, a, k, ib, nb, jc, nc, wm, wp, interp, -1, 0, 0);
}

void dft_plane_c(cplx* acc, const cplx* ph, I nf, const cplx* F, const I* fs, int a, I k, const I* ib, I nb,
                 const I* jc, I nc, double wm, double wp, int interp) {
    t_dft_plane(acc, ph, nf, F, fs, a, k, ib, nb, jc, nc, wm, wp, interp, -1, 0, 0);
}

// 只累加 x 下标在 [xlo, xhi) 内的点（MPI：本进程层当场累加，右邻居的 ghost 层等交换完再累加）
void dft_plane_x(cplx* acc, const cplx* ph, I nf, const void* F, const I* fs, int a, I k, const I* ib, I nb,
                 const I* jc, I nc, double wm, double wp, int interp, int cx, int xsel, I xlo, I xhi) {
    if (cx)
        t_dft_plane(acc, ph, nf, static_cast<const cplx*>(F), fs, a, k, ib, nb, jc, nc, wm, wp, interp, xsel, xlo, xhi);
    else
        t_dft_plane(acc, ph, nf, static_cast<const double*>(F), fs, a, k, ib, nb, jc, nc, wm, wp, interp, xsel, xlo,
                    xhi);
}

// EE：把不落地的行补成 E = ε⁻¹·D（x 层 [i0, i1)；实数场）
void ee_sync(const EView* v, I i0, I i1) {
    const I n1 = v->es[1], n2 = v->es[2];
#ifdef _OPENMP
    if (nthr() > 1) {
        const I nr = (i1 - i0) * n1;
        const unsigned int csr = _mm_getcsr();
#pragma omp parallel num_threads(nthr())
        {
            _mm_setcsr(csr);
#pragma omp for schedule(static, 4)
            for (I q = 0; q < nr; q++) {
                const I r = i0 * n1 + q;
                if (v->store[r]) continue;
                double* e = const_cast<double*>(static_cast<const double*>(v->E)) + r * n2;
                const double* d = static_cast<const double*>(v->D) + r * n2;
                const double* iv = v->uflag[r] ? v->urow : v->inv + r * n2;
                for (I k = 0; k < n2; k++) e[k] = iv[k] * d[k];
            }
        }
        return;
    }
#endif
    for (I i = i0; i < i1; i++)
        for (I j = 0; j < n1; j++) {
            const I r = i * n1 + j;
            if (v->store[r]) continue;
            double* e = const_cast<double*>(static_cast<const double*>(v->E)) + r * n2;
            const double* d = static_cast<const double*>(v->D) + r * n2;
            const double* iv = v->uflag[r] ? v->urow : v->inv + r * n2;
            for (I k = 0; k < n2; k++) e[k] = iv[k] * d[k];
        }
}

// EE：E 通量面累加，E 值取自 EView（不落地的点现算 ε⁻¹·D，与写回 E 后再取逐位相同）；xsel/xlo/xhi 同 dft_plane_x（xsel < 0 不筛）
void dft_plane_ee(cplx* acc, const cplx* ph, I nf, const EView* ev, int a, I k, const I* ib, I nb, const I* jc, I nc,
                  int xsel, I xlo, I xhi) {
    const I* fs = ev->es;
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    const I sa = stride_of(fs, a), sb = stride_of(fs, b), sc = stride_of(fs, c);
    const I n2 = fs[2];
    const double* E = static_cast<const double*>(ev->E);
    const double* D = static_cast<const double*>(ev->D);
    std::vector<double> v(nb * nc);
    for (I q = 0; q < nb; q++)
        for (I r = 0; r < nc; r++) {
            const I id = k * sa + ib[q] * sb + jc[r] * sc;
            const I row = id / n2, kk = id % n2;
            v[q * nc + r] = ev->store[row] ? E[id] : (ev->uflag[row] ? ev->urow[kk] : ev->inv[id]) * D[id];
        }
    const I np_ = nb * nc;
    for (I f = 0; f < nf; f++) {
        cplx* af = acc + f * np_;
        for (I q = 0; q < nb; q++)
            for (I r = 0; r < nc; r++) {
                if (xsel >= 0) {
                    const I x = xsel == 0 ? ib[q] : jc[r];
                    if (x < xlo || x >= xhi) continue;
                }
                acc_add(af + q * nc + r, ph[f], v[q * nc + r]);
            }
    }
}

void upd3(const CompArgs* A, int kind) { t_upd3<double>(A, kind); }
void upd3_c(const CompArgs* A, int kind) { t_upd3<cplx>(A, kind); }

// 单遍 H + D（见 t_upd3hd）：AH、AD 各为 3 个分量的参数，H 层 [ih0, ih1)、D 层 [id0, id1)
void upd3hd(const CompArgs* AH, const CompArgs* AD, I ih0, I ih1, I id0, I id1) {
    t_upd3hd<double>(AH, AD, ih0, ih1, id0, id1);
}
void upd3hd_c(const CompArgs* AH, const CompArgs* AD, I ih0, I ih1, I id0, I id1) {
    t_upd3hd<cplx>(AH, AD, ih0, ih1, id0, id1);
}

void pol_reE(const PolSet* p, I i, I n1, I n2, const double* D, const double* inv, double* E) {
    t_pol_reE(p, i, n1, n2, D, inv, E);
}
void pol_reE_c(const PolSet* p, I i, I n1, I n2, const cplx* D, const double* inv, cplx* E) {
    t_pol_reE(p, i, n1, n2, D, inv, E);
}

// ABI 自检（2026-12-07）：把本库编译时看到的 PolSet 形状报给 Python 侧。
// 用途：新旧内核 / 新旧 fdtd3d_cpp.py 混搭不会崩，只会静默读到错位字段，所以由内核自己报数，
// Python 侧比对不符即抛错（见 fdtd3d_cpp._load）。
int nufdtd_polset_bytes(void) { return static_cast<int>(sizeof(PolSet)); }
int nufdtd_polset_nfields(void) { return 12; }
// CompArgs ABI 自检（2026-12-14 加 CFS 字段 R/cp1/cg1/cp2/cg2/k1/k2）
int nufdtd_compargs_bytes(void) { return static_cast<int>(sizeof(CompArgs)); }

}  // extern "C"
