
extern "C" __global__ void kFin(const ${T}* __restrict__ a, long long n, int* __restrict__ flag) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i < n; i += (long long)gridDim.x * blockDim.x) {
    const ${T} v = a[i];
    if (!isfinite(v)) { atomicOr(flag, 1); return; }
  }
}
extern "C" __global__ void kPeakSub(const ${T}* __restrict__ a, int n0, int n1, int n2, int st,
                                    unsigned long long* __restrict__ out, int* __restrict__ flag) {
  const int m1 = (n1 + st - 1) / st, m2 = (n2 + st - 1) / st;
  long long tot = (long long)((n0 + st - 1) / st) * m1 * m2;
  long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  double best = 0.0;
  for (; q < tot; q += (long long)gridDim.x * blockDim.x) {
    const long long i = q / ((long long)m1 * m2), r = q % ((long long)m1 * m2);
    const long long j = r / m2, k = r % m2;
    const double v = fabs((double)a[((i * st) * n1 + j * st) * n2 + k * st]);
    if (v != v) { atomicOr(flag, 1); }
    else if (v > best) best = v;
  }
  atomicMax(out, (unsigned long long)__double_as_longlong(best));
}
