
__device__ __forceinline__ int kq_cnt(const int kd) {
${cs}  return 0;
}
__device__ __forceinline__ int kq_lag(const int* LT, const int kd) {
  return LT[${off_lg} + kd];          // lag-wave table appended after LT (runtime param: compile once)
}
__device__ __forceinline__ bool kq_ok(volatile int* F, const int kd, const int l) {
  if (l < 0 || l >= ${n0}) return true;
  return F[kd * ${n0} + l] >= kq_cnt(kd);
}
extern "C" __global__ void __launch_bounds__(${BP}${minb}) kQ(const unsigned long long* __restrict__ A, int* FL,
                                                    const int* __restrict__ LT)
{
  __shared__ int s_t;
  int* TK = FL + ${tk_off};
  for (;;) {
    if (threadIdx.x == 0) s_t = atomicAdd(TK, 1);
    __syncthreads();
    const int t = s_t;
    __syncthreads();
    const int w = t / ${per};
    if (w >= ${n0} + kq_lag(LT, 13) + 1) return;
    int r = t - w * ${per};
    int kd = 0;
    while (r >= kq_cnt(kd)) { r -= kq_cnt(kd); ++kd; }
    const int layer = w - kq_lag(LT, kd);
    if (layer < 0 || layer >= ${n0}) continue;
    const int step = kd / 7, kk = kd - 7 * step;
    if (threadIdx.x == 0) {
      volatile int* F = FL;
      if (kk == 0) { if (step == 1) { while (!kq_ok(F, 6, layer)) __nanosleep(32); while (!kq_ok(F, 6, layer + 1)) __nanosleep(32); } }
      else if (kk == 2) { while (!kq_ok(F, kd - 1, layer)) __nanosleep(32); while (!kq_ok(F, kd - 1, layer - 1)) __nanosleep(32); }
      else if (kk == 5) { while (!kq_ok(F, kd - 1, layer - 1)) __nanosleep(32); while (!kq_ok(F, kd - 1, layer)) __nanosleep(32);
                          while (!kq_ok(F, kd - 1, layer + 1)) __nanosleep(32); }
      else { while (!kq_ok(F, kd - 1, layer)) __nanosleep(32); }
      __threadfence();
    }
    __syncthreads();
    if (kk == 0) {
      const int bx = r;
      ${cH}
    } else if (kk == 2) {
      const int bx = r;
      ${cD}
    } else if (kk == 1 || kk == 3) {
      const int col = (kk == 1) ? 0 : 1;
      const int o0 = LT[layer * 8 + col], o1 = LT[(layer + 1) * 8 + col];
      const int cs = (o1 - o0 + ${NT} - 1) / ${NT};
      const int a0 = o0 + r * cs, a1 = min(o1, a0 + cs);
      if (a0 < a1) { if (kk == 1) { ${cSH} } else { ${cSE} } }
    } else if (kk == 4) {
      const int m = LT[layer * 8 + 7];
${rsec}    } else if (kk == 5) {
${osec}    } else {
      const int h0a = LT[layer * 8 + 5], h1a = LT[(layer + 1) * 8 + 5];
      const int e0a = LT[layer * 8 + 6], e1a = LT[(layer + 1) * 8 + 6];
      const int csh = (h1a - h0a + ${NT} - 1) / ${NT}, cse = (e1a - e0a + ${NT} - 1) / ${NT};
      const int h0 = h0a + r * csh, h1 = min(h1a, h0 + csh);
      const int e0 = e0a + r * cse, e1 = min(e1a, e0 + cse);
      const int nq = max(h1 - h0, e1 - e0);
      for (int qq = 0; qq < nq; qq += blockDim.x) { ${cS} }
    }
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); atomicAdd(&FL[kd * ${n0} + layer], 1); }
  }
}
