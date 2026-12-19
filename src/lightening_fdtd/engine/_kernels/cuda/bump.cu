
extern "C" __global__ void kBump(i64* __restrict__ C) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    if (${hc}) { C[7] = C[3]; C[4] = (C[4] + 1) & ${kdftm1}; }
    if (${ec}) { C[8] = C[3]; C[5] = (C[5] + 1) & ${kdftm1}; }
    C[0] += 1;
    C[1] += ${nsH};
    C[2] += ${nsE};
    C[3] += ${ntot};
    C[6] += 1;
  }
}