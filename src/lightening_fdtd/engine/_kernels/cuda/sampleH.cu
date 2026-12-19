
extern "C" __global__ void ${nm}(
    ${CF}* __restrict__ H0, ${CF}* __restrict__ H1, ${CF}* __restrict__ H2,
    const double* __restrict__ HPK, ${RB}* __restrict__ HR, const i64* __restrict__ CTR)
{${guard}  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const i64 slot = CTR[${slot}];
  if (p < ${n}) {
    const int c = (int)HPK[p * 5 + 0];
    const i64 idx = (i64)HPK[p * 5 + 1];
    const i64 sa = (i64)HPK[p * 5 + 2];
    ${RB} v;
    if (c == 0) v = HPK[p * 5 + 3] * H0[idx - sa] + HPK[p * 5 + 4] * H0[idx];
    else if (c == 1) v = HPK[p * 5 + 3] * H1[idx - sa] + HPK[p * 5 + 4] * H1[idx];
    else v = HPK[p * 5 + 3] * H2[idx - sa] + HPK[p * 5 + 4] * H2[idx];
    HR[slot * ${n} + p] = v;
  }
}