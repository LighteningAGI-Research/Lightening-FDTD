
extern "C" __global__ void ${nm}(
    ${CF}* __restrict__ E0, ${CF}* __restrict__ E1, ${CF}* __restrict__ E2,
    const double* __restrict__ EPK, ${RB}* __restrict__ ER, const i64* __restrict__ CTR)
{${guard}  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const i64 slot = CTR[${slot}];
  if (p < ${n}) {
    const int c = (int)EPK[p * 5 + 0];
    const i64 idx = (i64)EPK[p * 5 + 1];
    if (c == 0) ER[slot * ${n} + p] = E0[idx];
    else if (c == 1) ER[slot * ${n} + p] = E1[idx];
    else ER[slot * ${n} + p] = E2[idx];
  }
}