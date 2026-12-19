
extern "C" __global__ void kSample2(
    ${CF}* __restrict__ H0, ${CF}* __restrict__ H1, ${CF}* __restrict__ H2,
    ${CF}* __restrict__ E0, ${CF}* __restrict__ E1, ${CF}* __restrict__ E2,
    const double* __restrict__ HPK, ${RB}* __restrict__ HR,
    const double* __restrict__ EPK, ${RB}* __restrict__ ER, const i64* __restrict__ CTR)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  const i64 slotH = CTR[4];
  const i64 slotE = CTR[5];
  if (p < ${nH}) {
    const int c = (int)HPK[p * 5 + 0];
    const i64 idx = (i64)HPK[p * 5 + 1];
    const i64 sa = (i64)HPK[p * 5 + 2];
    ${RB} v;
    if (c == 0) v = HPK[p * 5 + 3] * H0[idx - sa] + HPK[p * 5 + 4] * H0[idx];
    else if (c == 1) v = HPK[p * 5 + 3] * H1[idx - sa] + HPK[p * 5 + 4] * H1[idx];
    else v = HPK[p * 5 + 3] * H2[idx - sa] + HPK[p * 5 + 4] * H2[idx];
    HR[slotH * ${nH} + p] = v;
  }
  if (p < ${nE}) {
    const int c = (int)EPK[p * 5 + 0];
    const i64 idx = (i64)EPK[p * 5 + 1];
    if (c == 0) ER[slotE * ${nE} + p] = E0[idx];
    else if (c == 1) ER[slotE * ${nE} + p] = E1[idx];
    else ER[slotE * ${nE} + p] = E2[idx];
  }
}