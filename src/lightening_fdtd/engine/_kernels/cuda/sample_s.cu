
extern "C" __global__ void kSampS(
    ${CF}* __restrict__ H0, ${CF}* __restrict__ H1, ${CF}* __restrict__ H2,
    ${CF}* __restrict__ E0, ${CF}* __restrict__ E1, ${CF}* __restrict__ E2,
    const int* __restrict__ HIX, const unsigned short* __restrict__ HCW, const double* __restrict__ HWT,
    ${RB}* __restrict__ HR,
    const int* __restrict__ EIX, const unsigned char* __restrict__ ECW, ${RB}* __restrict__ ER,
    const i64* __restrict__ CTR, const int pH0, const int pH1, const int pE0, const int pE1)
{
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  const i64 slotH = CTR[4];
  const i64 slotE = CTR[5];
  const int p = pH0 + q;
  if (p < pH1) {
    const int cw = HCW[p];
    const int c = cw >> 14;
    const int w = cw & 16383;
    const i64 idx = (i64)HIX[p];
    const i64 sa = (i64)HWT[w * 3 + 0];
    ${RB} v;
    if (c == 0) v = HWT[w * 3 + 1] * H0[idx - sa] + HWT[w * 3 + 2] * H0[idx];
    else if (c == 1) v = HWT[w * 3 + 1] * H1[idx - sa] + HWT[w * 3 + 2] * H1[idx];
    else v = HWT[w * 3 + 1] * H2[idx - sa] + HWT[w * 3 + 2] * H2[idx];
    HR[slotH * ${nH} + p] = v;
  }
  const int pe = pE0 + q;
  if (pe < pE1) {
    const int c = ECW[pe];
    const i64 idx = (i64)EIX[pe];
    if (c == 0) ER[slotE * ${nE} + pe] = E0[idx];
    else if (c == 1) ER[slotE * ${nE} + pe] = E1[idx];
    else ER[slotE * ${nE} + pe] = E2[idx];
  }
}