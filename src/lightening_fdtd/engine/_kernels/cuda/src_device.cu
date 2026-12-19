
__device__ __forceinline__ void dSrc${kind}(
    ${cty}* S0, ${cty}* S1, ${cty}* S2,
    ${cty}* F0, ${cty}* F1, ${cty}* F2,
    const int* TC, const i64* TL, const i64* TS,
    const i64* TP, const int* SID, const ${cty}* CW,
    const double* VT, const i64* CTR, const int p0, const int p1)
{
 for (int p = p0 + threadIdx.x; p < p1; p += blockDim.x) {
  const i64 ro = CTR[${slot}];
  const i64 l = TL[p];
  const i64 ls = TS[p];
  const int c = TC[p];
  ${cty} s = ${zero}, f = ${zero};
  if (c == 0) { if (ls >= 0) s = S0[ls]; f = F0[l]; }
  else if (c == 1) { if (ls >= 0) s = S1[ls]; f = F1[l]; }
  else { if (ls >= 0) s = S2[ls]; f = F2[l]; }
  for (i64 q = TP[p]; q < TP[p + 1]; ++q) {
    const ${cty} val = CW[q] * VT[ro + SID[q]];
    ${s_sub}
    f = f - val;
  }
  if (c == 0) { if (ls >= 0) S0[ls] = s; F0[l] = f; }
  else if (c == 1) { if (ls >= 0) S1[ls] = s; F1[l] = f; }
  else { if (ls >= 0) S2[ls] = s; F2[l] = f; }
 }
}