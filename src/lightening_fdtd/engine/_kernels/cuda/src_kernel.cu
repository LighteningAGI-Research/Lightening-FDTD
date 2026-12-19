
extern "C" __global__ void ${nm}(
    ${p0} S0, ${p0} S1, ${p0} S2,
    ${p0} F0, ${p0} F1, ${p0} F2,
    const int* __restrict__ TC, const i64* __restrict__ TL, const i64* __restrict__ TS,
    const i64* __restrict__ TP, const int* __restrict__ SID, const ${p1} CW,
    const double* __restrict__ VT, const i64* __restrict__ CTR${segp})
{
${segh}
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