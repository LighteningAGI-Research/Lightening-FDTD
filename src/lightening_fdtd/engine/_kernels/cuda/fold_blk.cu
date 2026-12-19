${roff}  if (p < ${n}) {
    const i64 qb = ${tag}PB[p];
    const i64 npp = ${tag}PN[p];
    const i64 po = ${tag}PO[p];
${floop}
      const i64 q = qb + (i64)f * npp;
      double ar = ${tag}ACR[q], ai = ${tag}ACI[q];
      for (i64 s = 0; s < ${cntexpr}; ++s) {
        const ${RB} v = ${tag}RB[s * ${n} + p];
        const i64 h = ro_s + s * ${stride} + po + f;
${av0}
${av1}
      }
      ${tag}ACR[q] = ar;
      ${tag}ACI[q] = ai;
${fend}  }
