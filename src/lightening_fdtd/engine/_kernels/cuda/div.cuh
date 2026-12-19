__device__ __forceinline__ double dev_div(double x, double d, double y) {
  double q = x * y;
  double r = __fma_rn(-d, q, x);
  q = __fma_rn(r, y, q);
  r = __fma_rn(-d, q, x);
  return __fma_rn(r, y, q);
}
__device__ __forceinline__ double dev_div3(double x, double d, double y) {
  double q = x * y;
  double r = __fma_rn(-d, q, x);
  return __fma_rn(r, y, q);
}
