struct cx { double x, y; };
__device__ __forceinline__ cx operator+(cx a, cx b) {
  return cx{__dadd_rn(a.x, b.x), __dadd_rn(a.y, b.y)}; }
__device__ __forceinline__ cx operator-(cx a, cx b) {
  return cx{__dsub_rn(a.x, b.x), __dsub_rn(a.y, b.y)}; }
__device__ __forceinline__ cx operator*(cx a, cx b) {
  return cx{__dsub_rn(__dmul_rn(a.x, b.x), __dmul_rn(a.y, b.y)),
            __fma_rn(a.y, b.x, __dmul_rn(a.x, b.y))}; }
__device__ __forceinline__ cx operator*(double r, cx c) {
  return cx{__dsub_rn(__dmul_rn(r, c.x), __dmul_rn(c.y, 0.0)),
            __fma_rn(c.x, 0.0, __dmul_rn(r, c.y))}; }
__device__ __forceinline__ cx operator*(cx c, double r) { return r * c; }
__device__ __forceinline__ cx operator/(cx a, double r) {
  const double t0 = 0.0 / r;
  const double t1 = __fma_rn(t0, 0.0, r);
  return cx{__ddiv_rn(__fma_rn(a.y, t0, a.x), t1),
            __ddiv_rn(__dsub_rn(a.y, __dmul_rn(a.x, t0)), t1)}; }
