package deep

// The kernels below are scalar on purpose. They run over one row of a layer at
// a time, too short and too memory bound for the portable simd package to pay
// for its per-call overhead; measured 30% slower than these loops on a Zen 5
// client with 512-bit vectors. SIMD is used where it measured faster, on the
// long contiguous passes, see training/kernels_simd.go.

// axpy adds s*src to dst.
func axpy(dst, src []float64, s float64) {
	for i, v := range src {
		dst[i] += s * v
	}
}

// dot returns the dot product of a and b.
func dot(a, b []float64) float64 {
	var sum float64
	for i, v := range a {
		sum += v * b[i]
	}

	return sum
}

// addInto adds src to dst.
func addInto(dst, src []float64) {
	for i, v := range src {
		dst[i] += v
	}
}
