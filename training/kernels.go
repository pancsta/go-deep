//go:build !goexperiment.simd

package training

// sgdUpdate applies one step of momentum SGD to every weight. Both files of
// this kernel exist so that the SIMD build can be swapped in without touching
// the solver.
func sgdUpdate(w, g, m []float64, lr, mu float64, nesterov bool) {
	if nesterov {
		for i, gi := range g {
			mi := mu*m[i] - lr*gi
			m[i] = mi
			w[i] += mu*mi - lr*gi
		}
		return
	}
	for i, gi := range g {
		mi := mu*m[i] - lr*gi
		m[i] = mi
		w[i] += mi
	}
}
