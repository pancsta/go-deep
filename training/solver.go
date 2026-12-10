package training

import "math"

// Solver implements an update rule for training a NN
type Solver interface {
	// Init sizes the solver for a network with size weights
	Init(size int)
	// Update applies the gradients g to the weights w, in place. Gradients of
	// zero still move the weights of solvers that carry momentum.
	Update(w, g []float64, iteration int)
}

// SGD is stochastic gradient descent with nesterov/momentum
type SGD struct {
	lr       float64
	decay    float64
	momentum float64
	nesterov bool
	moments  []float64
}

// NewSGD returns a new SGD solver
func NewSGD(lr, momentum, decay float64, nesterov bool) *SGD {
	return &SGD{
		lr:       fparam(lr, 0.01),
		decay:    decay,
		momentum: momentum,
		nesterov: nesterov,
	}
}

// Init initializes vectors using number of weights in network
func (o *SGD) Init(size int) {
	o.moments = make([]float64, size)
}

// Update applies the momentum rule to every weight
func (o *SGD) Update(w, g []float64, iteration int) {
	lr := o.lr / (1 + o.decay*float64(iteration))
	sgdUpdate(w, g, o.moments, lr, o.momentum, o.nesterov)
}

// Adam is an Adam solver
type Adam struct {
	lr      float64
	beta    float64
	beta2   float64
	epsilon float64

	v, m  []float64
	steps []int // updates so far per weight, which is not the epoch
}

// NewAdam returns a new Adam solver
func NewAdam(lr, beta, beta2, epsilon float64) *Adam {
	return &Adam{
		lr:      fparam(lr, 0.001),
		beta:    fparam(beta, 0.9),
		beta2:   fparam(beta2, 0.999),
		epsilon: fparam(epsilon, 1e-8),
	}
}

// Init initializes vectors using number of weights in network
func (o *Adam) Init(size int) {
	o.v, o.m = make([]float64, size), make([]float64, size)
	o.steps = make([]int, size)
}

// Update applies the Adam rule to every weight. The bias correction is
// computed once per distinct step count rather than once per weight.
func (o *Adam) Update(w, g []float64, iteration int) {
	m, v, steps := o.m, o.v, o.steps
	var lrt float64
	curT := -1
	for i, gi := range g {
		steps[i]++
		if t := steps[i]; t != curT {
			curT = t
			lrt = o.lr * (math.Sqrt(1.0 - math.Pow(o.beta2, float64(t)))) /
				(1.0 - math.Pow(o.beta, float64(t)))
		}
		m[i] = o.beta*m[i] + (1.0-o.beta)*gi
		v[i] = o.beta2*v[i] + (1.0-o.beta2)*gi*gi
		w[i] += -lrt * (m[i] / (math.Sqrt(v[i]) + o.epsilon))
	}
}

func fparam(val, fallback float64) float64 {
	if val == 0.0 {
		return fallback
	}
	return val
}

func iparam(val, fallback int) int {
	if val == 0 {
		return fallback
	}
	return val
}
