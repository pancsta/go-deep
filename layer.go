package deep

import "fmt"

// Layer is a fully connected layer of neurons.
//
// W is column-major: W[i*Out+j] is the weight from input i to neuron j. A
// single nonzero input therefore scales one contiguous run of Out weights,
// which keeps the forward and backward passes streaming over memory.
type Layer struct {
	// A is the layer activation. Softmax is applied to the whole layer, once
	// every neuron has fired.
	A ActivationType
	// In is the number of inputs, ie. the size of the previous layer.
	In int
	// Out is the number of neurons.
	Out int
	// W holds the weights, column-major, as described on the type.
	W []float64
	// B holds the neuron biases.
	B []float64
	// Acts overrides A per neuron.
	Acts []ActivationType

	// wOff and bOff are the offsets of W and B in Neural.P.
	wOff, bOff int
}

// NewLayer creates a new layer with out nodes
func NewLayer(out int, activation ActivationType) *Layer {
	// softmax is applied to the layer values, after each neuron fired linearly
	act := activation
	if activation == ActivationSoftmax {
		act = ActivationLinear
	}
	acts := make([]ActivationType, out)
	for i := range acts {
		acts[i] = act
	}

	return &Layer{A: activation, Out: out, Acts: acts}
}

// Connect fully connects layer l to next and initializes the weights. Weights
// are generated in input-major order, so that a seed keeps reproducing the
// same network.
func (l *Layer) Connect(next *Layer, weight WeightInitializer) {
	next.In = l.Out
	next.W = make([]float64, l.Out*next.Out)
	for i := range next.W {
		next.W[i] = weight()
	}
	next.B = make([]float64, next.Out)
}

// initInputs sizes l as the input layer of a network with n inputs. Weights are
// generated neuron by neuron, the order the synapse based version used, so a
// seed keeps reproducing the same network as before.
func (l *Layer) initInputs(n int, weight WeightInitializer) {
	l.In = n
	l.W = make([]float64, n*l.Out)
	for j := 0; j < l.Out; j++ {
		for i := 0; i < n; i++ {
			l.W[i*l.Out+j] = weight()
		}
	}
}

// initBias generates the biases of l.
func (l *Layer) initBias(weight WeightInitializer) {
	l.B = make([]float64, l.Out)
	for i := range l.B {
		l.B[i] = weight()
	}
}

// uniform reports the activation shared by every neuron of l, or
// ActivationNone when they differ.
func (l *Layer) uniform() ActivationType {
	act := l.Acts[0]
	for _, a := range l.Acts[1:] {
		if a != act {
			return ActivationNone
		}
	}

	return act
}

// row returns the Out weights that input i scales.
func (l *Layer) row(i int) []float64 {
	return l.W[i*l.Out : (i+1)*l.Out]
}

// fire computes the activations of l from the pre-activation values net.
func (l *Layer) fire(net, act []float64) {
	if a := l.uniform(); a != ActivationNone && !isSoftmax(l.A) {
		activateAll(a, net, act)
	} else {
		for j, x := range net {
			act[j] = GetActivation(l.Acts[j]).F(x)
		}
	}
	if isSoftmax(l.A) {
		softmaxInPlace(act)
	}
}

func isSoftmax(a ActivationType) bool { return a == ActivationSoftmax }

// String renders the weights of l, neuron by neuron, bias last.
func (l Layer) String() string {
	weights := make([][]float64, l.Out)
	for j := range weights {
		weights[j] = make([]float64, l.In+1)
		for i := 0; i < l.In; i++ {
			weights[j][i] = l.W[i*l.Out+j]
		}
		weights[j][l.In] = l.B[j]
	}

	return fmt.Sprintf("%+v", weights)
}
