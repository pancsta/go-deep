package deep

import (
	"errors"
	"fmt"
	"slices"
	"sync"
)

var (
	// ErrInvalidConfig means a network can't be built from a Config
	ErrInvalidConfig = errors.New("invalid config")
	// ErrDimension means a slice doesn't match the layer it is for
	ErrDimension = errors.New("dimension mismatch")
)

// Sparse is a network input holding only the nonzero features. It makes the
// first layer cost O(len(Idx)*Out) instead of O(In*Out), which matters for
// one-hot encodings where only a few dozen features are active.
type Sparse struct {
	// Idx holds the feature indexes.
	Idx []int32
	// Val holds the value of each feature pointed at by Idx.
	Val []float64
}

// NewSparse converts a dense input, dropping the zeros.
func NewSparse(dense []float64) *Sparse {
	sp := &Sparse{Idx: make([]int32, 0, len(dense)), Val: make([]float64, 0, len(dense))}
	for i, v := range dense {
		if v != 0 {
			sp.Idx = append(sp.Idx, int32(i))
			sp.Val = append(sp.Val, v)
		}
	}

	return sp
}

// Scratch holds the per-pass working buffers of a network. It lets several
// goroutines run forward and backward passes over the same weights at once.
type Scratch struct {
	// Act holds the activations of each layer.
	Act [][]float64
	// Net holds the pre-activation values of each layer.
	Net [][]float64
	// Delta holds the error of each layer.
	Delta [][]float64
	// G accumulates the gradients, laid out like Neural.P.
	G []float64
	// Touched lists the first layer inputs that wrote into G.
	Touched []int32

	seen []bool
}

// Neural is a neural network. Predict is safe for concurrent use, training is not.
type Neural struct {
	Layers []*Layer
	Config *Config
	// P holds all weights and biases, layer by layer. Layer.W and Layer.B are
	// windows into it, so that a solver can update the network in one pass.
	P []float64
	// G holds the gradients, laid out like P.
	G []float64

	// dirty lists the first layer inputs holding a gradient in G.
	dirty     []int32
	dirtySeen []bool

	mu sync.Mutex
	sc *Scratch
}

// NewNeural returns a new neural network. It fills in defaults on a copy of c, so c can be reused.
func NewNeural(c *Config) (*Neural, error) {
	if c == nil {
		return nil, fmt.Errorf("config is nil: %w", ErrInvalidConfig)
	}
	config := *c
	config.Layout = slices.Clone(c.Layout)
	config.applyDefaults()
	if err := config.validate(); err != nil {
		return nil, err
	}

	layers := initializeLayers(&config)
	// biases come last, so that a seed keeps reproducing the same network
	if config.Bias {
		for _, l := range layers {
			l.initBias(config.Weight)
		}
	} else {
		for _, l := range layers {
			l.B = make([]float64, l.Out)
		}
	}

	n := &Neural{Layers: layers, Config: &config}
	n.linkParams()
	n.dirtySeen = make([]bool, config.Inputs)
	n.sc = n.NewScratch()

	return n, nil
}

func initializeLayers(c *Config) []*Layer {
	layers := make([]*Layer, len(c.Layout))
	for i := range layers {
		act := c.Activation
		if i == (len(layers)-1) && c.Mode != ModeDefault {
			act = OutputActivation(c.Mode)
		}
		layers[i] = NewLayer(c.Layout[i], act)
	}

	for i := 0; i < len(layers)-1; i++ {
		layers[i].Connect(layers[i+1], c.Weight)
	}
	layers[0].initInputs(c.Inputs, c.Weight)

	return layers
}

// linkParams flattens the weights and biases into P and G, and points the
// layers back at their window of it.
func (n *Neural) linkParams() {
	size := 0
	for _, l := range n.Layers {
		l.wOff = size
		size += l.In * l.Out
		l.bOff = size
		size += l.Out
	}
	n.P, n.G = make([]float64, size), make([]float64, size)
	for _, l := range n.Layers {
		copy(n.P[l.wOff:], l.W)
		copy(n.P[l.bOff:], l.B)
		l.W = n.P[l.wOff : l.wOff+l.In*l.Out]
		l.B = n.P[l.bOff : l.bOff+l.Out]
	}
}

// NewScratch allocates a set of working buffers for one goroutine.
func (n *Neural) NewScratch() *Scratch {
	sc := &Scratch{
		Act:   make([][]float64, len(n.Layers)),
		Net:   make([][]float64, len(n.Layers)),
		Delta: make([][]float64, len(n.Layers)),
		G:     make([]float64, len(n.P)),
		seen:  make([]bool, n.Layers[0].In),
	}
	for i, l := range n.Layers {
		sc.Act[i] = make([]float64, l.Out)
		sc.Net[i] = make([]float64, l.Out)
		sc.Delta[i] = make([]float64, l.Out)
	}

	return sc
}

// Reset clears the gradients of sc.
func (n *Neural) Reset(sc *Scratch) {
	l0 := n.Layers[0]
	for _, i := range sc.Touched {
		clear(sc.G[int(i)*l0.Out : (int(i)+1)*l0.Out])
		sc.seen[i] = false
	}
	sc.Touched = sc.Touched[:0]
	// everything past the first layer weights is small enough to clear at once
	clear(sc.G[l0.In*l0.Out:])
}

// Forward computes a forward pass, leaving the result in the activations.
func (n *Neural) Forward(input []float64) error {
	n.mu.Lock()
	defer n.mu.Unlock()

	return n.forward(n.sc, nil, input)
}

// ForwardSparse computes a forward pass from a sparse input.
func (n *Neural) ForwardSparse(input *Sparse) error {
	n.mu.Lock()
	defer n.mu.Unlock()

	return n.forward(n.sc, input, nil)
}

// forward runs the layers of n. The first layer sees sp, or dense, the others
// see the activations of the previous one.
func (n *Neural) forward(sc *Scratch, sp *Sparse, dense []float64) error {
	l0 := n.Layers[0]
	if sp != nil {
		for _, i := range sp.Idx {
			if int(i) >= l0.In {
				return fmt.Errorf("got input %d, want at most %d: %w", i, l0.In-1, ErrDimension)
			}
		}
	} else if len(dense) != l0.In {
		return fmt.Errorf("got %d inputs, want %d: %w", len(dense), l0.In, ErrDimension)
	}

	net := sc.Net[0]
	clear(net)
	if sp != nil {
		for k, idx := range sp.Idx {
			axpy(net, l0.row(int(idx)), sp.Val[k])
		}
	} else {
		for i, v := range dense {
			if v != 0 {
				axpy(net, l0.row(i), v)
			}
		}
	}
	// the bias is added last, which keeps the sums bit identical to the
	// synapse based version this network used to have
	addInto(net, l0.B)
	l0.fire(net, sc.Act[0])

	for i := 1; i < len(n.Layers); i++ {
		l, prev := n.Layers[i], sc.Act[i-1]
		net := sc.Net[i]
		clear(net)
		for p, v := range prev {
			axpy(net, l.row(p), v)
		}
		addInto(net, l.B)
		l.fire(net, sc.Act[i])
	}

	return nil
}

// Predict computes a forward pass and returns a prediction
func (n *Neural) Predict(input []float64) ([]float64, error) {
	return n.predict(NewSparse(input), len(input))
}

// PredictSparse computes a forward pass from a sparse input and returns a prediction
func (n *Neural) PredictSparse(input *Sparse) ([]float64, error) {
	return n.predict(input, n.Config.Inputs)
}

func (n *Neural) predict(sp *Sparse, inputs int) ([]float64, error) {
	n.mu.Lock()
	defer n.mu.Unlock()

	if inputs != n.Config.Inputs {
		return nil, fmt.Errorf("predicting: got %d inputs, want %d: %w",
			inputs, n.Config.Inputs, ErrDimension)
	}
	if err := n.forward(n.sc, sp, nil); err != nil {
		return nil, fmt.Errorf("predicting: %w", err)
	}

	return slices.Clone(n.sc.Act[len(n.Layers)-1]), nil
}

// Backward runs a backward pass for the response ideal and accumulates the
// gradients into sc.G. Call Forward or forward on sc first.
func (n *Neural) Backward(sc *Scratch, sp *Sparse, ideal []float64) {
	last := len(n.Layers) - 1
	outputDeltas(n.Layers[last], n.Config.Loss, ideal, sc.Act[last], sc.Delta[last])

	// deltas of the hidden layers
	for i := last - 1; i >= 0; i-- {
		l, next := n.Layers[i], n.Layers[i+1]
		d, nextD := sc.Delta[i], sc.Delta[i+1]
		for j := 0; j < l.Out; j++ {
			d[j] = dActivate(l, j, sc.Act[i][j]) * dot(next.row(j), nextD)
		}
	}

	// gradients, one scaled row per input, and a bias for every neuron
	for i, l := range n.Layers {
		d := sc.Delta[i]
		if i == 0 {
			for k, idx := range sp.Idx {
				lo := int(idx) * l.Out
				axpy(sc.G[lo:lo+l.Out], d, sp.Val[k])
			}
			n.markTouched(sc, sp)
		} else {
			for p, v := range sc.Act[i-1] {
				if v != 0 {
					lo := l.wOff + p*l.Out
					axpy(sc.G[lo:lo+l.Out], d, v)
				}
			}
		}
		addBiasGrad(n, l, sc.G, d)
	}
}

// addBiasGrad accumulates the bias gradient of one layer, which only exists
// when the network was built with biases.
func addBiasGrad(n *Neural, l *Layer, g, d []float64) {
	if !n.Config.Bias {
		return
	}
	axpy(g[l.bOff:l.bOff+l.Out], d, 1)
}

// markTouched records which first layer rows now hold a gradient.
func (n *Neural) markTouched(sc *Scratch, sp *Sparse) {
	for _, i := range sp.Idx {
		if !sc.seen[i] {
			sc.seen[i] = true
			sc.Touched = append(sc.Touched, i)
		}
	}
}

// MergeGrads adds the gradients of sc to n.G.
func (n *Neural) MergeGrads(sc *Scratch) {
	l0 := n.Layers[0]
	for _, i := range sc.Touched {
		lo := int(i) * l0.Out
		addInto(n.G[lo:lo+l0.Out], sc.G[lo:lo+l0.Out])
		if !n.dirtySeen[i] {
			n.dirtySeen[i] = true
			n.dirty = append(n.dirty, i)
		}
	}
	addInto(n.G[l0.In*l0.Out:], sc.G[l0.In*l0.Out:])
}

// DivGrads divides the gradients written since the last call by d. Dividing
// the sum of a batch is not the same as multiplying by 1/d, so the trainers
// divide.
func (n *Neural) DivGrads(d float64) {
	for _, i := range n.dirty {
		row := n.gradRow(i)
		for k := range row {
			row[k] /= d
		}
	}
	tail := n.G[n.Layers[0].In*n.Layers[0].Out:]
	for k := range tail {
		tail[k] /= d
	}
}

// gradRow returns the first layer gradient row of input i.
func (n *Neural) gradRow(i int32) []float64 {
	lo := int(i) * n.Layers[0].Out

	return n.G[lo : lo+n.Layers[0].Out]
}

// ClearGrads zeroes the gradients written since the last call.
func (n *Neural) ClearGrads() {
	l0 := n.Layers[0]
	for _, i := range n.dirty {
		clear(n.G[int(i)*l0.Out : (int(i)+1)*l0.Out])
		n.dirtySeen[i] = false
	}
	n.dirty = n.dirty[:0]
	clear(n.G[l0.In*l0.Out:])
}

// TrainStep runs a forward and a backward pass for one example, accumulating
// the gradients into sc.G. It doesn't touch the weights.
func (n *Neural) TrainStep(sc *Scratch, sp *Sparse, ideal []float64) error {
	if err := n.forward(sc, sp, nil); err != nil {
		return err
	}
	n.Backward(sc, sp, ideal)

	return nil
}

// NumWeights returns the number of weights in the network
func (n *Neural) NumWeights() int { return len(n.P) }

// Clone returns an independent network with the same topology, activations and weights
func (n *Neural) Clone() (*Neural, error) {
	config := *n.Config
	config.Weight = zeroWeight
	clone, err := NewNeural(&config)
	if err != nil {
		return nil, fmt.Errorf("cloning: %w", err)
	}
	// activations can be changed per neuron after construction
	for i, l := range n.Layers {
		copy(clone.Layers[i].Acts, l.Acts)
		clone.Layers[i].A = l.A
	}
	copy(clone.P, n.P)

	return clone, nil
}

func (n *Neural) String() string {
	var s string
	for _, l := range n.Layers {
		s = fmt.Sprintf("%s\n%s", s, l)
	}

	return s
}
