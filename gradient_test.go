package deep

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	gradientStep      = 1e-6
	gradientTolerance = 1e-7
)

// Test_Gradients compares the gradients of a backward pass with the measured
// slope of the reported loss, for every mode's default loss and for MSE where
// it can be chosen instead.
func Test_Gradients(t *testing.T) {
	modes := []struct {
		name string
		mode Mode
		loss LossType // LossNone selects the mode's default
	}{
		{"default", ModeDefault, LossNone},
		{"regression", ModeRegression, LossNone},
		{"binary", ModeBinary, LossNone},
		{"binary-mse", ModeBinary, LossMeanSquared},
		{"multiclass", ModeMultiClass, LossNone},
		{"multiclass-mse", ModeMultiClass, LossMeanSquared},
		{"multilabel", ModeMultiLabel, LossNone},
		{"multilabel-mse", ModeMultiLabel, LossMeanSquared},
	}
	activations := []struct {
		name       string
		activation ActivationType
	}{
		{"sigmoid", ActivationSigmoid},
		{"tanh", ActivationTanh},
		{"relu", ActivationReLU},
		{"linear", ActivationLinear},
	}
	// Three outputs matter: with two, many wrong softmax Jacobians look right by symmetry.
	shapes := []struct {
		layout []int
		ideal  []float64
	}{
		{[]int{1}, []float64{1}},
		{[]int{3}, []float64{0.7, 0.2, 0.1}},
		{[]int{4, 1}, []float64{1}},
		{[]int{4, 2}, []float64{0.8, 0.2}},
		{[]int{4, 3}, []float64{0.7, 0.2, 0.1}},
		{[]int{5, 4, 3, 3}, []float64{0.7, 0.2, 0.1}},
	}
	input := []float64{0.3, 0.2, 0.7}

	for _, m := range modes {
		for _, a := range activations {
			for _, s := range shapes {
				if m.mode == ModeMultiClass && len(s.ideal) < 2 {
					continue // softmax needs at least two outputs
				}
				config := &Config{
					Inputs:     3,
					Layout:     s.layout,
					Activation: a.activation,
					Mode:       m.mode,
					Loss:       m.loss,
					Bias:       true,
					Weight:     distinctWeights(),
				}
				t.Run(fmt.Sprintf("%s/%s/%v", m.name, a.name, s.layout), func(t *testing.T) {
					assertGradients(t, newTestNeural(t, config), input, s.ideal)
				})
			}
		}
	}

	// Without a mode, softmax is allowed as the activation of a network with only an output layer.
	for _, loss := range []LossType{LossNone, LossCrossEntropy} {
		for _, s := range shapes[1:2] {
			config := &Config{Inputs: 3, Layout: s.layout, Activation: ActivationSoftmax, Loss: loss, Bias: true, Weight: distinctWeights()}
			t.Run(fmt.Sprintf("default-softmax/%s/%v", loss, s.layout), func(t *testing.T) {
				assertGradients(t, newTestNeural(t, config), input, s.ideal)
			})
		}
	}
}

// distinctWeights is deterministic, breaks symmetry and stays positive to avoid the ReLU kink.
func distinctWeights() WeightInitializer {
	var i float64
	return func() float64 {
		i++
		return 0.2 + 0.15*math.Sin(i)
	}
}

func assertGradients(t *testing.T, n *Neural, input, ideal []float64) {
	t.Helper()
	require.NoError(t, n.Forward(input))

	sc := n.NewScratch()
	require.NoError(t, n.TrainStep(sc, NewSparse(input), ideal))
	n.MergeGrads(sc)
	got := slices.Clone(n.G)
	n.Reset(sc)
	n.ClearGrads()

	// MeanSquared.Df differentiates ½Σ(y-t)², whereas MeanSquared.F reports Σ(y-t)²/outputs.
	scale := 1.0
	if n.Config.Loss == LossMeanSquared {
		scale = 2 / float64(len(ideal))
	}

	loss := func() float64 {
		out, err := n.Predict(input)
		require.NoError(t, err)
		return GetLoss(n.Config.Loss).F([][]float64{out}, [][]float64{ideal})
	}
	// Absolute tolerance, because a relative error is undefined for a zero gradient.
	slope := func(idx int) float64 {
		w := n.P[idx]
		n.P[idx] = w + gradientStep
		up := loss()
		n.P[idx] = w - gradientStep
		down := loss()
		n.P[idx] = w

		return (up - down) / (2 * gradientStep)
	}

	for i, l := range n.Layers {
		ok := true
		for j := 0; j < l.Out && ok; j++ {
			for k := 0; k < l.In; k++ {
				idx := l.wOff + k*l.Out + j
				ok = assert.InDelta(t, slope(idx), scale*got[idx], gradientTolerance,
					"layer %d, neuron %d, weight %d", i, j, k)
			}
			idx := l.bOff + j
			ok = assert.InDelta(t, slope(idx), scale*got[idx], gradientTolerance,
				"layer %d, neuron %d, bias", i, j)
		}
		if !ok {
			return // one mismatch per network is enough
		}
	}
}
