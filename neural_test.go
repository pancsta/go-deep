package deep

import (
	"math/rand"
	"slices"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newTestNeural(t *testing.T, c *Config) *Neural {
	t.Helper()
	n, err := NewNeural(c)
	require.NoError(t, err)
	return n
}

func newRand() *rand.Rand {
	return rand.New(rand.NewSource(0))
}

func Test_Init(t *testing.T) {
	n := newTestNeural(t, &Config{
		Inputs:     3,
		Layout:     []int{4, 4, 2},
		Activation: ActivationTanh,
		Mode:       ModeBinary,
		Weight:     NewUniform(newRand(), 0.5, 0),
		Bias:       true,
	})

	assert.Len(t, n.Layers, len(n.Config.Layout))
	for i, l := range n.Layers {
		assert.Equal(t, n.Config.Layout[i], l.Out)
	}
}

func Test_Forward(t *testing.T) {
	n := newTestNeural(t, &Config{
		Inputs:     3,
		Layout:     []int{3, 3, 3},
		Activation: ActivationReLU,
		Mode:       ModeMultiClass,
		Weight:     NewNormal(newRand(), 1.0, 0),
		Bias:       true,
	})
	// the values below are per neuron, in the shape ApplyWeights expects
	rows := [][][]float64{
		{
			{0.1, 0.4, 0.3},
			{0.3, 0.7, 0.7},
			{0.5, 0.2, 0.9},
		},
		{
			{0.2, 0.3, 0.5},
			{0.3, 0.5, 0.7},
			{0.6, 0.4, 0.8},
		},
		{
			{0.1, 0.4, 0.8},
			{0.3, 0.7, 0.2},
			{0.5, 0.2, 0.9},
		},
	}
	weights := make([][][]float64, len(rows))
	for i, layer := range rows {
		weights[i] = make([][]float64, len(layer))
		for j, row := range layer {
			weights[i][j] = append(slices.Clone(row), 1) // bias
		}
	}
	require.NoError(t, n.ApplyWeights(weights))
	for j := range n.Layers[1].Acts {
		n.Layers[1].Acts[j] = ActivationSigmoid
	}

	err := n.Forward([]float64{0.1, 0.2, 0.7})
	assert.Nil(t, err)

	expected := [][]float64{
		{1.3, 1.66, 1.72},
		{0.9320110830223464, 0.9684462334302945, 0.9785427102823965},
		{0.31106226665743886, 0.27860738455524936, 0.4103303487873119},
	}
	for i := range n.Layers {
		for j := range expected[i] {
			assert.InEpsilon(t, expected[i][j], n.sc.Act[i][j], 1e-12)
		}
	}

	err = n.Forward([]float64{0.1, 0.2})
	assert.ErrorIs(t, err, ErrDimension)

	clone, err := n.Clone()
	require.NoError(t, err)
	want, err := n.Predict([]float64{0.1, 0.2, 0.7})
	require.NoError(t, err)
	got, err := clone.Predict([]float64{0.1, 0.2, 0.7})
	require.NoError(t, err)
	assert.Equal(t, want, got, "a clone keeps per-neuron activations")
}

func Test_PredictRejectsWrongDimension(t *testing.T) {
	n := newTestNeural(t, &Config{Inputs: 2, Layout: []int{3, 1}, Weight: NewNormal(newRand(), 1, 0)})
	_, err := n.Predict([]float64{1, 2})
	require.NoError(t, err)

	out, err := n.Predict([]float64{1})
	assert.ErrorIs(t, err, ErrDimension)
	assert.Nil(t, out, "must not return the previous prediction")
}

func Test_PredictConcurrently(t *testing.T) {
	n := newTestNeural(t, &Config{Inputs: 2, Layout: []int{16, 16, 1}, Weight: NewNormal(newRand(), 1, 0)})
	inputs := [][]float64{{1, 2}, {-3, 4}, {0, 0}, {5, -5}}
	want := make([][]float64, len(inputs))
	for i, input := range inputs {
		var err error
		want[i], err = n.Predict(input)
		require.NoError(t, err)
	}

	const rounds = 200
	var wg sync.WaitGroup
	for i, input := range inputs {
		wg.Go(func() {
			for range rounds {
				got, err := n.Predict(input)
				assert.NoError(t, err)
				assert.Equal(t, want[i], got)
			}
		})
	}
	wg.Wait()
}

func Test_NumWeights(t *testing.T) {
	n := newTestNeural(t, &Config{Inputs: 2, Layout: []int{5, 5, 3}, Weight: NewNormal(newRand(), 1, 0)})
	// every neuron also carries a bias parameter, which is zero without Bias
	assert.Equal(t, 5*2+5*5+3*5+5+5+3, n.NumWeights())
}

func Test_RegressionHasOutputBias(t *testing.T) {
	n := newTestNeural(t, &Config{Inputs: 1, Layout: []int{1}, Mode: ModeRegression, Bias: true, Weight: NewNormal(newRand(), 1, 0)})
	assert.Len(t, n.Weights()[0][0], 2)
}

// Without Bias the network has no bias parameters, so they can't be trained
// and don't show up in a dump.
func Test_NoBias(t *testing.T) {
	n := newTestNeural(t, &Config{Inputs: 2, Layout: []int{3, 1}, Weight: NewUniform(newRand(), 0.5, 0)})

	assert.Len(t, n.Weights()[0][0], 2)
	assert.Len(t, n.Weights()[1][0], 3)
	sc := n.NewScratch()
	require.NoError(t, n.TrainStep(sc, NewSparse([]float64{1, 1}), []float64{1}))
	n.MergeGrads(sc)
	for _, l := range n.Layers {
		for _, b := range l.B {
			assert.Zero(t, b)
		}
		for _, g := range n.G[l.bOff : l.bOff+l.Out] {
			assert.Zero(t, g)
		}
	}
}

// A sparse input must reach the same prediction as its dense form.
func Test_SparseMatchesDense(t *testing.T) {
	n := newTestNeural(t, &Config{
		Inputs: 6, Layout: []int{5, 4, 3}, Activation: ActivationTanh,
		Mode: ModeMultiClass, Weight: NewUniform(newRand(), 0.5, 0), Bias: true,
	})
	dense := []float64{0, 0.5, 0, -1.5, 0, 2}

	want, err := n.Predict(dense)
	require.NoError(t, err)
	got, err := n.PredictSparse(NewSparse(dense))
	require.NoError(t, err)
	assert.Equal(t, want, got)

	// the zero input has no sparse features at all
	zero := make([]float64, 6)
	want, err = n.Predict(zero)
	require.NoError(t, err)
	got, err = n.PredictSparse(&Sparse{})
	require.NoError(t, err)
	assert.Equal(t, want, got)

	_, err = n.PredictSparse(&Sparse{Idx: []int32{6}, Val: []float64{1}})
	assert.ErrorIs(t, err, ErrDimension)
}
