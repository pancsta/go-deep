package deep

// dActivate applies the derivative of the activation of neuron j of l, given
// its activated value y.
func dActivate(l *Layer, j int, y float64) float64 {
	return GetActivation(l.Acts[j]).Df(y)
}

// outputDeltas sets deltas to ∂loss/∂(net input) for each neuron of the output
// layer, given its activations act.
func outputDeltas(l *Layer, lossType LossType, ideal, act, deltas []float64) {
	loss := GetLoss(lossType)
	for i := range deltas {
		deltas[i] = loss.Df(act[i], ideal[i], dActivate(l, i, act[i]))
	}

	// Loss.Df sees one output at a time, which is enough unless softmax couples them.
	// Cross entropy cancels the coupling. MSE does not, so apply softmax's Jacobian:
	// delta[i] = p[i]·(error[i] - Σ p[j]·error[j]).
	if l.A != ActivationSoftmax || lossType != LossMeanSquared {
		return
	}
	var weightedError float64
	for i := range act {
		weightedError += act[i] * deltas[i]
	}
	for i := range deltas {
		deltas[i] = act[i] * (deltas[i] - weightedError)
	}
}
