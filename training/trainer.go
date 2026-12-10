package training

import (
	"fmt"
	"math/rand"
	"slices"
	"time"

	deep "github.com/patrikeh/go-deep"
)

// Trainer is a neural network trainer
type Trainer interface {
	Train(n *deep.Neural, examples, validation Examples, iterations int) error
}

// OnlineTrainer is a basic, online network trainer
type OnlineTrainer struct {
	solver    Solver
	printer   *StatsPrinter
	verbosity int
	random    *rand.Rand
	scratch   *deep.Scratch
}

// NewTrainer creates a new trainer, which shuffles the examples with random
func NewTrainer(solver Solver, verbosity int, random *rand.Rand) *OnlineTrainer {
	return &OnlineTrainer{
		solver:    solver,
		printer:   NewStatsPrinter(),
		verbosity: verbosity,
		random:    random,
	}
}

// Train trains n
func (t *OnlineTrainer) Train(n *deep.Neural, examples, validation Examples, iterations int) error {
	if err := checkTraining(n, examples, validation, iterations, t.solver, t.random); err != nil {
		return fmt.Errorf("training: %w", err)
	}
	t.scratch = n.NewScratch()
	t.solver.Init(n.NumWeights())
	report := t.verbosity > 0 && len(validation) > 0
	if report {
		if err := t.printer.Init(n); err != nil {
			return fmt.Errorf("training: %w", err)
		}
	}

	train := slices.Clone(examples)

	ts := time.Now()
	for i := 1; i <= iterations; i++ {
		train.Shuffle(t.random)
		for j := range train {
			if err := t.learn(n, &train[j], i); err != nil {
				return fmt.Errorf("training: %w", err)
			}
		}
		if report && i%t.verbosity == 0 {
			if err := t.printer.PrintProgress(n, validation, time.Since(ts), i); err != nil {
				return fmt.Errorf("training: %w", err)
			}
		}
	}
	return nil
}

func (t *OnlineTrainer) learn(n *deep.Neural, e *Example, it int) error {
	if err := n.TrainStep(t.scratch, e.sparse(), e.Response); err != nil {
		return err
	}
	n.MergeGrads(t.scratch)
	n.Reset(t.scratch)
	t.solver.Update(n.P, n.G, it)
	n.ClearGrads()

	return nil
}
