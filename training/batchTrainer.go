package training

import (
	"errors"
	"fmt"
	"math/rand"
	"slices"
	"sync"
	"time"

	deep "github.com/patrikeh/go-deep"
)

// BatchTrainer implements parallelized batch training
type BatchTrainer struct {
	verbosity   int
	batchSize   int
	parallelism int
	solver      Solver
	printer     *StatsPrinter
	random      *rand.Rand

	// scratch holds one set of working buffers per worker, so that the workers
	// can share the weights instead of copying them
	scratch []*deep.Scratch
}

// NewBatchTrainer returns a BatchTrainer, which shuffles the examples with random
func NewBatchTrainer(solver Solver, verbosity, batchSize, parallelism int, random *rand.Rand) *BatchTrainer {
	return &BatchTrainer{
		solver:      solver,
		verbosity:   verbosity,
		batchSize:   iparam(batchSize, 1),
		parallelism: iparam(parallelism, 1),
		printer:     NewStatsPrinter(),
		random:      random,
	}
}

// Train trains n
func (t *BatchTrainer) Train(n *deep.Neural, examples, validation Examples, iterations int) error {
	if err := checkTraining(n, examples, validation, iterations, t.solver, t.random); err != nil {
		return fmt.Errorf("training: %w", err)
	}
	if t.batchSize < 1 || t.parallelism < 1 {
		return fmt.Errorf("training: batch size %d and parallelism %d must be positive: %w", t.batchSize, t.parallelism, ErrInvalidTraining)
	}
	t.scratch = make([]*deep.Scratch, t.parallelism)
	for i := range t.scratch {
		t.scratch[i] = n.NewScratch()
	}

	train := slices.Clone(examples)

	t.solver.Init(n.NumWeights())
	report := t.verbosity > 0 && len(validation) > 0
	if report {
		if err := t.printer.Init(n); err != nil {
			return fmt.Errorf("training: %w", err)
		}
	}

	ts := time.Now()
	for it := 1; it <= iterations; it++ {
		train.Shuffle(t.random)
		batches := train.SplitSize(t.batchSize)

		for _, b := range batches {
			if err := t.calculateBatch(n, b); err != nil {
				return fmt.Errorf("training: %w", err)
			}
			for _, sc := range t.scratch {
				n.MergeGrads(sc)
				n.Reset(sc)
			}

			n.DivGrads(float64(len(b)))
			t.solver.Update(n.P, n.G, it)
			n.ClearGrads()
		}

		if report && it%t.verbosity == 0 {
			if err := t.printer.PrintProgress(n, validation, time.Since(ts), it); err != nil {
				return fmt.Errorf("training: %w", err)
			}
		}
	}
	return nil
}

// calculateBatch deals the batch out round robin, so that the result doesn't depend on scheduling.
func (t *BatchTrainer) calculateBatch(n *deep.Neural, batch Examples) error {
	workers := min(len(t.scratch), len(batch))
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for id := range workers {
		wg.Go(func() {
			sc := t.scratch[id]
			for i := id; i < len(batch); i += workers {
				if errs[id] = n.TrainStep(sc, batch[i].sparse(), batch[i].Response); errs[id] != nil {
					return
				}
			}
		})
	}
	wg.Wait()
	return errors.Join(errs...)
}
