package training

import (
	"math/rand"

	deep "github.com/patrikeh/go-deep"
)

// Example is an input-target pair
type Example struct {
	Input []float64
	// Sparse, when set, is used instead of Input
	Sparse   *deep.Sparse
	Response []float64
}

// sparse returns the sparse input of e, converting Input on first use
func (e *Example) sparse() *deep.Sparse {
	if e.Sparse == nil {
		e.Sparse = deep.NewSparse(e.Input)
	}

	return e.Sparse
}

// Examples is a set of input-output pairs
type Examples []Example

// Shuffle shuffles slice in-place
func (e Examples) Shuffle(random *rand.Rand) {
	random.Shuffle(len(e), func(i, j int) { e[i], e[j] = e[j], e[i] })
}

// Split assigns each element to two new slices
// according to probability p
func (e Examples) Split(p float64, random *rand.Rand) (first, second Examples) {
	for i := 0; i < len(e); i++ {
		if p > random.Float64() {
			first = append(first, e[i])
		} else {
			second = append(second, e[i])
		}
	}
	return
}

// SplitSize splits slice into parts of size size
func (e Examples) SplitSize(size int) []Examples {
	res := make([]Examples, 0)
	for i := 0; i < len(e); i += size {
		res = append(res, e[i:min(i+size, len(e))])
	}
	return res
}

// SplitN splits slice into n parts
func (e Examples) SplitN(n int) []Examples {
	res := make([]Examples, n)
	for i, el := range e {
		res[i%n] = append(res[i%n], el)
	}
	return res
}
