package main

import (
	"fmt"
	"math/rand"

	"goForge/autoGrad"
	"goForge/nn"
	"goForge/optim"
	"goForge/tensor"
)

// makeData builds perClass points around each of 3 centers.
func makeData(perClass int, rng *rand.Rand) ([]float32, []int) {
	centers := [][2]float32{{0, 2}, {-2, -1}, {2, -1}}

	var data []float32
	var labels []int
	for c, center := range centers {
		for k := 0; k < perClass; k++ {
			data = append(data,
				center[0]+float32(rng.NormFloat64()*0.4),
				center[1]+float32(rng.NormFloat64()*0.4),
			)
			labels = append(labels, c)
		}
	}
	return data, labels
}

func main() {
	rng := rand.New(rand.NewSource(42))

	data, labels := makeData(30, rng)
	n := len(labels)
	x := autoGrad.NewVar(tensor.NewTensor(data, n, 2))

	model := nn.NewMLP(2, 16, 3, rng)
	opt := optim.NewSgd(model.Params(), 0.1)

	for step := 0; step < 1000; step++ {
		logits := model.Forward(x)
		loss := autoGrad.SoftmaxCrossEntropy(logits, labels)

		opt.ZeroGrad()
		loss.Backward()
		opt.Step()

		if step%100 == 0 {
			fmt.Printf("step %d  loss %.4f  accuracy %.2f\n",
				step, loss.Data.Data[0], nn.Accuracy(logits, labels))
		}
	}

	final := model.Forward(x)
	fmt.Printf("final accuracy: %.2f\n", nn.Accuracy(final, labels))
}
