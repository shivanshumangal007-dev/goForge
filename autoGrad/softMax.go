package autoGrad

import (
	"goForge/tensor"
	"math"
)

func SoftmaxCrossEntropy(logits *Var, labels []int) *Var {
	shape := logits.Data.Shape()
	if len(shape) != 2 {
		panic("autoGrad.SoftmaxCrossEntropy: logits must be [rows, categories]")
	}
	rows, cols := shape[0], shape[1]
	if len(labels) != rows {
		panic("autoGrad.SoftmaxCrossEntropy: need one label per row")
	}
	for _, l := range labels {
		if l < 0 || l >= cols {
			panic("autoGrad.SoftmaxCrossEntropy: label out of range")
		}
	}

	probs := make([]float32, rows*cols) // saved for the backward step
	var total float32

	for i := 0; i < rows; i++ {
		row := logits.Data.Data[i*cols : (i+1)*cols] // this row's scores, no copy

		// TODO 1: find the biggest score in this row
		m := row[0]
		for _, val := range row {
			if val > m {
				m = val
			}
		}
		// TODO 2: for each score, compute exp(score - max), store it in probs, and add it to a running sum
		sum := float32(0)
		//probs := make([]float32, len(row))
		for v, val := range row {
			probs[i*cols+v] = float32(math.Exp(float64(val - m)))
			sum += probs[i*cols+v]
		}
		// TODO 3: divide each stored value of this row by that sum, so they become probabilities
		for v := range row {
			probs[i*cols+v] = probs[i*cols+v] / sum
		}
		// TODO 4: total += -log(probability of the correct category, labels[i])
		total += float32(-math.Log(float64(probs[i*cols+labels[i]])))
	}

	out := &Var{
		Data: tensor.NewTensor([]float32{total / float32(rows)}, 1),
		Grad: tensor.Zeros(1),
		prev: []*Var{logits},
	}

	out.backward = func() {
		for i := 0; i < rows; i++ {
			for j := 0; j < cols; j++ {
				g := probs[i*cols+j]
				if j == labels[i] {
					g -= 1
				}
				logits.Grad.Data[i*cols+j] += out.Grad.Data[0] * g / float32(rows)
			}
		}
	}
	return out
}
