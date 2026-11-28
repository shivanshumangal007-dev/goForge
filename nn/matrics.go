package nn

import "goForge/autoGrad"

func Accuracy(logits *autoGrad.Var, labels []int) float32 {
	shape := logits.Data.Shape()
	rows, cols := shape[0], shape[1]

	correct := 0
	for i := range rows {
		best := 0
		for j := 1; j < cols; j++ {
			if logits.Data.Data[i*cols+j] > logits.Data.Data[i*cols+best] {
				best = j
			}
		}
		if best == labels[i] {
			correct++
		}
	}
	return float32(correct) / float32(rows)
}
