package nn

import (
	"goForge/autoGrad"
	"goForge/tensor"
	"testing"
)

func TestAccuracy(t *testing.T) {
	logits := []float32{
		2, 1, 0, 0, 3, 1,
	}
	labels := []int{0, 1}

	val := Accuracy(autoGrad.NewVar(tensor.NewTensor(logits, 2, 3)), labels)

	if val != 1 {
		t.Fatalf("Accuracy: expected 1, got %f", val)
	}
}
