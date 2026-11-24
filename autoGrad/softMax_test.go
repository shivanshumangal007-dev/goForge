package autoGrad

import (
	"goForge/tensor"
	"math"
	"testing"
)

// If you already have a helper called near, delete this one.
func near(a, b float32) bool {
	return math.Abs(float64(a-b)) < 1e-4
}

func logitsVar(data []float32, rows, cols int) *Var {
	return NewVar(tensor.NewTensor(data, rows, cols))
}

func checkClose(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %v, want %v", name, got, want)
	}
	for i := range want {
		if !near(got[i], want[i]) {
			t.Fatalf("%s: got %v, want %v", name, got, want)
		}
	}
}

func expectPanic(t *testing.T, name string, f func()) {
	t.Helper()
	defer func() {
		if r := recover(); r == nil {
			t.Fatalf("%s: expected panic", name)
		}
	}()
	f()
}

// Test 1: one row, the worked example.
func TestSCE_OneRow(t *testing.T) {
	x := logitsVar([]float32{2, 1, 0.1}, 1, 3)
	loss := SoftmaxCrossEntropy(x, []int{0})
	loss.Backward()

	checkClose(t, "loss", loss.Data.Data, []float32{0.4170})
	checkClose(t, "grad", x.Grad.Data, []float32{-0.3410, 0.2424, 0.0986})
}

// Test 2: all scores equal, so the model is clueless: loss is ln(3).
func TestSCE_Uniform(t *testing.T) {
	x := logitsVar([]float32{0, 0, 0}, 1, 3)
	loss := SoftmaxCrossEntropy(x, []int{1})
	loss.Backward()

	checkClose(t, "loss", loss.Data.Data, []float32{1.0986})
	checkClose(t, "grad", x.Grad.Data, []float32{0.3333, -0.6667, 0.3333})
}

// Test 3: two rows, the loss is the average and the gradients are halved.
func TestSCE_TwoRowsAverage(t *testing.T) {
	x := logitsVar([]float32{2, 1, 0.1, 0, 0, 0}, 2, 3)
	loss := SoftmaxCrossEntropy(x, []int{0, 1})
	loss.Backward()

	checkClose(t, "loss", loss.Data.Data, []float32{0.7578})
	checkClose(t, "grad", x.Grad.Data, []float32{
		-0.1705, 0.1212, 0.0493,
		0.1667, -0.3333, 0.1667,
	})
}

// Test 4: huge scores must not overflow into NaN.
func TestSCE_LargeLogitsNoNaN(t *testing.T) {
	x := logitsVar([]float32{1000, 0, 0}, 1, 3)
	loss := SoftmaxCrossEntropy(x, []int{0})
	loss.Backward()

	if math.IsNaN(float64(loss.Data.Data[0])) || !near(loss.Data.Data[0], 0) {
		t.Fatalf("loss = %v, want about 0", loss.Data.Data[0])
	}
	for _, g := range x.Grad.Data {
		if math.IsNaN(float64(g)) {
			t.Fatalf("grad has NaN: %v", x.Grad.Data)
		}
	}
}

// Test 5: every gradient row adds up to 0 (probabilities sum to 1, minus the one-hot 1).
func TestSCE_GradRowsSumToZero(t *testing.T) {
	x := logitsVar([]float32{0.5, -1, 2, 0.3, 1, 1, -2, 0}, 2, 4)
	SoftmaxCrossEntropy(x, []int{2, 0}).Backward()

	for i := 0; i < 2; i++ {
		var sum float32
		for j := 0; j < 4; j++ {
			sum += x.Grad.Data[i*4+j]
		}
		if !near(sum, 0) {
			t.Fatalf("row %d gradient sums to %v, want 0", i, sum)
		}
	}
}

// Test 6: gradient travels through a matmul back to the weights (catches a missing prev).
func TestSCE_GradientReachesWeights(t *testing.T) {
	x := NewVar(tensor.NewTensor([]float32{1, 2}, 1, 2))
	w := NewVar(tensor.NewTensor([]float32{1, 0, 0, 0, 1, 0}, 2, 3))
	// logits = x @ w = [1, 2, 0]

	loss := SoftmaxCrossEntropy(MatmulVar(x, w), []int{1})
	loss.Backward()

	checkClose(t, "loss", loss.Data.Data, []float32{0.4076})
	checkClose(t, "w.Grad", w.Grad.Data, []float32{
		0.2447, -0.3348, 0.0900,
		0.4895, -0.6695, 0.1801,
	})
}

// Test 7: compare with a numerical gradient (nudge each score by +-h).
func TestSCE_NumericalGradient(t *testing.T) {
	base := []float32{2, 1, 0.1}
	label := []int{0}

	x := logitsVar(append([]float32(nil), base...), 1, 3)
	SoftmaxCrossEntropy(x, label).Backward()

	h := float32(1e-2)
	for j := range base {
		plus := append([]float32(nil), base...)
		minus := append([]float32(nil), base...)
		plus[j] += h
		minus[j] -= h

		fp := SoftmaxCrossEntropy(logitsVar(plus, 1, 3), label).Data.Data[0]
		fm := SoftmaxCrossEntropy(logitsVar(minus, 1, 3), label).Data.Data[0]
		numerical := (fp - fm) / (2 * h)

		if math.Abs(float64(numerical-x.Grad.Data[j])) > 1e-3 {
			t.Fatalf("score %d: autograd %v vs numerical %v", j, x.Grad.Data[j], numerical)
		}
	}
}

// Test 8: bad inputs must panic.
func TestSCE_Panics(t *testing.T) {
	x := logitsVar([]float32{1, 2, 3, 4, 5, 6}, 2, 3)

	expectPanic(t, "label too big", func() { SoftmaxCrossEntropy(x, []int{0, 3}) })
	expectPanic(t, "negative label", func() { SoftmaxCrossEntropy(x, []int{-1, 0}) })
	expectPanic(t, "wrong label count", func() { SoftmaxCrossEntropy(x, []int{0}) })
	expectPanic(t, "1D logits", func() {
		SoftmaxCrossEntropy(NewVar(tensor.NewTensor([]float32{1, 2, 3}, 3)), []int{0})
	})
}
