package data

// Batch copies the pictures at the given positions into one new flat slice,
// ready to be wrapped as a [len(indices), Rows*Cols] tensor.
func (m *Images) Batch(indices []int) []float32 {
	size := m.Rows * m.Cols
	out := make([]float32, 0, len(indices)*size)
	for _, k := range indices {
		out = append(out, m.Pixels[k*size:(k+1)*size]...)
	}
	return out
}

// PickLabels returns the labels at the given positions, in the same order.
func PickLabels(labels []int, indices []int) []int {
	out := make([]int, len(indices))
	for i, k := range indices {
		out[i] = labels[k]
	}
	return out
}
