package main

import (
	"fmt"
	"log"
	"math/rand"
	"time"

	"goForge/autoGrad"
	"goForge/data"
	"goForge/nn"
	"goForge/optim"
	"goForge/tensor"
)

func main() {
	trainImgs, err := data.LoadImages("data/mnist/train-images.idx3-ubyte")
	if err != nil {
		log.Fatal(err)
	}
	trainLabels, err := data.LoadLabels("data/mnist/train-labels.idx1-ubyte")
	if err != nil {
		log.Fatal(err)
	}
	testImgs, err := data.LoadImages("data/mnist/t10k-images.idx3-ubyte")
	if err != nil {
		log.Fatal(err)
	}
	testLabels, err := data.LoadLabels("data/mnist/t10k-labels.idx1-ubyte")
	if err != nil {
		log.Fatal(err)
	}

	const (
		pixels    = 28 * 28
		batchSize = 64
		epochs    = 10 // raise to 10 once this works
	)

	rng := rand.New(rand.NewSource(42))
	model := nn.NewMLP(pixels, 128, 10, rng)
	opt := optim.NewSgd(model.Params(), 0.1)

	for epoch := 1; epoch <= epochs; epoch++ {
		start := time.Now()
		order := rng.Perm(trainImgs.Count) // a random order of 0..59999

		var lossSum float32
		steps := 0
		for s := 0; s+batchSize <= len(order); s += batchSize {
			idx := order[s : s+batchSize]

			x := autoGrad.NewVar(tensor.NewTensor(trainImgs.Batch(idx), batchSize, pixels))
			y := data.PickLabels(trainLabels, idx)

			logits := model.Forward(x)
			loss := autoGrad.SoftmaxCrossEntropy(logits, y)

			opt.ZeroGrad()
			loss.Backward()
			opt.Step()

			lossSum += loss.Data.Data[0]
			steps++
			if epoch == 1 && steps == 1 {
				fmt.Println("first step loss:", loss.Data.Data[0], "(expect about 2.3)")
			}
		}

		fmt.Printf("epoch %d  avg loss %.4f  test accuracy %.4f  time %v\n",
			epoch, lossSum/float32(steps), evaluate(model, testImgs, testLabels), time.Since(start).Round(time.Second))
	}
}

// evaluate measures accuracy on pictures the model never trained on, in chunks.
func evaluate(model *nn.MLP, imgs *data.Images, labels []int) float32 {
	const chunk = 500
	var correct float32
	for s := 0; s+chunk <= imgs.Count; s += chunk {
		idx := make([]int, chunk)
		for i := range idx {
			idx[i] = s + i
		}
		x := autoGrad.NewVar(tensor.NewTensor(imgs.Batch(idx), chunk, imgs.Rows*imgs.Cols))
		acc := nn.Accuracy(model.Forward(x), data.PickLabels(labels, idx))
		correct += acc * chunk
	}
	return correct / float32(imgs.Count)
}
