package main

import (
	"fmt"
	"log"

	"goForge/data"
)

func main() {
	images, err := data.LoadImages("data/mnist/train-images.idx3-ubyte")
	if err != nil {
		log.Fatal(err)
	}
	labels, err := data.LoadLabels("data/mnist/train-labels.idx1-ubyte")
	if err != nil {
		log.Fatal(err)
	}
	if images.Count != len(labels) {
		log.Fatalf("%d images but %d labels", images.Count, len(labels))
	}

	fmt.Println("images:", images.Count, "size:", images.Rows, "x", images.Cols)
	fmt.Println("first labels:", labels[:5])
	images.Print(0)
}
