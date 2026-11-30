package data

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

const (
	imagesMagic = 2051 // first 4 bytes of an IDX images file
	labelsMagic = 2049 // first 4 bytes of an IDX labels file
)

// Images holds many pictures in one flat slice.
type Images struct {
	Pixels []float32 // Count*Rows*Cols values, each between 0 and 1
	Count  int
	Rows   int
	Cols   int
}

// readFile returns the raw bytes of a file, unzipping first if it is gzip-compressed.
func readFile(path string) ([]byte, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	// gzip files always start with the two bytes 0x1f 0x8b
	if len(raw) >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
		zr, err := gzip.NewReader(bytes.NewReader(raw))
		if err != nil {
			return nil, err
		}
		defer zr.Close()
		return io.ReadAll(zr)
	}
	return raw, nil
}

// LoadImages reads an IDX images file.
func LoadImages(path string) (*Images, error) {
	b, err := readFile(path)
	if err != nil {
		return nil, err
	}
	if len(b) < 16 {
		return nil, fmt.Errorf("%s: too short to be an images file", path)
	}

	magic := binary.BigEndian.Uint32(b[0:4])
	if magic != imagesMagic {
		return nil, fmt.Errorf("%s: magic number %d, want %d (wrong file?)", path, magic, imagesMagic)
	}
	count := int(binary.BigEndian.Uint32(b[4:8]))
	rows := int(binary.BigEndian.Uint32(b[8:12]))
	cols := int(binary.BigEndian.Uint32(b[12:16]))

	body := b[16:]
	if len(body) != count*rows*cols {
		return nil, fmt.Errorf("%s: header promises %d pixel bytes, file has %d",
			path, count*rows*cols, len(body))
	}

	pixels := make([]float32, len(body))
	for i, v := range body {
		pixels[i] = float32(v) / 255 // 0..255 becomes 0..1
	}
	return &Images{Pixels: pixels, Count: count, Rows: rows, Cols: cols}, nil
}

// LoadLabels reads an IDX labels file: one digit (0 to 9) per picture.
func LoadLabels(path string) ([]int, error) {
	b, err := readFile(path)
	if err != nil {
		return nil, err
	}
	if len(b) < 8 {
		return nil, fmt.Errorf("%s: too short to be a labels file", path)
	}

	magic := binary.BigEndian.Uint32(b[0:4])
	if magic != labelsMagic {
		return nil, fmt.Errorf("%s: magic number %d, want %d (wrong file?)", path, magic, labelsMagic)
	}
	count := int(binary.BigEndian.Uint32(b[4:8]))

	body := b[8:]
	if len(body) != count {
		return nil, fmt.Errorf("%s: header promises %d labels, file has %d", path, count, len(body))
	}

	labels := make([]int, count)
	for i, v := range body {
		labels[i] = int(v)
	}
	return labels, nil
}

// Print draws picture k as text, so you can see it in the terminal.
func (m *Images) Print(k int) {
	size := m.Rows * m.Cols
	img := m.Pixels[k*size : (k+1)*size]
	for r := 0; r < m.Rows; r++ {
		for c := 0; c < m.Cols; c++ {
			v := img[r*m.Cols+c]
			ch := '.'
			if v > 0.5 {
				ch = '#'
			} else if v > 0.2 {
				ch = '+'
			}
			fmt.Printf("%c%c", ch, ch) // twice, so the picture looks square
		}
		fmt.Println()
	}
}
