package data

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// idxHeader writes numbers as 4-byte big-endian integers, like a real IDX header.
func idxHeader(values ...uint32) []byte {
	buf := new(bytes.Buffer)
	binary.Write(buf, binary.BigEndian, values)
	return buf.Bytes()
}

func writeTemp(t *testing.T, name string, content []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, content, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func gzipBytes(t *testing.T, content []byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	if _, err := zw.Write(content); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// 2 pictures, each 2x2 pixels.
func fakeImages() []byte {
	return append(idxHeader(2051, 2, 2, 2), 0, 255, 255, 0, 51, 102, 153, 204)
}

func checkFakeImages(t *testing.T, path string) {
	t.Helper()
	img, err := LoadImages(path)
	if err != nil {
		t.Fatal(err)
	}
	if img.Count != 2 || img.Rows != 2 || img.Cols != 2 {
		t.Fatalf("got count=%d rows=%d cols=%d, want 2 2 2", img.Count, img.Rows, img.Cols)
	}
	want := []float32{0, 1, 1, 0, 0.2, 0.4, 0.6, 0.8}
	if len(img.Pixels) != len(want) {
		t.Fatalf("got %d pixels, want %d", len(img.Pixels), len(want))
	}
	for i := range want {
		if math.Abs(float64(img.Pixels[i]-want[i])) > 1e-6 {
			t.Fatalf("pixels = %v, want %v", img.Pixels, want)
		}
	}
}

func TestLoadImagesRaw(t *testing.T) {
	checkFakeImages(t, writeTemp(t, "images", fakeImages()))
}

func TestLoadImagesGzip(t *testing.T) {
	checkFakeImages(t, writeTemp(t, "images.gz", gzipBytes(t, fakeImages())))
}

func TestLoadImagesBadMagic(t *testing.T) {
	bad := append(idxHeader(1234, 2, 2, 2), 0, 255, 255, 0, 51, 102, 153, 204)
	if _, err := LoadImages(writeTemp(t, "bad", bad)); err == nil {
		t.Fatal("expected an error for a wrong magic number")
	}
}

func TestLoadImagesTruncated(t *testing.T) {
	short := append(idxHeader(2051, 2, 2, 2), 0, 255, 255, 0, 51) // 5 of 8 pixel bytes
	if _, err := LoadImages(writeTemp(t, "short", short)); err == nil {
		t.Fatal("expected an error for a truncated file")
	}
}

func TestLoadImagesMissingFile(t *testing.T) {
	if _, err := LoadImages("does/not/exist"); err == nil {
		t.Fatal("expected an error for a missing file")
	}
}

func TestLoadLabels(t *testing.T) {
	content := append(idxHeader(2049, 3), 5, 0, 9)
	labels, err := LoadLabels(writeTemp(t, "labels", content))
	if err != nil {
		t.Fatal(err)
	}
	want := []int{5, 0, 9}
	if len(labels) != len(want) {
		t.Fatalf("labels = %v, want %v", labels, want)
	}
	for i := range want {
		if labels[i] != want[i] {
			t.Fatalf("labels = %v, want %v", labels, want)
		}
	}
}

func TestLoadLabelsTruncated(t *testing.T) {
	content := append(idxHeader(2049, 3), 5, 0) // header says 3, file has 2
	if _, err := LoadLabels(writeTemp(t, "labels", content)); err == nil {
		t.Fatal("expected an error for a truncated labels file")
	}
}
