package main

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func writeTestWAV(t *testing.T, path string, frames int, channels int, bits int) {
	t.Helper()
	bytesPerSample := bits / 8
	dataSize := frames * channels * bytesPerSample
	buf := make([]byte, 44+dataSize)
	copy(buf[0:4], "RIFF")
	binary.LittleEndian.PutUint32(buf[4:8], uint32(36+dataSize))
	copy(buf[8:12], "WAVE")
	copy(buf[12:16], "fmt ")
	binary.LittleEndian.PutUint32(buf[16:20], 16)
	binary.LittleEndian.PutUint16(buf[20:22], 1)
	binary.LittleEndian.PutUint16(buf[22:24], uint16(channels))
	binary.LittleEndian.PutUint32(buf[24:28], 48000)
	binary.LittleEndian.PutUint32(buf[28:32], uint32(48000*channels*bytesPerSample))
	binary.LittleEndian.PutUint16(buf[32:34], uint16(channels*bytesPerSample))
	binary.LittleEndian.PutUint16(buf[34:36], uint16(bits))
	copy(buf[36:40], "data")
	binary.LittleEndian.PutUint32(buf[40:44], uint32(dataSize))
	off := 44
	for f := range frames {
		amp := math.Sin(float64(f) * 0.05)
		for range channels {
			if bits == 24 {
				v := int32(amp * 0.5 * 8388607)
				u := uint32(v) & 0xFFFFFF
				buf[off] = byte(u)
				buf[off+1] = byte(u >> 8)
				buf[off+2] = byte(u >> 16)
			}
			off += bytesPerSample
		}
	}
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatalf("write wav: %v", err)
	}
}

func TestWaveform24BitStereo(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "song.wav")
	writeTestWAV(t, path, 4800, 2, 24)
	wf, err := waveformFromWAV(path, 100)
	if err != nil {
		t.Fatalf("waveform: %v", err)
	}
	if wf.SampleRate != 48000 {
		t.Fatalf("sample rate = %d", wf.SampleRate)
	}
	if got := wf.DurationSeconds; math.Abs(got-0.1) > 1e-6 {
		t.Fatalf("duration = %v, want 0.1", got)
	}
	if len(wf.Peaks) != 100 {
		t.Fatalf("peaks len = %d", len(wf.Peaks))
	}
	maxPeak := float32(0)
	for _, p := range wf.Peaks {
		if p > maxPeak {
			maxPeak = p
		}
		if p < 0 || p > 1 {
			t.Fatalf("peak out of range: %v", p)
		}
	}
	if maxPeak < 0.3 || maxPeak > 0.6 {
		t.Fatalf("max peak = %v, want ~0.5", maxPeak)
	}
}

func TestWaveformRejectsNonWAV(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bad.wav")
	if err := os.WriteFile(path, []byte("not a wav"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := waveformFromWAV(path, 10); err == nil {
		t.Fatal("expected error for non-WAV file")
	}
}

func TestValidSampler(t *testing.T) {
	if !validSampler("ab3") {
		t.Fatal("ab3 should be valid")
	}
	if validSampler("bogus") {
		t.Fatal("bogus should be invalid")
	}
}
