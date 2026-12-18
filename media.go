package main

import (
	"bufio"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"os"
)

func newLineScanner(r io.Reader) *bufio.Scanner {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	return sc
}

type wavInfo struct {
	SampleRate int
	Channels   int
	Bits       int
	Frames     int
	DataOffset int64
	DataSize   int
	Data       []byte
}

// parseWAVChunks walks RIFF chunks from a reader, capturing fmt and the data chunk
// location (without copying its payload).
func parseWAVChunks(r io.Reader) (*wavInfo, error) {
	head := make([]byte, 12)
	if _, err := io.ReadFull(r, head); err != nil {
		return nil, err
	}
	if string(head[0:4]) != "RIFF" || string(head[8:12]) != "WAVE" {
		return nil, errors.New("not a RIFF/WAVE file")
	}
	info := &wavInfo{}
	var haveFmt, haveData bool
	offset := int64(12)
	chunkHead := make([]byte, 8)
	for !(haveFmt && haveData) {
		if _, err := io.ReadFull(r, chunkHead); err != nil {
			break
		}
		id := string(chunkHead[0:4])
		size := int(binary.LittleEndian.Uint32(chunkHead[4:8]))
		bodyStart := offset + 8
		consumed := false
		switch id {
		case "fmt ":
			b := make([]byte, size)
			if _, err := io.ReadFull(r, b); err != nil {
				return nil, err
			}
			consumed = true
			if size < 16 {
				return nil, errors.New("short fmt chunk")
			}
			format := int(binary.LittleEndian.Uint16(b[0:2]))
			if format != 1 && format != 3 {
				return nil, errors.New("unsupported WAV encoding")
			}
			info.Channels = int(binary.LittleEndian.Uint16(b[2:4]))
			info.SampleRate = int(binary.LittleEndian.Uint32(b[4:8]))
			info.Bits = int(binary.LittleEndian.Uint16(b[14:16]))
			haveFmt = true
		case "data":
			info.DataOffset = bodyStart
			info.DataSize = size
			haveData = true
			consumed = true
		}
		if !consumed {
			if _, err := io.CopyN(io.Discard, r, int64(size)); err != nil {
				return nil, err
			}
		}
		if size%2 == 1 && !consumed {
			if _, err := io.CopyN(io.Discard, r, 1); err != nil {
				return nil, err
			}
		}
		offset = bodyStart + int64(size) + int64(size%2)
	}
	if !haveFmt || !haveData {
		return nil, errors.New("missing fmt or data chunk")
	}
	if info.Channels < 1 || info.Channels > 8 || info.SampleRate <= 0 {
		return nil, errors.New("invalid WAV format")
	}
	if info.Bits/8 <= 0 {
		return nil, errors.New("invalid WAV bit depth")
	}
	info.Frames = info.DataSize / (info.Bits / 8 * info.Channels)
	return info, nil
}

// readWAVHeader parses only the header, leaving the file stream free.
func readWAVHeader(path string) (*wavInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return parseWAVChunks(f)
}

func sampleAt(data []byte, off, bits int, isFloat bool) float32 {
	if isFloat && bits == 32 {
		return math.Float32frombits(binary.LittleEndian.Uint32(data[off : off+4]))
	}
	switch bits {
	case 16:
		v := int16(binary.LittleEndian.Uint16(data[off : off+2]))
		return float32(v) / 32768.0
	case 24:
		b := data[off : off+3]
		v := int32(b[0]) | int32(b[1])<<8 | int32(b[2])<<16
		if v&0x800000 != 0 {
			v |= ^0xFFFFFF
		}
		return float32(v) / 8388608.0
	case 32:
		v := int32(binary.LittleEndian.Uint32(data[off : off+4]))
		return float32(v) / 2147483648.0
	}
	return 0
}

func waveformFromWAV(path string, buckets int) (*Waveform, error) {
	mins, maxs, rate, dur, err := minmaxPeaks(path, buckets)
	if err != nil {
		return nil, err
	}
	peaks := make([]float32, len(maxs))
	for i := range maxs {
		peaks[i] = float32(math.Max(float64(maxs[i]), math.Abs(float64(mins[i]))))
	}
	return &Waveform{SampleRate: rate, DurationSeconds: dur, Peaks: peaks}, nil
}

// minmaxPeaks returns per-bucket (min,max) for a dense waveform, computed in one
// streaming pass over the WAV so long songs never load entirely into memory.
func minmaxPeaks(path string, buckets int) ([]float32, []float32, int, float64, error) {
	info, err := readWAVHeader(path)
	if err != nil {
		return nil, nil, 0, 0, err
	}
	if buckets <= 0 {
		buckets = 600
	}
	if buckets > 4096 {
		buckets = 4096
	}
	mins := make([]float32, buckets)
	maxs := make([]float32, buckets)
	if info.Frames == 0 {
		return mins, maxs, info.SampleRate, 0, nil
	}
	bytesPerSample := info.Bits / 8
	frameSize := bytesPerSample * info.Channels
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, 0, 0, err
	}
	defer f.Close()
	if _, err := f.Seek(info.DataOffset, 0); err != nil {
		return nil, nil, 0, 0, err
	}
	reader := bufio.NewReaderSize(f, frameSize*8192)
	buf := make([]byte, frameSize*4096)
	frame := 0
	first := true
	for frame < info.Frames {
		n, _ := io.ReadFull(reader, buf)
		readable := n / frameSize
		for i := 0; i < readable && frame < info.Frames; i++ {
			base := i * frameSize
			var peak float32
			for c := 0; c < info.Channels; c++ {
				v := sampleAt(buf, base+c*bytesPerSample, info.Bits, false)
				if v < 0 {
					v = -v
				}
				if v > peak {
					peak = v
				}
			}
			b := frame * buckets / info.Frames
			if b >= buckets {
				b = buckets - 1
			}
			if first || peak > maxs[b] {
				maxs[b] = peak
			}
			if first || -peak < mins[b] {
				mins[b] = -peak
			}
			first = false
			frame++
		}
		if n == 0 {
			break
		}
	}
	return mins, maxs, info.SampleRate, float64(info.Frames) / float64(info.SampleRate), nil
}

// clipMarkers finds clipped runs (start seconds) and silent regions in one streaming pass.
func clipMarkers(path string) (*ClipMarkers, error) {
	info, err := readWAVHeader(path)
	if err != nil {
		return nil, err
	}
	out := &ClipMarkers{SampleRate: info.SampleRate, Clips: []float64{}, Silences: [][2]float64{}}
	if info.Frames == 0 {
		return out, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if _, err := f.Seek(info.DataOffset, 0); err != nil {
		return nil, err
	}
	const (
		clipThreshold  = 0.9985
		silentWindow   = 0.25
		silentPeak     = 0.002
		minSilenceSecs = 0.75
	)
	bytesPerSample := info.Bits / 8
	frameSize := bytesPerSample * info.Channels
	windowFrames := int(float64(info.SampleRate) * silentWindow)
	if windowFrames < 1 {
		windowFrames = 1
	}
	reader := bufio.NewReaderSize(f, frameSize*8192)
	buf := make([]byte, frameSize*4096)
	frame := 0
	inClip := false
	silentStart := -1
	windowPeak := float32(0)
	windowCount := 0
	secs := func(n int) float64 { return float64(n) / float64(info.SampleRate) }
	flushWindow := func(end int) {
		if windowPeak < silentPeak {
			if silentStart < 0 {
				silentStart = end - windowCount
			}
		} else if silentStart >= 0 {
			if secs(end-silentStart) >= minSilenceSecs {
				out.Silences = append(out.Silences, [2]float64{secs(silentStart), secs(end)})
			}
			silentStart = -1
		}
		windowPeak = 0
		windowCount = 0
	}
	for frame < info.Frames {
		n, _ := io.ReadFull(reader, buf)
		readable := n / frameSize
		for i := 0; i < readable && frame < info.Frames; i++ {
			base := i * frameSize
			var peak float32
			for c := 0; c < info.Channels; c++ {
				v := sampleAt(buf, base+c*bytesPerSample, info.Bits, false)
				if v < 0 {
					v = -v
				}
				if v > peak {
					peak = v
				}
			}
			if peak > windowPeak {
				windowPeak = peak
			}
			if peak >= clipThreshold {
				if !inClip {
					out.Clips = append(out.Clips, secs(frame))
					inClip = true
				}
			} else {
				inClip = false
			}
			windowCount++
			frame++
			if windowCount >= windowFrames {
				flushWindow(frame)
			}
		}
		if n == 0 {
			break
		}
	}
	if windowCount > 0 {
		flushWindow(frame)
	}
	if silentStart >= 0 && secs(frame-silentStart) >= minSilenceSecs {
		out.Silences = append(out.Silences, [2]float64{secs(silentStart), secs(frame)})
	}
	return out, nil
}
