package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
)

// exportKind describes one downloadable format. WAV is cut losslessly in Go; the
// compressed formats re-encode the mastered WAV with ffmpeg.
type exportKind struct {
	Name        string
	ContentType string
	FFmpegArgs  []string
}

var exportKinds = map[string]exportKind{
	"wav":  {Name: "wav", ContentType: "audio/wav"},
	"flac": {Name: "flac", ContentType: "audio/flac", FFmpegArgs: []string{"-c:a", "flac", "-sample_fmt", "s32"}},
	"mp3":  {Name: "mp3", ContentType: "audio/mpeg", FFmpegArgs: []string{"-c:a", "libmp3lame", "-b:a", "320k"}},
}

// parseRange accepts "start-end" in seconds (either side may be empty).
func parseRange(raw string, duration float64) (float64, float64, bool) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return 0, duration, false
	}
	startRaw, endRaw, ok := strings.Cut(raw, "-")
	if !ok {
		return 0, duration, false
	}
	start, end := 0.0, duration
	if startRaw != "" {
		v, err := strconv.ParseFloat(startRaw, 64)
		if err != nil || v < 0 {
			return 0, duration, false
		}
		start = v
	}
	if endRaw != "" {
		v, err := strconv.ParseFloat(endRaw, 64)
		if err != nil || v <= start {
			return 0, duration, false
		}
		end = v
	}
	if end > duration {
		end = duration
	}
	if start >= end {
		return 0, duration, false
	}
	return start, end, start > 0 || end < duration
}

// writeWAVRange streams frames in [start,end) seconds from src to dst unchanged.
func writeWAVRange(src, dst string, start, end float64) error {
	info, err := readWAVHeader(src)
	if err != nil {
		return err
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	frameSize := info.Bits / 8 * info.Channels
	duration := float64(info.Frames) / float64(info.SampleRate)
	if start < 0 || end > duration+1e-6 || start >= end {
		return errors.New("range outside audio")
	}
	first := int(start * float64(info.SampleRate))
	last := int(end * float64(info.SampleRate))
	if last > info.Frames {
		last = info.Frames
	}
	count := last - first
	if count <= 0 {
		return errors.New("empty range")
	}
	if _, err := in.Seek(info.DataOffset+int64(first*frameSize), 0); err != nil {
		return err
	}
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	defer out.Close()
	dataSize := count * frameSize
	head := make([]byte, 44)
	copy(head[0:4], "RIFF")
	binary.LittleEndian.PutUint32(head[4:8], uint32(36+dataSize))
	copy(head[8:12], "WAVE")
	copy(head[12:16], "fmt ")
	binary.LittleEndian.PutUint32(head[16:20], 16)
	binary.LittleEndian.PutUint16(head[20:22], 1)
	binary.LittleEndian.PutUint16(head[22:24], uint16(info.Channels))
	binary.LittleEndian.PutUint32(head[24:28], uint32(info.SampleRate))
	binary.LittleEndian.PutUint32(head[28:32], uint32(info.SampleRate*frameSize))
	binary.LittleEndian.PutUint16(head[32:34], uint16(frameSize))
	binary.LittleEndian.PutUint16(head[34:36], uint16(info.Bits))
	copy(head[36:40], "data")
	binary.LittleEndian.PutUint32(head[40:44], uint32(dataSize))
	if _, err := out.Write(head); err != nil {
		return err
	}
	_, err = io.CopyN(out, in, int64(dataSize))
	return err
}

// handleExport serves a song in wav/flac/mp3, optionally cut to ?range=start-end.
func (s *server) handleExport(w http.ResponseWriter, r *http.Request) {
	kindName := r.PathValue("kind")
	kind, ok := exportKinds[kindName]
	if !ok {
		writeErr(w, http.StatusNotFound, "unknown export format "+kindName)
		return
	}
	src, ok := s.manager.SongPath(r.PathValue("id"))
	if !ok {
		writeErr(w, http.StatusNotFound, "audio not ready")
		return
	}
	info, err := readWAVHeader(src)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "cannot read audio: "+err.Error())
		return
	}
	duration := float64(info.Frames) / float64(info.SampleRate)
	start, end, cut := parseRange(r.URL.Query().Get("range"), duration)
	if r.URL.Query().Get("range") != "" && !cut {
		writeErr(w, http.StatusBadRequest, "invalid range; expected start-end in seconds")
		return
	}
	base := filepath.Base(src)
	name := strings.TrimSuffix(base, ".wav")
	if cut {
		name = fmt.Sprintf("%s_%s-%s", name, trimSecs(start), trimSecs(end))
	}
	w.Header().Set("Content-Type", kind.ContentType)
	w.Header().Set("Cache-Control", "no-store")
	disposition := "attachment"
	if r.URL.Query().Get("inline") == "1" {
		disposition = "inline"
	}
	w.Header().Set("Content-Disposition", fmt.Sprintf("%s; filename=%q", disposition, name+"."+kind.Name))

	if kind.FFmpegArgs == nil && !cut {
		f, err := os.Open(src)
		if err != nil {
			writeErr(w, http.StatusNotFound, "audio not found")
			return
		}
		defer f.Close()
		st, _ := f.Stat()
		http.ServeContent(w, r, base, st.ModTime(), f)
		return
	}
	if kind.FFmpegArgs == nil {
		tmp, err := os.CreateTemp("", "kbs-export-*.wav")
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		defer os.Remove(tmp.Name())
		tmp.Close()
		if err := writeWAVRange(src, tmp.Name(), start, end); err != nil {
			writeErr(w, http.StatusInternalServerError, "range export failed: "+err.Error())
			return
		}
		f, err := os.Open(tmp.Name())
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		defer f.Close()
		st, _ := f.Stat()
		http.ServeContent(w, r, name+".wav", st.ModTime(), f)
		return
	}
	ffmpeg, err := exec.LookPath("ffmpeg")
	if err != nil {
		writeErr(w, http.StatusNotImplemented, "ffmpeg is not installed; only wav export is available")
		return
	}
	args := []string{"-hide_banner", "-loglevel", "error", "-ss", trimSecs(start), "-t", trimSecs(end - start), "-i", src, "-vn"}
	args = append(args, kind.FFmpegArgs...)
	args = append(args, "-f", map[string]string{"flac": "flac", "mp3": "mp3"}[kind.Name], "pipe:1")
	cmd := exec.Command(ffmpeg, args...)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	stderr := &strings.Builder{}
	cmd.Stderr = stderr
	if err := cmd.Start(); err != nil {
		writeErr(w, http.StatusInternalServerError, "ffmpeg failed to start: "+err.Error())
		return
	}
	_, copyErr := io.Copy(w, stdout)
	if err := cmd.Wait(); err != nil && copyErr == nil {
		// Headers are already sent; the truncated body is the only signal left.
		return
	}
}

func trimSecs(v float64) string {
	return strconv.FormatFloat(v, 'f', 3, 64)
}
