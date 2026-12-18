package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
)

// modelSource maps a model directory name to the Hugging Face repository it is
// downloaded from, plus the expected download size shown in the UI.
type modelSource struct {
	Repo   string
	SizeGB float64
}

var modelRegistry = map[string]modelSource{
	"king-balance-preview": {Repo: "longyu1315/king-balance-preview", SizeGB: 15},
	"king-diverse-preview": {Repo: "longyu1315/king-diverse-preview", SizeGB: 15},
}

const (
	DownloadIdle       = "idle"
	DownloadRunning    = "downloading"
	DownloadDone       = "done"
	DownloadError      = "error"
	DownloadCancelled  = "cancelled"
	downloadDiskMargin = 1 << 30 // keep 1 GiB free beyond the expected size
)

type downloadState struct {
	State   string
	Message string
	Cancel  context.CancelFunc
}

// downloadInfo reports the live download state for one model id.
func (m *Manager) downloadInfo(id string) (downloadState, modelSource, int64) {
	src, registered := modelRegistry[id]
	if !registered {
		return downloadState{State: DownloadIdle}, modelSource{}, 0
	}
	m.mu.Lock()
	d := m.downloads[id]
	if d == nil {
		d = &downloadState{State: DownloadIdle}
	}
	state := *d
	m.mu.Unlock()
	var size int64
	if dir, ok := m.ModelPath(id); ok {
		size = dirSize(dir)
	}
	return state, src, size
}

// dirSize sums the regular files under dir; a missing dir is zero bytes.
func dirSize(dir string) int64 {
	var total int64
	_ = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if info, err := d.Info(); err == nil && info.Mode().IsRegular() {
			total += info.Size()
		}
		return nil
	})
	return total
}

// freeBytes is the space available to unprivileged users on the filesystem at path.
func freeBytes(path string) (uint64, error) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil {
		return 0, err
	}
	return st.Bavail * uint64(st.Bsize), nil
}

func humanGB(n int64) string {
	return fmt.Sprintf("%.1f GB", float64(n)/(1<<30))
}

// StartDownload launches `hf download` for one model in the background. It
// refuses when the model is already installed, another download is running, or
// the disk lacks room for the expected weights.
func (m *Manager) StartDownload(id string) error {
	dir, ok := m.ModelPath(id)
	if !ok {
		return fmt.Errorf("unknown model %q", id)
	}
	src, registered := modelRegistry[id]
	if !registered {
		return fmt.Errorf("model %q has no download source; start the studio with -models pointing at a known model directory", id)
	}
	if m.ModelReady(dir) {
		return fmt.Errorf("model %q is already installed", id)
	}
	m.mu.Lock()
	if d, ok := m.downloads[id]; ok && d.State == DownloadRunning {
		m.mu.Unlock()
		return fmt.Errorf("model %q is already downloading", id)
	}
	m.mu.Unlock()

	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create model directory: %w", err)
	}
	free, err := freeBytes(dir)
	if err != nil {
		return fmt.Errorf("check disk space: %w", err)
	}
	need := uint64(src.SizeGB*(1<<30)) + downloadDiskMargin
	if free < need {
		return fmt.Errorf(
			"not enough disk space: %s free, about %s needed for %q (%s)",
			humanGB(int64(free)), humanGB(int64(need)), id, src.Repo,
		)
	}

	ctx, cancel := context.WithCancel(context.Background())
	m.mu.Lock()
	if m.downloads == nil {
		m.downloads = map[string]*downloadState{}
	}
	m.downloads[id] = &downloadState{State: DownloadRunning, Message: "downloading " + src.Repo, Cancel: cancel}
	m.mu.Unlock()

	go m.runDownload(ctx, id, dir, src)
	return nil
}

func (m *Manager) runDownload(ctx context.Context, id, dir string, src modelSource) {
	python := fmt.Sprintf(
		"from huggingface_hub import snapshot_download; snapshot_download(repo_id=%q, local_dir=%q)",
		src.Repo, dir,
	)
	cmd := exec.CommandContext(ctx, m.python, "-c", python)
	cmd.Dir = m.cwd
	cmd.Env = append(os.Environ(), "HF_HUB_DISABLE_PROGRESS_BARS=1")
	out, err := cmd.CombinedOutput()

	m.mu.Lock()
	defer m.mu.Unlock()
	d := m.downloads[id]
	if d == nil {
		return
	}
	d.Cancel = nil
	switch {
	case ctx.Err() == context.Canceled:
		d.State = DownloadCancelled
		d.Message = "download cancelled"
	case err != nil:
		d.State = DownloadError
		msg := strings.TrimSpace(tailLines(string(out), 3))
		if msg == "" {
			msg = err.Error()
		}
		d.Message = "download failed: " + msg
	case !m.ModelReady(dir):
		d.State = DownloadError
		d.Message = "download finished but the model files are incomplete"
	default:
		d.State = DownloadDone
		d.Message = "model installed"
	}
}

// CancelDownload stops a running download, keeping the partial files so a
// later attempt resumes instead of starting over.
func (m *Manager) CancelDownload(id string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	d, ok := m.downloads[id]
	if !ok || d.State != DownloadRunning || d.Cancel == nil {
		return fmt.Errorf("model %q is not downloading", id)
	}
	d.Cancel()
	d.Message = "cancelling"
	return nil
}

// tailLines keeps the last n non-empty lines of s.
func tailLines(s string, n int) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}
