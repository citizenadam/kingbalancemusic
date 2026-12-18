package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

type gpuStore struct {
	mu  sync.RWMutex
	gpu GPUStatus
}

func (g *gpuStore) set(v GPUStatus) {
	g.mu.Lock()
	g.gpu = v
	g.mu.Unlock()
}

func (g *gpuStore) get() GPUStatus {
	g.mu.RLock()
	defer g.mu.RUnlock()
	return g.gpu
}

func sampleGPU(g *gpuStore) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "nvidia-smi",
		"--query-gpu=name,utilization.gpu,memory.used,memory.total",
		"--format=csv,noheader,nounits").Output()
	if err != nil {
		prev := g.get()
		prev.OK = false
		g.set(prev)
		return
	}
	line := strings.TrimSpace(strings.Split(string(out), "\n")[0])
	parts := strings.Split(line, ",")
	if len(parts) < 4 {
		return
	}
	util, _ := strconv.Atoi(strings.TrimSpace(parts[1]))
	used, _ := strconv.Atoi(strings.TrimSpace(parts[2]))
	total, _ := strconv.Atoi(strings.TrimSpace(parts[3]))
	g.set(GPUStatus{
		OK:         true,
		Name:       strings.TrimSpace(parts[0]),
		UtilPct:    util,
		MemUsedMB:  used,
		MemTotalMB: total,
	})
}

type server struct {
	manager    *Manager
	gpu        *gpuStore
	modelDir   string
	pythonPath string
	probePath  string
	frontend   http.Handler
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, ErrorResponse{Error: msg})
}

func decodeJSON(r *http.Request, dst any) error {
	defer r.Body.Close()
	dec := json.NewDecoder(http.MaxBytesReader(nil, r.Body, 1<<20))
	if err := dec.Decode(dst); err != nil {
		return err
	}
	return nil
}

// runtimeFromProbe runs py/probe.py, which reports capabilities without importing torch.
func (s *server) runtimeFromProbe() (RuntimeCaps, []BackendWarning) {
	caps := RuntimeCaps{SupportedSamplers: []string{"euler", "ab3", "midpoint"}, DefaultShift: 1, DefaultCFGScale: 1}
	if _, err := os.Stat(s.probePath); err != nil {
		return caps, []BackendWarning{{
			ID:     "probe:missing",
			Level:  "warning",
			Title:  "Runtime probe missing",
			Detail: "py/probe.py was not found next to the server, so backend fallbacks cannot be reported.",
		}}
	}
	if _, err := os.Stat(s.pythonPath); err != nil {
		return caps, []BackendWarning{{
			ID:     "probe:python",
			Level:  "warning",
			Title:  "Python interpreter missing",
			Detail: "The configured interpreter " + s.pythonPath + " does not exist; generation cannot start.",
		}}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, s.pythonPath, s.probePath, s.modelDir)
	raw, err := cmd.Output()
	if err != nil {
		return caps, []BackendWarning{{
			ID:     "probe:failed",
			Level:  "warning",
			Title:  "Runtime probe failed",
			Detail: "py/probe.py exited with an error: " + err.Error(),
		}}
	}
	var parsed struct {
		CausalConv1d             bool             `json:"causal_conv1d"`
		FlashAttn                bool             `json:"flash_attn"`
		Triton                   bool             `json:"triton"`
		DefaultShift             float64          `json:"default_shift"`
		DefaultCFGScale          float64          `json:"default_cfg_scale"`
		SupportedSamplers        []string         `json:"supported_samplers"`
		GuidanceSupported        bool             `json:"guidance_supported"`
		NegativeCaptionSupported bool             `json:"negative_caption_supported"`
		ReferenceAudioSupported  bool             `json:"reference_audio_supported"`
		Diagnostics              []BackendWarning `json:"diagnostics"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return caps, []BackendWarning{{
			ID:     "probe:parse",
			Level:  "warning",
			Title:  "Runtime probe output unreadable",
			Detail: err.Error(),
		}}
	}
	caps = RuntimeCaps{
		CausalConv1d:             parsed.CausalConv1d,
		FlashAttn:                parsed.FlashAttn,
		Triton:                   parsed.Triton,
		DefaultShift:             parsed.DefaultShift,
		DefaultCFGScale:          parsed.DefaultCFGScale,
		SupportedSamplers:        parsed.SupportedSamplers,
		GuidanceSupported:        parsed.GuidanceSupported,
		NegativeCaptionSupported: parsed.NegativeCaptionSupported,
		ReferenceAudioSupported:  parsed.ReferenceAudioSupported,
	}
	if len(parsed.Diagnostics) == 0 {
		parsed.Diagnostics = []BackendWarning{}
	}
	return caps, parsed.Diagnostics
}

func (s *server) handleStatus(w http.ResponseWriter, r *http.Request) {
	busy, activeID, queueDepth := s.manager.StateSnapshot()
	pythonOK := false
	if st, err := os.Stat(s.pythonPath); err == nil && !st.IsDir() {
		pythonOK = true
	}
	caps, warnings := s.runtimeFromProbe()
	writeJSON(w, http.StatusOK, Status{
		ModelReady:   s.manager.ModelReady(s.modelDir),
		ModelDir:     s.modelDir,
		PythonPath:   s.pythonPath,
		PythonOK:     pythonOK,
		GPU:          s.gpu.get(),
		Busy:         busy,
		ActiveJobID:  activeID,
		QueueDepth:   queueDepth,
		Concurrency:  1,
		GPUPaused:    s.manager.GPUPaused(),
		Models:       s.manager.Models(),
		DefaultModel: s.manager.DefaultModelID(),
		Defaults:     s.manager.Defaults(),
		Warnings:     warnings,
		Runtime:      caps,
	})
}

func (s *server) handleDiagnostics(w http.ResponseWriter, r *http.Request) {
	caps, warnings := s.runtimeFromProbe()
	writeJSON(w, http.StatusOK, struct {
		Runtime  RuntimeCaps      `json:"runtime"`
		Warnings []BackendWarning `json:"warnings"`
	}{Runtime: caps, Warnings: warnings})
}

func (s *server) handleJobs(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, JobsResponse{Jobs: s.manager.ListJobs()})
	case http.MethodPost:
		var req GenerateRequest
		if err := decodeJSON(r, &req); err != nil {
			writeErr(w, http.StatusBadRequest, "invalid JSON body: "+err.Error())
			return
		}
		job, err := s.manager.CreateJob(req)
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusCreated, job)
	default:
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
	}
}

func (s *server) handleQueue(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, s.manager.Queue())
}

func (s *server) handleJob(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	detail, ok := s.manager.GetJob(r.PathValue("id"))
	if !ok {
		writeErr(w, http.StatusNotFound, "job not found")
		return
	}
	writeJSON(w, http.StatusOK, detail)
}

func (s *server) handleDeleteJob(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodDelete {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	id := r.PathValue("id")
	if err := s.manager.DeleteJob(id); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"deleted": id})
}

func (s *server) handleGPU(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req struct {
		Paused       bool `json:"paused"`
		CancelActive bool `json:"cancelActive"`
	}
	if err := decodeJSON(r, &req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON body: "+err.Error())
		return
	}
	if !req.Paused {
		s.manager.ResumeGPU()
		writeJSON(w, http.StatusOK, map[string]any{"paused": false})
		return
	}
	activeID, err := s.manager.PauseGPU(req.CancelActive)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"paused": true, "activeJobId": activeID})
}

func (s *server) handleCancel(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	id := r.PathValue("id")
	if err := s.manager.CancelJob(id); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	if detail, ok := s.manager.GetJob(id); ok {
		writeJSON(w, http.StatusOK, detail)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func (s *server) handleRerender(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req RerenderRequest
	if r.ContentLength != 0 {
		if err := decodeJSON(r, &req); err != nil && !errors.Is(err, os.ErrClosed) {
			writeErr(w, http.StatusBadRequest, "invalid JSON body: "+err.Error())
			return
		}
	}
	job, err := s.manager.RerenderJob(r.PathValue("id"), req)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, job)
}

func (s *server) handlePlanCreate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req PlanRequest
	if err := decodeJSON(r, &req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON body: "+err.Error())
		return
	}
	job, err := s.manager.PlanJob(req)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, job)
}

func (s *server) handlePlanGet(w http.ResponseWriter, r *http.Request) {
	plan, ok := s.manager.PlanResult(r.PathValue("id"))
	if !ok {
		writeErr(w, http.StatusNotFound, "job has no plan")
		return
	}
	writeJSON(w, http.StatusOK, plan)
}

func (s *server) handlePlanRender(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req RenderPlanRequest
	if err := decodeJSON(r, &req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON body: "+err.Error())
		return
	}
	job, err := s.manager.RenderPlanJob(req)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusCreated, job)
}

func (s *server) handleAudio(w http.ResponseWriter, r *http.Request) {
	path, ok := s.manager.SongPath(r.PathValue("id"))
	if !ok {
		writeErr(w, http.StatusNotFound, "audio not ready")
		return
	}
	f, err := os.Open(path)
	if err != nil {
		writeErr(w, http.StatusNotFound, "audio not found")
		return
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "stat audio failed")
		return
	}
	w.Header().Set("Content-Type", "audio/wav")
	w.Header().Set("Cache-Control", "no-store")
	http.ServeContent(w, r, "song.wav", st.ModTime(), f)
}

func (s *server) handleWaveform(w http.ResponseWriter, r *http.Request) {
	path, ok := s.manager.SongPath(r.PathValue("id"))
	if !ok {
		writeErr(w, http.StatusNotFound, "audio not ready")
		return
	}
	buckets := 600
	if q := r.URL.Query().Get("buckets"); q != "" {
		v, err := strconv.Atoi(q)
		if err != nil {
			writeErr(w, http.StatusBadRequest, "buckets must be an integer")
			return
		}
		buckets = v
	}
	wf, err := waveformFromWAV(path, buckets)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "waveform failed: "+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, wf)
}

func (s *server) handleMarkers(w http.ResponseWriter, r *http.Request) {
	path, ok := s.manager.SongPath(r.PathValue("id"))
	if !ok {
		writeErr(w, http.StatusNotFound, "audio not ready")
		return
	}
	marks, err := clipMarkers(path)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "marker scan failed: "+err.Error())
		return
	}
	writeJSON(w, http.StatusOK, marks)
}

func (s *server) handleLog(w http.ResponseWriter, r *http.Request) {
	path, ok := s.manager.LogPath(r.PathValue("id"))
	if !ok {
		writeErr(w, http.StatusNotFound, "job not found")
		return
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		writeErr(w, http.StatusNotFound, "log not found")
		return
	}
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	_, _ = w.Write(raw)
}

func (s *server) handlePresets(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, PresetsResponse{Presets: s.manager.ListPresets()})
	case http.MethodPost:
		var req PresetRequest
		if err := decodeJSON(r, &req); err != nil {
			writeErr(w, http.StatusBadRequest, "invalid JSON body: "+err.Error())
			return
		}
		list, err := s.manager.SavePreset(req)
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, PresetsResponse{Presets: list})
	default:
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
	}
}

func (s *server) handleModelDownload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	id := r.PathValue("id")
	if err := s.manager.StartDownload(id); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusAccepted, map[string]any{"model": id, "state": DownloadRunning})
}

func (s *server) handleModelDownloadCancel(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	id := r.PathValue("id")
	if err := s.manager.CancelDownload(id); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"model": id, "state": DownloadCancelled})
}

func main() {
	addr := flag.String("addr", "127.0.0.1:8434", "HTTP listen address (the port is advanced to the next open one if taken)")
	modelsDir := flag.String("models", "./models/king-balance-preview,./models/king-diverse-preview", "comma-separated model directories (first is the default)")
	runsDir := flag.String("runs", "./runs", "runs/output directory")
	pythonPath := flag.String("python", "./.venv/bin/python", "python interpreter with acemusic installed")
	devices := flag.String("devices", "cuda:0", "CUDA devices passed to the inference bridge")
	flag.Parse()

	cwd, err := os.Getwd()
	if err != nil {
		log.Fatalf("getwd: %v", err)
	}
	absModels := make([]string, 0, 2)
	for _, dir := range strings.Split(*modelsDir, ",") {
		dir = strings.TrimSpace(dir)
		if dir == "" {
			continue
		}
		abs, err := filepath.Abs(dir)
		if err != nil {
			log.Fatalf("models path: %v", err)
		}
		absModels = append(absModels, abs)
	}
	if len(absModels) == 0 {
		log.Fatal("at least one model directory is required")
	}
	absRuns, _ := filepath.Abs(*runsDir)
	absPython, _ := filepath.Abs(*pythonPath)

	mgr := NewManager(absRuns, absModels, absPython, *devices, cwd)
	if err := mgr.Start(); err != nil {
		log.Fatalf("manager start: %v", err)
	}

	gs := &gpuStore{}
	sampleGPU(gs)
	go func() {
		t := time.NewTicker(2 * time.Second)
		defer t.Stop()
		for range t.C {
			sampleGPU(gs)
		}
	}()

	front, err := frontendHandler()
	if err != nil {
		log.Fatalf("frontend: %v", err)
	}
	s := &server{
		manager:    mgr,
		gpu:        gs,
		modelDir:   absModels[0],
		pythonPath: absPython,
		probePath:  filepath.Join(cwd, "py", "probe.py"),
		frontend:   front,
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/status", s.handleStatus)
	mux.HandleFunc("GET /api/diagnostics", s.handleDiagnostics)
	mux.HandleFunc("GET /api/queue", s.handleQueue)
	mux.HandleFunc("POST /api/gpu", s.handleGPU)
	mux.HandleFunc("GET /api/jobs", s.handleJobs)
	mux.HandleFunc("POST /api/jobs", s.handleJobs)
	mux.HandleFunc("GET /api/jobs/{id}", s.handleJob)
	mux.HandleFunc("DELETE /api/jobs/{id}", s.handleDeleteJob)
	mux.HandleFunc("POST /api/jobs/{id}/cancel", s.handleCancel)
	mux.HandleFunc("POST /api/jobs/{id}/rerender", s.handleRerender)
	mux.HandleFunc("GET /api/jobs/{id}/audio", s.handleAudio)
	mux.HandleFunc("GET /api/jobs/{id}/waveform", s.handleWaveform)
	mux.HandleFunc("GET /api/jobs/{id}/markers", s.handleMarkers)
	mux.HandleFunc("GET /api/jobs/{id}/log", s.handleLog)
	mux.HandleFunc("GET /api/jobs/{id}/plan", s.handlePlanGet)
	mux.HandleFunc("GET /api/jobs/{id}/export/{kind}", s.handleExport)
	mux.HandleFunc("POST /api/plan", s.handlePlanCreate)
	mux.HandleFunc("POST /api/plan/render", s.handlePlanRender)
	mux.HandleFunc("GET /api/presets", s.handlePresets)
	mux.HandleFunc("POST /api/presets", s.handlePresets)
	mux.HandleFunc("POST /api/models/{id}/download", s.handleModelDownload)
	mux.HandleFunc("POST /api/models/{id}/download/cancel", s.handleModelDownloadCancel)
	mux.Handle("/", front)

	srv := &http.Server{
		Addr:              *addr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()
	listenURL := *addr
	if strings.HasPrefix(listenURL, ":") {
		listenURL = "127.0.0.1" + listenURL
	}
	ln, listenURL, err := listenOpen(listenURL)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("king-balance studio listening on http://%s\n", listenURL)
	if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatal(err)
	}
}

// listenOpen binds addr, and when the port is already taken walks upward
// until it finds an open one, so two studios can run side by side.
func listenOpen(addr string) (net.Listener, string, error) {
	host, portStr, err := net.SplitHostPort(addr)
	if err != nil {
		return nil, "", err
	}
	port, err := strconv.Atoi(portStr)
	if err != nil {
		return nil, "", err
	}
	var lastErr error
	for p := port; p < port+50; p++ {
		candidate := net.JoinHostPort(host, strconv.Itoa(p))
		ln, err := net.Listen("tcp", candidate)
		if err == nil {
			if p != port {
				fmt.Printf("port %d is taken, using %d instead\n", port, p)
			}
			return ln, candidate, nil
		}
		lastErr = err
	}
	return nil, "", fmt.Errorf("no open port between %d and %d: %w", port, port+49, lastErr)
}
