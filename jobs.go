package main

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	StateQueued    = "queued"
	StateRunning   = "running"
	StateComplete  = "complete"
	StateError     = "error"
	StateCancelled = "cancelled"

	StageQueued    = "queued"
	StageLoading   = "loading"
	StageSampling  = "sampling"
	StageRendering = "rendering"
	StageDone      = "done"

	PlanActionGenerate = "generate"
	PlanActionRender   = "render"
)

type Manager struct {
	mu           sync.Mutex
	jobs         map[string]*Job
	queue        []*Job
	active       *activeRun
	wake         chan struct{}
	runsDir      string
	presetPath   string
	modelDirs    []string
	defaultModel string
	python       string
	devices      string
	script       string
	cwd          string
	startOnce    sync.Once
	gpuPaused    bool
	downloads    map[string]*downloadState
}

type activeRun struct {
	job             *Job
	cmd             *exec.Cmd
	cancelRequested bool
	lastLines       []string
	logMu           sync.Mutex
}

func NewManager(runsDir string, modelDirs []string, python, devices, cwd string) *Manager {
	if len(modelDirs) == 0 {
		modelDirs = []string{"./models/king-balance-preview"}
	}
	script := filepath.Join(cwd, "py", "studio_generate.py")
	if _, err := os.Stat(script); err != nil {
		script = filepath.Join(modelDirs[0], "inference", "fast_generate.py")
	}
	return &Manager{
		jobs:         map[string]*Job{},
		wake:         make(chan struct{}, 1),
		runsDir:      runsDir,
		presetPath:   filepath.Join(runsDir, "presets.json"),
		modelDirs:    modelDirs,
		defaultModel: modelDirs[0],
		python:       python,
		devices:      devices,
		script:       script,
		cwd:          cwd,
		downloads:    map[string]*downloadState{},
	}
}

func (m *Manager) Start() error {
	if err := os.MkdirAll(filepath.Join(m.runsDir, "jobs"), 0o755); err != nil {
		return err
	}
	if err := m.loadExisting(); err != nil {
		return err
	}
	m.startOnce.Do(func() { go m.worker() })
	m.signal()
	return nil
}

func (m *Manager) signal() {
	select {
	case m.wake <- struct{}{}:
	default:
	}
}

func (m *Manager) jobDir(id string) string {
	return filepath.Join(m.runsDir, "jobs", id)
}

func (m *Manager) outputDir(id string) string {
	return filepath.Join(m.jobDir(id), "output")
}

func (m *Manager) logPath(id string) string {
	return filepath.Join(m.jobDir(id), "run.log")
}

// legacyJob mirrors job.json written by earlier server versions (snake_case tags)
// so restarted servers keep showing real metadata instead of zeroed fields.
type legacyJob struct {
	Caption          string     `json:"caption"`
	Lyrics           string     `json:"lyrics"`
	Seed             int64      `json:"seed"`
	DitSteps         int        `json:"dit_steps"`
	DitSampler       string     `json:"dit_sampler"`
	UsePlan          bool       `json:"use_plan"`
	UseABC           bool       `json:"use_abc"`
	MaxDuration      float64    `json:"max_duration"`
	MusicTemperature *float64   `json:"music_temperature"`
	RerenderOf       string     `json:"rerender_of"`
	CreatedAt        string     `json:"created_at"`
	StartedAt        string     `json:"started_at"`
	FinishedAt       string     `json:"finished_at"`
	Error            string     `json:"error"`
	DurationSeconds  float64    `json:"duration_seconds"`
	MusicTokens      int        `json:"music_tokens"`
	WavGain          float64    `json:"wav_gain"`
	LMSeconds        float64    `json:"lm_seconds"`
	DiTSeconds       float64    `json:"dit_seconds"`
	TotalSeconds     float64    `json:"total_seconds"`
	Condition        *Condition `json:"condition"`
}

func (j *Job) mergeLegacy(old legacyJob) {
	j.Caption = old.Caption
	j.Lyrics = old.Lyrics
	j.Seed = old.Seed
	j.DiTSeed = old.Seed
	j.DiTSteps = old.DitSteps
	j.DiTSampler = old.DitSampler
	j.UsePlan = old.UsePlan
	j.UseABC = old.UseABC
	j.MaxDuration = old.MaxDuration
	j.MusicTemperature = old.MusicTemperature
	j.RerenderOf = old.RerenderOf
	j.CreatedAt = old.CreatedAt
	j.StartedAt = old.StartedAt
	j.FinishedAt = old.FinishedAt
	j.Error = old.Error
	j.DurationSeconds = old.DurationSeconds
	j.MusicTokens = old.MusicTokens
	j.WavGain = old.WavGain
	j.LMSeconds = old.LMSeconds
	j.DiTSeconds = old.DiTSeconds
	j.TotalSeconds = old.TotalSeconds
	j.Condition = old.Condition
}

func (m *Manager) loadExisting() error {
	pattern := filepath.Join(m.runsDir, "jobs", "*", "job.json")
	paths, err := filepath.Glob(pattern)
	if err != nil {
		return err
	}
	for _, path := range paths {
		raw, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		var job Job
		if err := json.Unmarshal(raw, &job); err != nil || job.ID == "" {
			continue
		}
		// Earlier versions wrote snake_case fields; keep their metadata readable.
		var probe map[string]json.RawMessage
		if json.Unmarshal(raw, &probe) == nil {
			if _, legacy := probe["duration_seconds"]; legacy {
				var old legacyJob
				if json.Unmarshal(raw, &old) == nil {
					job.mergeLegacy(old)
				}
			}
		}
		if job.State == StateQueued || job.State == StateRunning {
			job.State = StateError
			job.Stage = StageDone
			job.StageIndex = 4
			job.Error = "interrupted by server restart"
			job.FinishedAt = time.Now().UTC().Format(time.RFC3339)
			_ = m.writeJobFile(&job)
		}
		if job.ModelPath == "" {
			job.ModelPath = m.defaultModel
		}
		m.refreshArtifacts(&job)
		m.jobs[job.ID] = &job
	}
	return nil
}

func (m *Manager) refreshArtifacts(job *Job) {
	out := m.outputDir(job.ID)
	job.HasAudio = fileExists(filepath.Join(out, "001", "song.wav"))
	job.HasTokens = fileExists(filepath.Join(out, "001", "stage1_tokens.json"))
	job.HasPlan = fileExists(filepath.Join(out, "plan.json"))
}

func fileExists(path string) bool {
	st, err := os.Stat(path)
	return err == nil && !st.IsDir() && st.Size() > 0
}

func (m *Manager) writeJobFile(job *Job) error {
	dir := m.jobDir(job.ID)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(job, "", "  ")
	if err != nil {
		return err
	}
	tmp := filepath.Join(dir, "job.json.tmp")
	if err := os.WriteFile(tmp, append(data, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, filepath.Join(dir, "job.json"))
}

func (m *Manager) persistLocked(job *Job) {
	_ = m.writeJobFile(job)
}

func copyRecipePtr(r *LMRecipe) *LMRecipe {
	if r == nil {
		return nil
	}
	v := *r
	return &v
}

func copySampling(s *SamplingRequest) *SamplingRequest {
	if s == nil {
		return nil
	}
	return &SamplingRequest{
		Plan:  copyRecipePtr(s.Plan),
		ABC:   copyRecipePtr(s.ABC),
		Music: copyRecipePtr(s.Music),
	}
}

func copyJob(j *Job) Job {
	c := *j
	if j.Condition != nil {
		cond := *j.Condition
		c.Condition = &cond
	}
	if j.Plan != nil {
		p := *j.Plan
		if j.Plan.BPM != nil {
			v := *j.Plan.BPM
			p.BPM = &v
		}
		c.Plan = &p
	}
	if j.Executed != nil {
		e := *j.Executed
		c.Executed = &e
	}
	if j.MusicTemperature != nil {
		v := *j.MusicTemperature
		c.MusicTemperature = &v
	}
	if j.DiTShift != nil {
		v := *j.DiTShift
		c.DiTShift = &v
	}
	if j.Guidance != nil {
		v := *j.Guidance
		c.Guidance = &v
	}
	if j.LoudnessTarget != nil {
		v := *j.LoudnessTarget
		c.LoudnessTarget = &v
	}
	if j.LUFS != nil {
		v := *j.LUFS
		c.LUFS = &v
	}
	c.Sampling = copySampling(j.Sampling)
	return c
}

func newJobID() string {
	b := make([]byte, 2)
	_, _ = rand.Read(b)
	return time.Now().UTC().Format("20060102-150405") + "-" + hex.EncodeToString(b)
}

func (m *Manager) ModelReady(dir string) bool {
	for _, rel := range []string{"lm/config.json", "dit/config.json", "decoder/config.json"} {
		if _, err := os.Stat(filepath.Join(dir, rel)); err != nil {
			return false
		}
	}
	return fileExists(m.script)
}

// ModelPath resolves a model id (directory name) to its configured directory.
func (m *Manager) ModelPath(id string) (string, bool) {
	if id == "" {
		return m.defaultModel, true
	}
	for _, dir := range m.modelDirs {
		if filepath.Base(dir) == id || dir == id {
			return dir, true
		}
	}
	return "", false
}

func (m *Manager) Models() []ModelInfo {
	list := make([]ModelInfo, 0, len(m.modelDirs))
	for _, dir := range m.modelDirs {
		id := filepath.Base(dir)
		info := ModelInfo{ID: id, Path: dir, Ready: m.ModelReady(dir)}
		state, src, size := m.downloadInfo(id)
		info.Repo = src.Repo
		info.ExpectedBytes = int64(src.SizeGB * (1 << 30))
		info.DownloadedBytes = size
		info.DownloadState = state.State
		info.DownloadMessage = state.Message
		list = append(list, info)
	}
	return list
}

func (m *Manager) DefaultModelID() string {
	return filepath.Base(m.defaultModel)
}

func defaultSampling() map[string]LMRecipe {
	return map[string]LMRecipe{
		"plan":  {Temperature: 1.0, TopK: 30, TopP: 0.9, Penalty: 1.0, Window: 0},
		"abc":   {Temperature: 0.7, TopK: 30, TopP: 0.9, Penalty: 1.005, Window: 100},
		"music": {Temperature: 1.0, TopK: 100, TopP: 0.95, Penalty: 1.2, Window: 50},
	}
}

func (m *Manager) Defaults() Defaults {
	return Defaults{
		Seed:           42,
		DiTSeed:        42,
		Sampling:       defaultSampling(),
		DiTSteps:       15,
		DiTSampler:     "ab3",
		MaxDuration:    340,
		MaxMusicTokens: 8500,
		Context:        10240,
		UsePlan:        true,
		UseABC:         false,
		LoudnessTarget: -16,
		DiTShift:       1.0,
		Model:          m.DefaultModelID(),
	}
}

func validSampler(s string) bool {
	switch s {
	case "ab3", "euler", "midpoint":
		return true
	}
	return false
}

var validOffload = map[string]bool{"": true, "auto": true, "resident": true, "low-vram": true}
var validPrecision = map[string]bool{"": true, "auto": true, "fp32": true, "fp16": true}
var validAttention = map[string]bool{"": true, "auto": true, "sdpa": true, "flash-attn": true}
var allowedKernelFlags = map[string]bool{"ACEMUSIC_COMPILE": true, "ACEMUSIC_LOW_VRAM": true}

func validateKernelFlags(raw string) (string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return "", nil
	}
	parts := strings.Split(raw, ",")
	out := make([]string, 0, len(parts))
	for _, part := range parts {
		name, value, ok := strings.Cut(strings.TrimSpace(part), "=")
		if !ok || !allowedKernelFlags[name] || (value != "0" && value != "1") {
			return "", fmt.Errorf("unsupported kernel flag %q (allowed: ACEMUSIC_COMPILE=0|1, ACEMUSIC_LOW_VRAM=0|1)", part)
		}
		out = append(out, name+"="+value)
	}
	return strings.Join(out, ","), nil
}

func validateRecipe(stage string, r *LMRecipe) error {
	if r == nil {
		return nil
	}
	check := func(name string, v, low, high float64) error {
		if v < low || v > high {
			return fmt.Errorf("sampling %s.%s must be between %g and %g", stage, name, low, high)
		}
		return nil
	}
	if err := check("temperature", r.Temperature, 0.05, 2.0); err != nil {
		return err
	}
	if err := check("top_k", float64(r.TopK), 1, 1000); err != nil {
		return err
	}
	if err := check("top_p", r.TopP, 0.01, 1.0); err != nil {
		return err
	}
	if err := check("penalty", r.Penalty, 1.0, 2.0); err != nil {
		return err
	}
	return check("window", float64(r.Window), 0, 100)
}

func validateSampling(s *SamplingRequest) error {
	if s == nil {
		return nil
	}
	for _, item := range []struct {
		name string
		r    *LMRecipe
	}{{"plan", s.Plan}, {"abc", s.ABC}, {"music", s.Music}} {
		if err := validateRecipe(item.name, item.r); err != nil {
			return err
		}
	}
	return nil
}

// samplingFor is folded into Defaults() and samplingArg().
func samplingArg(s *SamplingRequest) string {
	if s == nil {
		return ""
	}
	raw := map[string]LMRecipe{}
	for stage, r := range map[string]*LMRecipe{"plan": s.Plan, "abc": s.ABC, "music": s.Music} {
		if r != nil {
			raw[stage] = *r
		}
	}
	if len(raw) == 0 {
		return ""
	}
	data, _ := json.Marshal(raw)
	return string(data)
}

func (m *Manager) CreateJob(req GenerateRequest) (*Job, error) {
	caption := strings.TrimSpace(req.Caption)
	if caption == "" {
		return nil, errors.New("caption is required")
	}
	modelPath, ok := m.ModelPath(req.Model)
	if !ok {
		return nil, errors.New("unknown model: " + req.Model)
	}
	if !m.ModelReady(modelPath) {
		return nil, errors.New("model files are not present in " + modelPath)
	}
	if err := validateSampling(req.Sampling); err != nil {
		return nil, err
	}
	flags, err := validateKernelFlags(req.KernelFlags)
	if err != nil {
		return nil, err
	}
	if !validOffload[req.OffloadMode] {
		return nil, errors.New("offload_mode must be auto, resident or low-vram")
	}
	if !validPrecision[req.Precision] {
		return nil, errors.New("precision must be auto, fp32 or fp16")
	}
	if !validAttention[req.Attention] {
		return nil, errors.New("attention must be auto, sdpa or flash-attn")
	}
	def := m.Defaults()
	job := &Job{
		ID:             newJobID(),
		State:          StateQueued,
		Stage:          StageQueued,
		StageDetail:    "Queued",
		StageIndex:     0,
		Caption:        caption,
		Lyrics:         req.Lyrics,
		Seed:           def.Seed,
		DiTSeed:        def.DiTSeed,
		Sampling:       copySampling(req.Sampling),
		DiTSteps:       def.DiTSteps,
		DiTSampler:     def.DiTSampler,
		Context:        def.Context,
		MaxDuration:    def.MaxDuration,
		MaxMusicTokens: def.MaxMusicTokens,
		MaxABCTokens:   8192,
		UsePlan:        def.UsePlan,
		UseABC:         def.UseABC,
		ModelPath:      modelPath,
		Precision:      req.Precision,
		Attention:      req.Attention,
		KernelFlags:    flags,
		OffloadMode:    req.OffloadMode,
		CreatedAt:      time.Now().UTC().Format(time.RFC3339),
	}
	if req.Seed != nil {
		if *req.Seed < 0 {
			return nil, errors.New("seed must be non-negative")
		}
		job.Seed = *req.Seed
	}
	job.DiTSeed = job.Seed
	if req.DiTSeed != nil {
		if *req.DiTSeed < 0 {
			return nil, errors.New("dit_seed must be non-negative")
		}
		job.DiTSeed = *req.DiTSeed
	}
	if req.DiTSteps != nil {
		if *req.DiTSteps < 1 || *req.DiTSteps > 100 {
			return nil, errors.New("dit_steps must be between 1 and 100")
		}
		job.DiTSteps = *req.DiTSteps
	}
	if req.DiTSampler != "" {
		if !validSampler(req.DiTSampler) {
			return nil, errors.New("unsupported dit_sampler: " + req.DiTSampler)
		}
		job.DiTSampler = req.DiTSampler
	}
	if job.DiTSampler == "ab3" && job.DiTSteps < 2 {
		return nil, errors.New("ab3 requires at least 2 DiT steps")
	}
	if req.DiTShift != nil {
		if *req.DiTShift < 0.05 || *req.DiTShift > 10 {
			return nil, errors.New("dit_shift must be between 0.05 and 10")
		}
		v := *req.DiTShift
		job.DiTShift = &v
	}
	if req.Guidance != nil {
		if *req.Guidance != 1 {
			return nil, errors.New("this DiT was evaluated at guidance scale 1; other values are rejected by the backend")
		}
		v := *req.Guidance
		job.Guidance = &v
	}
	if req.NegativeCaption != "" {
		return nil, errors.New("the Flash DiT has no negative-caption input")
	}
	if req.ReferenceAudio != "" {
		return nil, errors.New("reference audio is not supported by the whole-song Flash renderer")
	}
	job.NegativeCaption = req.NegativeCaption
	job.ReferenceAudio = req.ReferenceAudio
	if req.LoudnessTarget != nil {
		if *req.LoudnessTarget < -40 || *req.LoudnessTarget > -5 {
			return nil, errors.New("loudness_target must be between -40 and -5 LUFS")
		}
		v := *req.LoudnessTarget
		job.LoudnessTarget = &v
	}
	if req.Context != nil {
		if *req.Context < 1024 || *req.Context > 16384 {
			return nil, errors.New("context must be between 1024 and 16384")
		}
		job.Context = *req.Context
	}
	if req.MaxDuration != nil {
		if *req.MaxDuration < 5 || *req.MaxDuration > 340 {
			return nil, errors.New("max_duration must be between 5 and 340 seconds")
		}
		job.MaxDuration = *req.MaxDuration
	}
	if req.MaxMusicTokens != nil {
		if *req.MaxMusicTokens < 125 || *req.MaxMusicTokens > 8500 {
			return nil, errors.New("max_music_tokens must be between 125 and 8500")
		}
		job.MaxMusicTokens = *req.MaxMusicTokens
	}
	if req.MaxABCTokens != nil {
		if *req.MaxABCTokens < 256 || *req.MaxABCTokens > 8192 {
			return nil, errors.New("max_abc_tokens must be between 256 and 8192")
		}
		job.MaxABCTokens = *req.MaxABCTokens
	}
	if req.UsePlan != nil {
		job.UsePlan = *req.UsePlan
	}
	if req.UseABC != nil {
		job.UseABC = *req.UseABC
	}
	if req.MusicTemperature != nil {
		if *req.MusicTemperature <= 0 || *req.MusicTemperature > 3 {
			return nil, errors.New("music_temperature must be between 0 and 3")
		}
		v := *req.MusicTemperature
		job.MusicTemperature = &v
	}
	if err := os.MkdirAll(m.outputDir(job.ID), 0o755); err != nil {
		return nil, err
	}
	m.mu.Lock()
	m.jobs[job.ID] = job
	m.queue = append(m.queue, job)
	m.persistLocked(job)
	snapshot := copyJob(job)
	m.mu.Unlock()
	m.signal()
	return &snapshot, nil
}

// PlanJob starts a plan-only (CoT) job for the given request.
func (m *Manager) PlanJob(req PlanRequest) (*Job, error) {
	if strings.TrimSpace(req.Caption) == "" {
		return nil, errors.New("caption is required")
	}
	modelPath, ok := m.ModelPath(req.Model)
	if !ok {
		return nil, errors.New("unknown model: " + req.Model)
	}
	if !m.ModelReady(modelPath) {
		return nil, errors.New("model files are not present in " + modelPath)
	}
	if err := validateSampling(req.Sampling); err != nil {
		return nil, err
	}
	def := m.Defaults()
	job := &Job{
		ID:             newJobID(),
		State:          StateQueued,
		Stage:          StageQueued,
		StageDetail:    "Queued (plan only)",
		Caption:        strings.TrimSpace(req.Caption),
		Lyrics:         req.Lyrics,
		Seed:           def.Seed,
		DiTSeed:        def.Seed,
		Sampling:       copySampling(req.Sampling),
		DiTSteps:       def.DiTSteps,
		DiTSampler:     def.DiTSampler,
		Context:        def.Context,
		MaxDuration:    def.MaxDuration,
		MaxMusicTokens: def.MaxMusicTokens,
		UsePlan:        def.UsePlan,
		UseABC:         false,
		ModelPath:      modelPath,
		CreatedAt:      time.Now().UTC().Format(time.RFC3339),
		PlanOnly:       true,
	}
	if req.Seed != nil {
		if *req.Seed < 0 {
			return nil, errors.New("seed must be non-negative")
		}
		job.Seed = *req.Seed
		job.DiTSeed = *req.Seed
	}
	if req.MaxDuration != nil {
		if *req.MaxDuration < 5 || *req.MaxDuration > 340 {
			return nil, errors.New("max_duration must be between 5 and 340 seconds")
		}
		job.MaxDuration = *req.MaxDuration
	}
	if req.Context != nil {
		if *req.Context < 1024 || *req.Context > 16384 {
			return nil, errors.New("context must be between 1024 and 16384")
		}
		job.Context = *req.Context
	}
	if req.UsePlan != nil {
		job.UsePlan = *req.UsePlan
	}
	if err := os.MkdirAll(m.outputDir(job.ID), 0o755); err != nil {
		return nil, err
	}
	m.mu.Lock()
	m.jobs[job.ID] = job
	m.queue = append(m.queue, job)
	m.persistLocked(job)
	snapshot := copyJob(job)
	m.mu.Unlock()
	m.signal()
	return &snapshot, nil
}

// RenderPlanJob renders audio from an edited plan, reusing its LM tokens when present.
func (m *Manager) RenderPlanJob(req RenderPlanRequest) (*Job, error) {
	if req.Plan == nil {
		return nil, errors.New("plan is required")
	}
	plan := req.Plan
	if strings.TrimSpace(plan.PlanText) == "" {
		return nil, errors.New("plan text is required")
	}
	if !strings.Contains(plan.PlanText, "</think>") {
		return nil, errors.New("plan text must close its think block")
	}
	if plan.DurationSeconds < 1 || plan.DurationSeconds > 600 {
		return nil, errors.New("plan duration must be between 1 and 600 seconds")
	}
	modelPath, ok := m.ModelPath(req.Model)
	if !ok {
		return nil, errors.New("unknown model: " + req.Model)
	}
	if !m.ModelReady(modelPath) {
		return nil, errors.New("model files are not present in " + modelPath)
	}
	def := m.Defaults()
	job := &Job{
		ID:             newJobID(),
		State:          StateQueued,
		Stage:          StageQueued,
		StageDetail:    "Queued (render from plan)",
		Caption:        plan.Caption,
		Lyrics:         plan.Lyrics,
		Seed:           plan.LMSeed,
		DiTSeed:        plan.LMSeed,
		DiTSteps:       def.DiTSteps,
		DiTSampler:     def.DiTSampler,
		Context:        def.Context,
		MaxDuration:    def.MaxDuration,
		MaxMusicTokens: def.MaxMusicTokens,
		UsePlan:        true,
		ModelPath:      modelPath,
		CreatedAt:      time.Now().UTC().Format(time.RFC3339),
		PlanAction:     PlanActionRender,
		Plan: &PlanInfo{
			PlanText:        plan.PlanText,
			Caption:         plan.Caption,
			PlannedCaption:  plan.PlannedCaption,
			BPM:             plan.BPM,
			KeyScale:        plan.KeyScale,
			TimeSignature:   plan.TimeSignature,
			VocalLanguage:   plan.VocalLanguage,
			DurationSeconds: plan.DurationSeconds,
			CaptionSource:   plan.CaptionSource,
			UserCaption:     plan.UserCaption,
			Lyrics:          plan.Lyrics,
			LMSeed:          plan.LMSeed,
			Meta:            plan.Meta,
		},
	}
	if plan.CaptionSource == "cot" {
		job.Plan.CaptionSource = "edited"
	}
	if req.DiTSteps != nil {
		if *req.DiTSteps < 1 || *req.DiTSteps > 100 {
			return nil, errors.New("dit_steps must be between 1 and 100")
		}
		job.DiTSteps = *req.DiTSteps
	}
	if req.DiTSampler != "" {
		if !validSampler(req.DiTSampler) {
			return nil, errors.New("unsupported dit_sampler: " + req.DiTSampler)
		}
		job.DiTSampler = req.DiTSampler
	}
	if job.DiTSampler == "ab3" && job.DiTSteps < 2 {
		return nil, errors.New("ab3 requires at least 2 DiT steps")
	}
	if req.DiTSeed != nil {
		if *req.DiTSeed < 0 {
			return nil, errors.New("dit_seed must be non-negative")
		}
		job.DiTSeed = *req.DiTSeed
	}
	if req.DiTShift != nil {
		if *req.DiTShift < 0.05 || *req.DiTShift > 10 {
			return nil, errors.New("dit_shift must be between 0.05 and 10")
		}
		v := *req.DiTShift
		job.DiTShift = &v
	}
	if req.LoudnessTarget != nil {
		if *req.LoudnessTarget < -40 || *req.LoudnessTarget > -5 {
			return nil, errors.New("loudness_target must be between -40 and -5 LUFS")
		}
		v := *req.LoudnessTarget
		job.LoudnessTarget = &v
	}
	if err := os.MkdirAll(m.outputDir(job.ID), 0o755); err != nil {
		return nil, err
	}
	m.mu.Lock()
	m.jobs[job.ID] = job
	m.queue = append(m.queue, job)
	m.persistLocked(job)
	snapshot := copyJob(job)
	m.mu.Unlock()
	m.signal()
	return &snapshot, nil
}

func (m *Manager) RerenderJob(id string, req RerenderRequest) (*Job, error) {
	m.mu.Lock()
	orig, ok := m.jobs[id]
	if !ok {
		m.mu.Unlock()
		return nil, errors.New("job not found")
	}
	origCopy := copyJob(orig)
	m.mu.Unlock()

	tokenPath := filepath.Join(m.outputDir(id), "001", "stage1_tokens.json")
	if !fileExists(tokenPath) {
		return nil, errors.New("job has no cached language-model tokens to rerender from")
	}
	if origCopy.State == StateRunning || origCopy.State == StateQueued {
		return nil, errors.New("job is still running")
	}
	steps := origCopy.DiTSteps
	if req.DiTSteps != nil {
		if *req.DiTSteps < 1 || *req.DiTSteps > 100 {
			return nil, errors.New("dit_steps must be between 1 and 100")
		}
		steps = *req.DiTSteps
	}
	sampler := origCopy.DiTSampler
	if req.DiTSampler != "" {
		if !validSampler(req.DiTSampler) {
			return nil, errors.New("unsupported dit_sampler: " + req.DiTSampler)
		}
		sampler = req.DiTSampler
	}
	if sampler == "ab3" && steps < 2 {
		return nil, errors.New("ab3 requires at least 2 DiT steps")
	}
	ditSeed := origCopy.DiTSeed
	if req.DiTSeed != nil {
		if *req.DiTSeed < 0 {
			return nil, errors.New("dit_seed must be non-negative")
		}
		ditSeed = *req.DiTSeed
	}
	job := &Job{
		ID:               newJobID(),
		State:            StateQueued,
		Stage:            StageQueued,
		StageDetail:      "Queued (cached LM tokens)",
		StageIndex:       0,
		Caption:          origCopy.Caption,
		Lyrics:           origCopy.Lyrics,
		Seed:             origCopy.Seed,
		DiTSeed:          ditSeed,
		Sampling:         copySampling(origCopy.Sampling),
		DiTSteps:         steps,
		DiTSampler:       sampler,
		DiTShift:         origCopy.DiTShift,
		Guidance:         origCopy.Guidance,
		NegativeCaption:  origCopy.NegativeCaption,
		ReferenceAudio:   origCopy.ReferenceAudio,
		LoudnessTarget:   origCopy.LoudnessTarget,
		Context:          origCopy.Context,
		MaxDuration:      origCopy.MaxDuration,
		MaxMusicTokens:   origCopy.MaxMusicTokens,
		MaxABCTokens:     origCopy.MaxABCTokens,
		UsePlan:          origCopy.UsePlan,
		UseABC:           origCopy.UseABC,
		MusicTemperature: origCopy.MusicTemperature,
		Precision:        origCopy.Precision,
		Attention:        origCopy.Attention,
		KernelFlags:      origCopy.KernelFlags,
		OffloadMode:      origCopy.OffloadMode,
		RerenderOf:       id,
		CreatedAt:        time.Now().UTC().Format(time.RFC3339),
		Plan:             origCopy.Plan,
	}
	if req.DiTShift != nil {
		if *req.DiTShift < 0.05 || *req.DiTShift > 10 {
			return nil, errors.New("dit_shift must be between 0.05 and 10")
		}
		v := *req.DiTShift
		job.DiTShift = &v
	}
	if req.LoudnessTarget != nil {
		if *req.LoudnessTarget < -40 || *req.LoudnessTarget > -5 {
			return nil, errors.New("loudness_target must be between -40 and -5 LUFS")
		}
		v := *req.LoudnessTarget
		job.LoudnessTarget = &v
	}
	outChild := filepath.Join(m.outputDir(job.ID), "001")
	if err := os.MkdirAll(outChild, 0o755); err != nil {
		return nil, err
	}
	data, err := os.ReadFile(tokenPath)
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(outChild, "stage1_tokens.json"), data, 0o644); err != nil {
		return nil, err
	}
	job.HasTokens = true
	m.mu.Lock()
	if parent, ok := m.jobs[id]; ok {
		parent.ParentOf = job.ID
		m.persistLocked(parent)
	}
	m.jobs[job.ID] = job
	m.queue = append(m.queue, job)
	m.persistLocked(job)
	snapshot := copyJob(job)
	m.mu.Unlock()
	m.signal()
	return &snapshot, nil
}

// PauseGPU stops dequeuing new jobs and optionally cancels the running one,
// which frees every GPU byte the inference process held.
func (m *Manager) PauseGPU(cancelActive bool) (string, error) {
	m.mu.Lock()
	m.gpuPaused = true
	activeID := ""
	if m.active != nil && m.active.job != nil {
		activeID = m.active.job.ID
	}
	m.mu.Unlock()
	if cancelActive && activeID != "" {
		if err := m.CancelJob(activeID); err != nil {
			return activeID, err
		}
	}
	return activeID, nil
}

func (m *Manager) ResumeGPU() {
	m.mu.Lock()
	m.gpuPaused = false
	m.mu.Unlock()
	m.signal()
}

func (m *Manager) GPUPaused() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.gpuPaused
}

// DeleteJob removes a finished job and its files from disk.
func (m *Manager) DeleteJob(id string) error {
	m.mu.Lock()
	job, ok := m.jobs[id]
	if !ok {
		m.mu.Unlock()
		return errors.New("job not found")
	}
	if job.State == StateQueued || job.State == StateRunning {
		m.mu.Unlock()
		return errors.New("cancel the job before deleting it")
	}
	delete(m.jobs, id)
	m.mu.Unlock()
	if err := os.RemoveAll(m.jobDir(id)); err != nil {
		return err
	}
	return nil
}

func (m *Manager) CancelJob(id string) error {
	m.mu.Lock()
	job, ok := m.jobs[id]
	if !ok {
		m.mu.Unlock()
		return errors.New("job not found")
	}
	if job.State == StateQueued {
		for i, q := range m.queue {
			if q.ID == id {
				m.queue = append(m.queue[:i], m.queue[i+1:]...)
				break
			}
		}
		job.State = StateCancelled
		job.Stage = StageDone
		job.StageIndex = 4
		job.StageDetail = "Cancelled"
		job.Error = "cancelled"
		job.FinishedAt = time.Now().UTC().Format(time.RFC3339)
		m.persistLocked(job)
		m.mu.Unlock()
		return nil
	}
	if job.State == StateRunning && m.active != nil && m.active.job.ID == id {
		run := m.active
		run.cancelRequested = true
		m.mu.Unlock()
		if run.cmd != nil && run.cmd.Process != nil {
			_ = syscall.Kill(-run.cmd.Process.Pid, syscall.SIGTERM)
			go func() {
				time.Sleep(4 * time.Second)
				if run.cmd != nil && run.cmd.Process != nil {
					_ = syscall.Kill(-run.cmd.Process.Pid, syscall.SIGKILL)
				}
			}()
		}
		return nil
	}
	m.mu.Unlock()
	return errors.New("job is not queued or running")
}

func fillElapsed(job *Job) {
	if job.State == StateRunning && job.StartedAt != "" {
		if t, err := time.Parse(time.RFC3339, job.StartedAt); err == nil {
			job.ElapsedSeconds = time.Since(t).Seconds()
		}
	}
}

func (m *Manager) ListJobs() []Job {
	m.mu.Lock()
	list := make([]Job, 0, len(m.jobs))
	for _, j := range m.jobs {
		list = append(list, copyJob(j))
	}
	m.mu.Unlock()
	sort.Slice(list, func(i, k int) bool { return list[i].ID > list[k].ID })
	for i := range list {
		fillElapsed(&list[i])
	}
	return list
}

func (m *Manager) GetJob(id string) (*JobDetail, bool) {
	m.mu.Lock()
	job, ok := m.jobs[id]
	if !ok {
		m.mu.Unlock()
		return nil, false
	}
	snap := copyJob(job)
	m.mu.Unlock()
	fillElapsed(&snap)
	tail := readLogTail(m.logPath(id), 200)
	return &JobDetail{Job: snap, LogTail: tail}, true
}

func readLogTail(path string, maxLines int) []string {
	f, err := os.Open(path)
	if err != nil {
		return []string{}
	}
	defer f.Close()
	var lines []string
	sc := newLineScanner(f)
	for sc.Scan() {
		lines = append(lines, sc.Text())
	}
	if len(lines) > maxLines {
		lines = lines[len(lines)-maxLines:]
	}
	if lines == nil {
		lines = []string{}
	}
	return lines
}

func (m *Manager) StateSnapshot() (busy bool, activeID string, queueDepth int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.active != nil {
		busy = true
		if m.active.job != nil {
			activeID = m.active.job.ID
		}
	}
	queueDepth = len(m.queue)
	return
}

func (m *Manager) Queue() QueueResponse {
	m.mu.Lock()
	defer m.mu.Unlock()
	resp := QueueResponse{Pending: make([]Job, 0, len(m.queue)), Concurrency: 1}
	if m.active != nil && m.active.job != nil {
		active := copyJob(m.active.job)
		fillElapsed(&active)
		resp.Active = &active
	}
	for _, j := range m.queue {
		c := copyJob(j)
		resp.Pending = append(resp.Pending, c)
	}
	return resp
}

func (m *Manager) worker() {
	for {
		<-m.wake
		for {
			m.mu.Lock()
			if len(m.queue) == 0 || m.active != nil || m.gpuPaused {
				m.mu.Unlock()
				break
			}
			job := m.queue[0]
			m.queue = m.queue[1:]
			m.mu.Unlock()
			m.runJob(job)
		}
	}
}

var (
	reLMComplete  = regexp.MustCompile(`Stage 1 LM complete: \d+ songs in ([0-9.]+)s`)
	rePlanSeconds = regexp.MustCompile(`Plan complete: \d+ plans? in ([0-9.]+)s`)
	reDiTSeconds  = regexp.MustCompile(`Stage 2 DiT\+Dec complete: \d+ WAVs in ([0-9.]+)s`)
)

func (m *Manager) runJob(job *Job) {
	started := time.Now().UTC()
	outDir := m.outputDir(job.ID)

	m.mu.Lock()
	job.State = StateRunning
	job.Stage = StageLoading
	job.StageIndex = 1
	job.StartedAt = started.Format(time.RFC3339)
	job.StageDetail = "Starting inference process..."
	m.persistLocked(job)
	planOnly := job.PlanOnly
	planAction := job.PlanAction
	planText := ""
	if job.Plan != nil {
		planText = job.Plan.PlanText
	}
	m.mu.Unlock()

	logFile, err := os.OpenFile(m.logPath(job.ID), os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		m.finishWithError(job, "cannot create log file: "+err.Error())
		return
	}

	args := []string{
		m.script,
		"--model-dir", job.ModelPath,
		"--output-dir", outDir,
		"--devices", m.devices,
		"--caption", job.Caption,
		"--lyrics", job.Lyrics,
		"--lm-seed", strconv.FormatInt(job.Seed, 10),
		"--dit-seed", strconv.FormatInt(job.DiTSeed, 10),
		"--context", strconv.Itoa(job.Context),
		"--max-duration", strconv.FormatFloat(job.MaxDuration, 'f', -1, 64),
		"--max-music-tokens", strconv.Itoa(job.MaxMusicTokens),
	}
	if s := samplingArg(job.Sampling); s != "" {
		args = append(args, "--sampling-json", s)
	}
	if planOnly {
		args = append(args, "--plan-only", "--plan-out", filepath.Join(outDir, "plan.json"), "--max-duration",
			strconv.FormatFloat(job.MaxDuration, 'f', -1, 64))
		if job.UsePlan {
			args = append(args, "--use-plan")
		} else {
			args = append(args, "--no-use-plan")
		}
	} else if planAction == PlanActionRender && planText != "" {
		planFile := filepath.Join(m.jobDir(job.ID), "plan_input.json")
		planInput := map[string]any{
			"plan_text":        planText,
			"caption":          job.Caption,
			"lyrics":           job.Lyrics,
			"planned_caption":  job.Plan.PlannedCaption,
			"bpm":              job.Plan.BPM,
			"keyscale":         job.Plan.KeyScale,
			"timesignature":    job.Plan.TimeSignature,
			"vocal_language":   job.Plan.VocalLanguage,
			"duration_seconds": job.Plan.DurationSeconds,
			"caption_source":   job.Plan.CaptionSource,
			"changed_fields":   []string{"planned_caption", "bpm", "keyscale", "timesignature", "duration", "vocal_language"},
		}
		raw, _ := json.MarshalIndent(planInput, "", "  ")
		if err := os.WriteFile(planFile, raw, 0o644); err != nil {
			logFile.Close()
			m.finishWithError(job, "cannot write plan input: "+err.Error())
			return
		}
		args = append(args,
			"--plan-input", planFile,
			"--dit-steps", strconv.Itoa(job.DiTSteps),
			"--dit-sampler", job.DiTSampler,
			"--use-plan", "--no-use-abc",
		)
	} else {
		args = append(args,
			"--dit-steps", strconv.Itoa(job.DiTSteps),
			"--dit-sampler", job.DiTSampler,
		)
		if job.UsePlan {
			args = append(args, "--use-plan")
		} else {
			args = append(args, "--no-use-plan")
		}
		if job.UseABC {
			args = append(args, "--use-abc")
		} else {
			args = append(args, "--no-use-abc")
		}
		if job.MusicTemperature != nil {
			args = append(args, "--music-temperature", strconv.FormatFloat(*job.MusicTemperature, 'f', -1, 64))
		}
		args = append(args, "--max-abc-tokens", strconv.Itoa(job.MaxABCTokens))
	}
	if !planOnly {
		if job.DiTShift != nil {
			args = append(args, "--dit-shift", strconv.FormatFloat(*job.DiTShift, 'f', -1, 64))
		}
		if job.LoudnessTarget != nil {
			args = append(args, "--loudness-target", strconv.FormatFloat(*job.LoudnessTarget, 'f', -1, 64))
		}
	}

	cmd := exec.Command(m.python, args...)
	cmd.Dir = m.cwd
	env := append(os.Environ(), "PYTHONUNBUFFERED=1", "TRITON_DEFAULT_FP_FUSION=1")
	switch job.Precision {
	case "fp32":
		env = append(env, "ACEMUSIC_DECODER_HALF=0")
	case "fp16":
		env = append(env, "ACEMUSIC_DECODER_HALF=1")
	}
	if job.OffloadMode == "low-vram" {
		env = append(env, "ACEMUSIC_LOW_VRAM=1")
	} else if job.OffloadMode == "resident" {
		env = append(env, "ACEMUSIC_LOW_VRAM=0")
	}
	for _, flag := range strings.Split(job.KernelFlags, ",") {
		if name, value, ok := strings.Cut(strings.TrimSpace(flag), "="); ok && allowedKernelFlags[name] {
			env = append(env, name+"="+value)
		}
	}
	cmd.Env = env
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		logFile.Close()
		m.finishWithError(job, "stdout pipe: "+err.Error())
		return
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		logFile.Close()
		m.finishWithError(job, "stderr pipe: "+err.Error())
		return
	}
	if err := cmd.Start(); err != nil {
		logFile.Close()
		m.finishWithError(job, "failed to start inference: "+err.Error())
		return
	}

	run := &activeRun{job: job, cmd: cmd}
	m.mu.Lock()
	m.active = run
	m.mu.Unlock()

	var wg sync.WaitGroup
	wg.Add(2)
	go func() { defer wg.Done(); m.consumeLines(run, stdout, logFile) }()
	go func() { defer wg.Done(); m.consumeLines(run, stderr, logFile) }()
	wg.Wait()
	waitErr := cmd.Wait()
	logFile.Close()

	m.mu.Lock()
	m.active = nil
	m.mu.Unlock()

	if run.cancelRequested {
		m.mu.Lock()
		job.State = StateCancelled
		job.Stage = StageDone
		job.StageIndex = 4
		job.StageDetail = "Cancelled"
		job.Error = "cancelled by user"
		job.FinishedAt = time.Now().UTC().Format(time.RFC3339)
		m.persistLocked(job)
		m.mu.Unlock()
		m.signal()
		return
	}
	if waitErr != nil {
		msg := lastMeaningfulLine(run.lastLines)
		if msg == "" {
			msg = waitErr.Error()
		}
		m.finishWithError(job, msg)
		m.signal()
		return
	}
	m.finishComplete(job)
	m.signal()
}

func (m *Manager) consumeLines(run *activeRun, r io.Reader, logFile *os.File) {
	sc := newLineScanner(r)
	for sc.Scan() {
		line := sc.Text()
		run.logMu.Lock()
		_, _ = logFile.WriteString(line + "\n")
		run.lastLines = append(run.lastLines, line)
		if len(run.lastLines) > 12 {
			run.lastLines = run.lastLines[len(run.lastLines)-12:]
		}
		run.logMu.Unlock()
		m.handleLogLine(run.job, line)
	}
}

func (m *Manager) handleLogLine(job *Job, line string) {
	trimmed := strings.TrimSpace(line)
	if trimmed == "" {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	cur, ok := m.jobs[job.ID]
	if !ok {
		return
	}
	changed := false
	switch {
	case strings.Contains(trimmed, "Worker cuda") && strings.Contains(trimmed, "CUDA Graph"):
		cur.Stage = StageLoading
		cur.StageIndex = 1
		cur.StageDetail = "Language model CUDA graph captured"
		changed = true
	case strings.Contains(trimmed, "Initialized") && strings.Contains(trimmed, "batched") && strings.Contains(trimmed, "workers"):
		cur.Stage = StageSampling
		cur.StageIndex = 2
		cur.StageDetail = "Writing music tokens (BF16 looped LM)"
		changed = true
	case reLMComplete.MatchString(trimmed):
		mm := reLMComplete.FindStringSubmatch(trimmed)
		if len(mm) == 2 {
			if v, err := strconv.ParseFloat(mm[1], 64); err == nil {
				cur.LMSeconds = v
			}
		}
		cur.Stage = StageRendering
		cur.StageIndex = 3
		cur.StageDetail = "Loading DiT + audio decoder..."
		changed = true
	case rePlanSeconds.MatchString(trimmed):
		mm := rePlanSeconds.FindStringSubmatch(trimmed)
		if len(mm) == 2 {
			if v, err := strconv.ParseFloat(mm[1], 64); err == nil {
				cur.LMSeconds = v
			}
		}
		cur.StageDetail = "Plan written"
		changed = true
	case strings.Contains(trimmed, "Initialized") && strings.Contains(trimmed, "DiT+AudioDecoder"):
		cur.Stage = StageRendering
		cur.StageIndex = 3
		cur.StageDetail = fmt.Sprintf("Rendering audio (%d-step DiT + decoder)", cur.DiTSteps)
		changed = true
	case strings.Contains(trimmed, "[ACE-FastInfer-S2]"):
		cur.Stage = StageRendering
		cur.StageIndex = 3
		cur.StageDetail = "Finalizing mastered 24-bit WAV..."
		changed = true
	case reDiTSeconds.MatchString(trimmed):
		mm := reDiTSeconds.FindStringSubmatch(trimmed)
		if len(mm) == 2 {
			if v, err := strconv.ParseFloat(mm[1], 64); err == nil {
				cur.DiTSeconds = v
			}
		}
		cur.StageDetail = "Audio complete"
		changed = true
	case strings.Contains(trimmed, "Cached LM tokens loaded"):
		cur.Stage = StageRendering
		cur.StageIndex = 3
		cur.StageDetail = "Using cached LM tokens"
		changed = true
	}
	if changed {
		m.persistLocked(cur)
	}
}

func (m *Manager) finishWithError(job *Job, msg string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	cur, ok := m.jobs[job.ID]
	if !ok {
		return
	}
	cur.State = StateError
	cur.Stage = StageDone
	cur.StageIndex = 4
	cur.StageDetail = "Failed"
	cur.Error = msg
	cur.FinishedAt = time.Now().UTC().Format(time.RFC3339)
	m.persistLocked(cur)
}

type manifestItem struct {
	MusicTokens     int       `json:"music_tokens"`
	DurationSeconds float64   `json:"duration_seconds"`
	WavGain         float64   `json:"wav_gain"`
	GPUSeconds      float64   `json:"gpu_seconds"`
	Condition       Condition `json:"condition"`
	WavPath         string    `json:"wav_path"`
}

type manifestExecuted struct {
	ModelPath        string              `json:"model_path"`
	LMSeed           int64               `json:"lm_seed"`
	DiTSeed          int64               `json:"dit_seed"`
	Sampler          string              `json:"sampler"`
	Steps            int                 `json:"steps"`
	MaxDurationS     float64             `json:"max_duration_s"`
	ActualDurationS  float64             `json:"actual_duration_s"`
	PlanSource       string              `json:"plan_source"`
	Tokens           int                 `json:"tokens"`
	TimingsMs        map[string]float64  `json:"timings_ms"`
	Gain             float64             `json:"gain"`
	LUFS             *float64            `json:"lufs"`
	LoudnessTarget   *float64            `json:"loudness_target_lufs"`
	GPUMemPeakMB     int                 `json:"gpu_mem_peak_mb"`
	Warnings         []string            `json:"warnings"`
	Caption          string              `json:"caption"`
	PlannedCaption   string              `json:"planned_caption"`
	BPM              *int                `json:"bpm"`
	KeyScale         string              `json:"keyscale"`
	TimeSignature    string              `json:"timesignature"`
	VocalLanguage    string              `json:"vocal_language"`
	PlannedDurationS float64             `json:"planned_duration_s"`
	Guidance         float64             `json:"guidance"`
	Shift            *float64            `json:"shift"`
	Context          int                 `json:"context"`
	MaxMusicTokens   int                 `json:"max_music_tokens"`
	UsePlan          bool                `json:"use_plan"`
	UseABC           bool                `json:"use_abc"`
	MaxABCTokens     int                 `json:"max_abc_tokens"`
	Sampling         map[string]LMRecipe `json:"sampling"`
	Runtime          RuntimeInfo         `json:"runtime"`
	CachedTokens     bool                `json:"cached_tokens"`
	GDNBackend       string              `json:"gdn_backend"`
	ConvBackend      string              `json:"conv_backend"`
	NFE              int                 `json:"nfe"`
}

type manifestFile struct {
	SchemaVersion int               `json:"schema_version"`
	LMSeconds     float64           `json:"lm_seconds"`
	DiTSeconds    float64           `json:"dit_seconds"`
	TotalSeconds  float64           `json:"total_seconds"`
	MeanDuration  float64           `json:"mean_duration_seconds"`
	Executed      *manifestExecuted `json:"executed"`
	Items         []manifestItem    `json:"items"`
}

// planFile is the plan.json written by --plan-only.
type planFile struct {
	PlanText        string            `json:"plan_text"`
	Caption         string            `json:"caption"`
	PlannedCaption  string            `json:"planned_caption"`
	BPM             *int              `json:"bpm"`
	KeyScale        string            `json:"keyscale"`
	TimeSignature   string            `json:"timesignature"`
	VocalLanguage   string            `json:"vocal_language"`
	DurationSeconds float64           `json:"duration_seconds"`
	CaptionSource   string            `json:"caption_source"`
	Lyrics          string            `json:"lyrics"`
	UserCaption     string            `json:"user_caption"`
	LMSeed          int64             `json:"lm_seed"`
	Meta            map[string]string `json:"meta"`
}

func (m *Manager) finishComplete(job *Job) {
	var mf manifestFile
	raw, err := os.ReadFile(filepath.Join(m.outputDir(job.ID), "generation_manifest.json"))
	if err == nil {
		_ = json.Unmarshal(raw, &mf)
	}
	if job.PlanOnly {
		m.finishPlan(job)
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	cur, ok := m.jobs[job.ID]
	if !ok {
		return
	}
	cur.Error = ""
	cur.FinishedAt = time.Now().UTC().Format(time.RFC3339)
	cur.LMSeconds = mf.LMSeconds
	cur.DiTSeconds = mf.DiTSeconds
	cur.TotalSeconds = mf.TotalSeconds
	if mf.Executed != nil {
		ex := mf.Executed
		cur.Executed = &ExecutedParams{
			ModelPath:        ex.ModelPath,
			LMSeed:           ex.LMSeed,
			DiTSeed:          ex.DiTSeed,
			Sampler:          ex.Sampler,
			Steps:            ex.Steps,
			MaxDurationS:     ex.MaxDurationS,
			ActualDurationS:  ex.ActualDurationS,
			PlanSource:       ex.PlanSource,
			Tokens:           ex.Tokens,
			TimingsMs:        ex.TimingsMs,
			Gain:             ex.Gain,
			LUFS:             ex.LUFS,
			LoudnessTarget:   ex.LoudnessTarget,
			GPUMemPeakMB:     ex.GPUMemPeakMB,
			Warnings:         ex.Warnings,
			Caption:          ex.Caption,
			PlannedCaption:   ex.PlannedCaption,
			BPM:              ex.BPM,
			KeyScale:         ex.KeyScale,
			TimeSignature:    ex.TimeSignature,
			VocalLanguage:    ex.VocalLanguage,
			PlannedDurationS: ex.PlannedDurationS,
			Guidance:         ex.Guidance,
			Shift:            ex.Shift,
			Context:          ex.Context,
			MaxMusicTokens:   ex.MaxMusicTokens,
			UsePlan:          ex.UsePlan,
			UseABC:           ex.UseABC,
			MaxABCTokens:     ex.MaxABCTokens,
			Sampling:         ex.Sampling,
			Runtime:          ex.Runtime,
			CachedTokens:     ex.CachedTokens,
			GDNBackend:       ex.GDNBackend,
			ConvBackend:      ex.ConvBackend,
			NFE:              ex.NFE,
		}
		if ex.Warnings == nil {
			cur.Executed.Warnings = []string{}
		}
		cur.MusicTokens = ex.Tokens
		cur.MaxABCTokens = ex.MaxABCTokens
		cur.DurationSeconds = ex.ActualDurationS
		cur.LUFS = ex.LUFS
		cur.WavGain = ex.Gain
		// The displayed caption/parameters now come from the immutable executed record.
		cur.Caption = ex.Caption
		cond := Condition{
			Caption:         ex.Caption,
			Lyrics:          job.Lyrics,
			DurationSeconds: ex.ActualDurationS,
			BPM:             0,
			TimeSignature:   ex.TimeSignature,
			KeyScale:        ex.KeyScale,
			VocalLanguage:   ex.VocalLanguage,
			CaptionSource:   ex.PlanSource,
		}
		if ex.BPM != nil {
			cond.BPM = *ex.BPM
		}
		cur.Condition = &cond
		if cur.Plan == nil && ex.PlannedCaption != "" {
			cur.Plan = &PlanInfo{
				Caption:         ex.Caption,
				PlannedCaption:  ex.PlannedCaption,
				BPM:             ex.BPM,
				KeyScale:        ex.KeyScale,
				TimeSignature:   ex.TimeSignature,
				VocalLanguage:   ex.VocalLanguage,
				DurationSeconds: ex.PlannedDurationS,
				CaptionSource:   ex.PlanSource,
				Lyrics:          job.Lyrics,
			}
		}
	} else if len(mf.Items) > 0 {
		it := mf.Items[0]
		cur.MusicTokens = it.MusicTokens
		cur.DurationSeconds = it.DurationSeconds
		cur.WavGain = it.WavGain
		cond := it.Condition
		cur.Condition = &cond
	}
	m.refreshArtifacts(cur)
	if !cur.HasAudio {
		cur.State = StateError
		cur.StageDetail = "Failed"
		cur.Error = "inference exited without producing song.wav"
	} else {
		cur.State = StateComplete
		cur.Stage = StageDone
		cur.StageIndex = 4
		cur.StageDetail = "Ready"
	}
	m.persistLocked(cur)
}

func (m *Manager) finishPlan(job *Job) {
	raw, err := os.ReadFile(filepath.Join(m.outputDir(job.ID), "plan.json"))
	var pf planFile
	planErr := error(nil)
	if err != nil {
		planErr = err
	} else if err := json.Unmarshal(raw, &pf); err != nil {
		planErr = err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	cur, ok := m.jobs[job.ID]
	if !ok {
		return
	}
	cur.FinishedAt = time.Now().UTC().Format(time.RFC3339)
	if planErr != nil {
		cur.State = StateError
		cur.Stage = StageDone
		cur.StageIndex = 4
		cur.StageDetail = "Failed"
		cur.Error = "plan was not written: " + planErr.Error()
		m.persistLocked(cur)
		return
	}
	cur.State = StateComplete
	cur.Stage = StageDone
	cur.StageIndex = 4
	cur.StageDetail = "Plan ready"
	cur.Error = ""
	cur.Plan = &PlanInfo{
		PlanText:        pf.PlanText,
		Caption:         pf.Caption,
		PlannedCaption:  pf.PlannedCaption,
		BPM:             pf.BPM,
		KeyScale:        pf.KeyScale,
		TimeSignature:   pf.TimeSignature,
		VocalLanguage:   pf.VocalLanguage,
		DurationSeconds: pf.DurationSeconds,
		CaptionSource:   pf.CaptionSource,
		UserCaption:     pf.UserCaption,
		Lyrics:          pf.Lyrics,
		LMSeed:          pf.LMSeed,
		Meta:            pf.Meta,
	}
	cur.HasPlan = true
	m.persistLocked(cur)
}

func lastMeaningfulLine(lines []string) string {
	for _, line := range slices.Backward(lines) {
		s := strings.TrimSpace(line)
		if s == "" || strings.HasPrefix(s, "warn_once") {
			continue
		}
		if len(s) > 300 {
			s = s[:300]
		}
		return s
	}
	return ""
}

// SongPath returns the generated WAV path for a job.
func (m *Manager) SongPath(id string) (string, bool) {
	m.mu.Lock()
	_, ok := m.jobs[id]
	m.mu.Unlock()
	if !ok {
		return "", false
	}
	p := filepath.Join(m.outputDir(id), "001", "song.wav")
	if !fileExists(p) {
		return "", false
	}
	return p, true
}

// LogPath returns the run log path for a job.
func (m *Manager) LogPath(id string) (string, bool) {
	m.mu.Lock()
	_, ok := m.jobs[id]
	m.mu.Unlock()
	if !ok {
		return "", false
	}
	return m.logPath(id), true
}

// PlanResult builds the editable plan view of a plan-only job.
func (m *Manager) PlanResult(id string) (*PlanResult, bool) {
	m.mu.Lock()
	job, ok := m.jobs[id]
	if !ok || job.Plan == nil {
		m.mu.Unlock()
		return nil, false
	}
	p := copyJob(job).Plan
	m.mu.Unlock()
	return &PlanResult{
		JobID:           id,
		PlanText:        p.PlanText,
		Caption:         p.Caption,
		PlannedCaption:  p.PlannedCaption,
		BPM:             p.BPM,
		KeyScale:        p.KeyScale,
		TimeSignature:   p.TimeSignature,
		VocalLanguage:   p.VocalLanguage,
		DurationSeconds: p.DurationSeconds,
		CaptionSource:   p.CaptionSource,
		UserCaption:     p.UserCaption,
		Lyrics:          p.Lyrics,
		LMSeed:          p.LMSeed,
		Meta:            p.Meta,
	}, true
}

// Saved song promotion.

// Presets.

func (m *Manager) ListPresets() []Preset {
	raw, err := os.ReadFile(m.presetPath)
	if err != nil {
		return []Preset{}
	}
	var list []Preset
	if json.Unmarshal(raw, &list) != nil {
		return []Preset{}
	}
	if list == nil {
		return []Preset{}
	}
	return list
}

func (m *Manager) SavePreset(req PresetRequest) ([]Preset, error) {
	name := strings.TrimSpace(req.Name)
	if name == "" {
		return nil, errors.New("preset name is required")
	}
	if strings.TrimSpace(req.Request.Caption) == "" {
		return nil, errors.New("preset caption is required")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	list := m.ListPresets()
	list = slices.DeleteFunc(list, func(p Preset) bool { return p.Name == name })
	list = append([]Preset{{Name: name, Request: req.Request}}, list...)
	if len(list) > 50 {
		list = list[:50]
	}
	raw, err := json.MarshalIndent(list, "", "  ")
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Dir(m.presetPath), 0o755); err != nil {
		return nil, err
	}
	tmp := m.presetPath + ".tmp"
	if err := os.WriteFile(tmp, append(raw, '\n'), 0o644); err != nil {
		return nil, err
	}
	if err := os.Rename(tmp, m.presetPath); err != nil {
		return nil, err
	}
	return list, nil
}
