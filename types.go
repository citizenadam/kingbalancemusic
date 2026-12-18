package main

// Shared JSON contracts between the Go server and the Rust/egui WASM client.
// The Rust side derives serde with #[serde(rename_all = "camelCase")], so every
// field name here is lowerCamelCase; Rust-only structs stay snake_case.

type Condition struct {
	Caption         string  `json:"caption"`
	Lyrics          string  `json:"lyrics"`
	DurationSeconds float64 `json:"durationSeconds"`
	BPM             int     `json:"bpm"`
	TimeSignature   string  `json:"timesignature"`
	KeyScale        string  `json:"keyscale"`
	VocalLanguage   string  `json:"vocalLanguage"`
	CaptionSource   string  `json:"captionSource"`
}

// LMRecipe is one stage's language-model sampling recipe.
type LMRecipe struct {
	Temperature float64 `json:"temperature"`
	TopK        int     `json:"topK"`
	TopP        float64 `json:"topP"`
	Penalty     float64 `json:"penalty"`
	Window      int     `json:"window"`
}

// SamplingRequest holds per-stage overrides; nil stages keep the backend defaults.
type SamplingRequest struct {
	Plan  *LMRecipe `json:"plan,omitempty"`
	ABC   *LMRecipe `json:"abc,omitempty"`
	Music *LMRecipe `json:"music,omitempty"`
}

// RuntimeInfo records the environment the inference process actually ran with.
type RuntimeInfo struct {
	DecoderDtype   string `json:"decoderDtype"`
	CompileMode    string `json:"compileMode"`
	EncoderBits    int    `json:"encoderBits"`
	LowVRAM        bool   `json:"lowVram"`
	Precision      string `json:"precision"`
	Attention      string `json:"attention"`
	KernelFlags    string `json:"kernelFlags"`
	OffloadMode    string `json:"offloadMode"`
	CausalConv1dFn bool   `json:"causalConv1d"`
}

// ExecutedParams is immutable provenance: what the inference process really did,
// read from generation_manifest.json, never from the active draft form.
type ExecutedParams struct {
	ModelPath        string              `json:"modelPath"`
	LMSeed           int64               `json:"lmSeed"`
	DiTSeed          int64               `json:"ditSeed"`
	Sampler          string              `json:"sampler"`
	Steps            int                 `json:"steps"`
	MaxDurationS     float64             `json:"maxDurationS"`
	ActualDurationS  float64             `json:"actualDurationS"`
	PlanSource       string              `json:"planSource"`
	Tokens           int                 `json:"tokens"`
	TimingsMs        map[string]float64  `json:"timingsMs"`
	Gain             float64             `json:"gain"`
	LUFS             *float64            `json:"lufs,omitempty"`
	LoudnessTarget   *float64            `json:"loudnessTarget,omitempty"`
	GPUMemPeakMB     int                 `json:"gpuMemPeakMb"`
	Warnings         []string            `json:"warnings"`
	Caption          string              `json:"caption"`
	PlannedCaption   string              `json:"plannedCaption"`
	BPM              *int                `json:"bpm,omitempty"`
	KeyScale         string              `json:"keyscale"`
	TimeSignature    string              `json:"timesignature"`
	VocalLanguage    string              `json:"vocalLanguage"`
	PlannedDurationS float64             `json:"plannedDurationS"`
	Guidance         float64             `json:"guidance"`
	Shift            *float64            `json:"shift,omitempty"`
	Context          int                 `json:"context"`
	MaxMusicTokens   int                 `json:"maxMusicTokens"`
	UsePlan          bool                `json:"usePlan"`
	UseABC           bool                `json:"useAbc"`
	MaxABCTokens     int                 `json:"maxAbcTokens"`
	Sampling         map[string]LMRecipe `json:"sampling"`
	Runtime          RuntimeInfo         `json:"runtime"`
	CachedTokens     bool                `json:"cachedTokens"`
	GDNBackend       string              `json:"gdnBackend"`
	ConvBackend      string              `json:"convBackend"`
	NFE              int                 `json:"nfe"`
	Extra            map[string]any      `json:"extra,omitempty"`
}

// PlanInfo is the language model's planned metadata for a song.
type PlanInfo struct {
	PlanText        string            `json:"planText"`
	Caption         string            `json:"caption"`
	PlannedCaption  string            `json:"plannedCaption"`
	BPM             *int              `json:"bpm,omitempty"`
	KeyScale        string            `json:"keyscale"`
	TimeSignature   string            `json:"timesignature"`
	VocalLanguage   string            `json:"vocalLanguage"`
	DurationSeconds float64           `json:"durationSeconds"`
	CaptionSource   string            `json:"captionSource"`
	UserCaption     string            `json:"userCaption"`
	Lyrics          string            `json:"lyrics"`
	LMSeed          int64             `json:"lmSeed"`
	Meta            map[string]string `json:"meta,omitempty"`
}

type Job struct {
	ID               string           `json:"id"`
	State            string           `json:"state"`
	Stage            string           `json:"stage"`
	StageDetail      string           `json:"stageDetail"`
	StageIndex       int              `json:"stageIndex"`
	Caption          string           `json:"caption"`
	Lyrics           string           `json:"lyrics"`
	Seed             int64            `json:"seed"`
	DiTSeed          int64            `json:"ditSeed"`
	Sampling         *SamplingRequest `json:"sampling,omitempty"`
	DiTSteps         int              `json:"ditSteps"`
	DiTSampler       string           `json:"ditSampler"`
	DiTShift         *float64         `json:"ditShift,omitempty"`
	Guidance         *float64         `json:"guidance,omitempty"`
	NegativeCaption  string           `json:"negativeCaption,omitempty"`
	ReferenceAudio   string           `json:"referenceAudio,omitempty"`
	LoudnessTarget   *float64         `json:"loudnessTarget,omitempty"`
	Context          int              `json:"context"`
	MaxDuration      float64          `json:"maxDuration"`
	MaxMusicTokens   int              `json:"maxMusicTokens"`
	MaxABCTokens     int              `json:"maxAbcTokens"`
	UsePlan          bool             `json:"usePlan"`
	UseABC           bool             `json:"useAbc"`
	MusicTemperature *float64         `json:"musicTemperature,omitempty"`
	Precision        string           `json:"precision,omitempty"`
	Attention        string           `json:"attention,omitempty"`
	KernelFlags      string           `json:"kernelFlags,omitempty"`
	OffloadMode      string           `json:"offloadMode,omitempty"`
	RerenderOf       string           `json:"rerenderOf"`
	ParentOf         string           `json:"parentOf"`
	PlanOnly         bool             `json:"planOnly"`
	PlanAction       string           `json:"planAction"`
	CreatedAt        string           `json:"createdAt"`
	StartedAt        string           `json:"startedAt"`
	FinishedAt       string           `json:"finishedAt"`
	Error            string           `json:"error"`
	DurationSeconds  float64          `json:"durationSeconds"`
	MusicTokens      int              `json:"musicTokens"`
	WavGain          float64          `json:"wavGain"`
	LUFS             *float64         `json:"lufs,omitempty"`
	LMSeconds        float64          `json:"lmSeconds"`
	DiTSeconds       float64          `json:"ditSeconds"`
	TotalSeconds     float64          `json:"totalSeconds"`
	ElapsedSeconds   float64          `json:"elapsedSeconds"`
	Executed         *ExecutedParams  `json:"executed,omitempty"`
	Condition        *Condition       `json:"condition,omitempty"`
	Plan             *PlanInfo        `json:"plan,omitempty"`
	HasAudio         bool             `json:"hasAudio"`
	HasTokens        bool             `json:"hasTokens"`
	HasPlan          bool             `json:"hasPlan"`
	ModelPath        string           `json:"modelPath"`
}

type JobDetail struct {
	Job
	LogTail []string `json:"logTail"`
}

type GPUStatus struct {
	OK         bool   `json:"ok"`
	Name       string `json:"name"`
	UtilPct    int    `json:"utilPct"`
	MemUsedMB  int    `json:"memUsedMb"`
	MemTotalMB int    `json:"memTotalMb"`
}

// ModelInfo is one selectable model directory served by this studio.
type ModelInfo struct {
	ID              string `json:"id"`
	Path            string `json:"path"`
	Ready           bool   `json:"ready"`
	Repo            string `json:"repo"`
	DownloadState   string `json:"downloadState"`
	DownloadedBytes int64  `json:"downloadedBytes"`
	ExpectedBytes   int64  `json:"expectedBytes"`
	DownloadMessage string `json:"downloadMessage"`
}

type BackendWarning struct {
	ID     string `json:"id"`
	Level  string `json:"level"`
	Title  string `json:"title"`
	Detail string `json:"detail"`
}

// RuntimeCaps is what this machine's inference stack can actually do.
type RuntimeCaps struct {
	CausalConv1d             bool     `json:"causalConv1d"`
	FlashAttn                bool     `json:"flashAttn"`
	Triton                   bool     `json:"triton"`
	DefaultShift             float64  `json:"defaultShift"`
	DefaultCFGScale          float64  `json:"defaultCfgScale"`
	SupportedSamplers        []string `json:"supportedSamplers"`
	GuidanceSupported        bool     `json:"guidanceSupported"`
	NegativeCaptionSupported bool     `json:"negativeCaptionSupported"`
	ReferenceAudioSupported  bool     `json:"referenceAudioSupported"`
}

type Defaults struct {
	Seed           int64               `json:"seed"`
	DiTSeed        int64               `json:"ditSeed"`
	Sampling       map[string]LMRecipe `json:"sampling"`
	DiTSteps       int                 `json:"ditSteps"`
	DiTSampler     string              `json:"ditSampler"`
	MaxDuration    float64             `json:"maxDuration"`
	MaxMusicTokens int                 `json:"maxMusicTokens"`
	Context        int                 `json:"context"`
	UsePlan        bool                `json:"usePlan"`
	UseABC         bool                `json:"useAbc"`
	LoudnessTarget float64             `json:"loudnessTarget"`
	DiTShift       float64             `json:"ditShift"`
	Model          string              `json:"model"`
}

type Status struct {
	ModelReady   bool             `json:"modelReady"`
	ModelDir     string           `json:"modelDir"`
	PythonPath   string           `json:"pythonPath"`
	PythonOK     bool             `json:"pythonOk"`
	GPU          GPUStatus        `json:"gpu"`
	Busy         bool             `json:"busy"`
	ActiveJobID  string           `json:"activeJobId"`
	QueueDepth   int              `json:"queueDepth"`
	Concurrency  int              `json:"concurrency"`
	GPUPaused    bool             `json:"gpuPaused"`
	Models       []ModelInfo      `json:"models"`
	DefaultModel string           `json:"defaultModel"`
	Defaults     Defaults         `json:"defaults"`
	Warnings     []BackendWarning `json:"warnings"`
	Runtime      RuntimeCaps      `json:"runtime"`
}

type JobsResponse struct {
	Jobs []Job `json:"jobs"`
}

type QueueResponse struct {
	Active      *Job  `json:"active,omitempty"`
	Pending     []Job `json:"pending"`
	Concurrency int   `json:"concurrency"`
}

type GenerateRequest struct {
	Caption          string           `json:"caption"`
	Lyrics           string           `json:"lyrics"`
	Seed             *int64           `json:"seed,omitempty"`
	DiTSeed          *int64           `json:"ditSeed,omitempty"`
	Sampling         *SamplingRequest `json:"sampling,omitempty"`
	DiTSteps         *int             `json:"ditSteps,omitempty"`
	DiTSampler       string           `json:"ditSampler,omitempty"`
	DiTShift         *float64         `json:"ditShift,omitempty"`
	Guidance         *float64         `json:"guidance,omitempty"`
	NegativeCaption  string           `json:"negativeCaption,omitempty"`
	ReferenceAudio   string           `json:"referenceAudio,omitempty"`
	LoudnessTarget   *float64         `json:"loudnessTarget,omitempty"`
	Context          *int             `json:"context,omitempty"`
	MaxDuration      *float64         `json:"maxDuration,omitempty"`
	MaxMusicTokens   *int             `json:"maxMusicTokens,omitempty"`
	MaxABCTokens     *int             `json:"maxAbcTokens,omitempty"`
	UsePlan          *bool            `json:"usePlan,omitempty"`
	UseABC           *bool            `json:"useAbc,omitempty"`
	MusicTemperature *float64         `json:"musicTemperature,omitempty"`
	Precision        string           `json:"precision,omitempty"`
	Attention        string           `json:"attention,omitempty"`
	KernelFlags      string           `json:"kernelFlags,omitempty"`
	OffloadMode      string           `json:"offloadMode,omitempty"`
	Model            string           `json:"model,omitempty"`
}

type RerenderRequest struct {
	DiTSteps       *int     `json:"ditSteps,omitempty"`
	DiTSampler     string   `json:"ditSampler,omitempty"`
	DiTSeed        *int64   `json:"ditSeed,omitempty"`
	DiTShift       *float64 `json:"ditShift,omitempty"`
	LoudnessTarget *float64 `json:"loudnessTarget,omitempty"`
}

// PlanRequest starts a plan-only (CoT) job.
type PlanRequest struct {
	Caption     string           `json:"caption"`
	Lyrics      string           `json:"lyrics"`
	Seed        *int64           `json:"seed,omitempty"`
	Sampling    *SamplingRequest `json:"sampling,omitempty"`
	MaxDuration *float64         `json:"maxDuration,omitempty"`
	UsePlan     *bool            `json:"usePlan,omitempty"`
	Context     *int             `json:"context,omitempty"`
	Model       string           `json:"model,omitempty"`
}

// PlanResult is the editable plan returned by GET /api/jobs/{id}/plan.
type PlanResult struct {
	JobID           string            `json:"jobId"`
	PlanText        string            `json:"planText"`
	Caption         string            `json:"caption"`
	PlannedCaption  string            `json:"plannedCaption"`
	BPM             *int              `json:"bpm,omitempty"`
	KeyScale        string            `json:"keyscale"`
	TimeSignature   string            `json:"timesignature"`
	VocalLanguage   string            `json:"vocalLanguage"`
	DurationSeconds float64           `json:"durationSeconds"`
	CaptionSource   string            `json:"captionSource"`
	UserCaption     string            `json:"userCaption"`
	Lyrics          string            `json:"lyrics"`
	LMSeed          int64             `json:"lmSeed"`
	Meta            map[string]string `json:"meta,omitempty"`
}

// RenderPlanRequest renders audio from an edited plan without re-running the LM.
type RenderPlanRequest struct {
	Plan           *PlanResult `json:"plan"`
	DiTSteps       *int        `json:"ditSteps,omitempty"`
	DiTSampler     string      `json:"ditSampler,omitempty"`
	DiTSeed        *int64      `json:"ditSeed,omitempty"`
	DiTShift       *float64    `json:"ditShift,omitempty"`
	LoudnessTarget *float64    `json:"loudnessTarget,omitempty"`
	Model          string      `json:"model,omitempty"`
}

type Waveform struct {
	SampleRate      int       `json:"sampleRate"`
	DurationSeconds float64   `json:"durationSeconds"`
	Peaks           []float32 `json:"peaks"`
}

// ClipMarkers are sample offsets of clipped runs and silent regions.
type ClipMarkers struct {
	SampleRate int          `json:"sampleRate"`
	Clips      []float64    `json:"clips"`
	Silences   [][2]float64 `json:"silences"`
}

type Preset struct {
	Name    string          `json:"name"`
	Request GenerateRequest `json:"request"`
}

type PresetsResponse struct {
	Presets []Preset `json:"presets"`
}

type PresetRequest struct {
	Name    string          `json:"name"`
	Request GenerateRequest `json:"request"`
}

type ErrorResponse struct {
	Error string `json:"error"`
}
