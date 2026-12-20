// Browser audio playback via a detached HtmlAudioElement (no DOM UI).
pub struct AudioPlayer {
    #[cfg(target_arch = "wasm32")]
    el: Option<web_sys::HtmlAudioElement>,
    pub current_id: Option<String>,
    /// Committed media length the loaded HTML audio element was created against.
    snapshot_committed: f64,
    /// True when the element points at the mastered final WAV (not a live snapshot).
    loaded_final: bool,
}

impl AudioPlayer {
    pub fn new() -> Self {
        Self {
            #[cfg(target_arch = "wasm32")]
            el: None,
            current_id: None,
            snapshot_committed: 0.0,
            loaded_final: false,
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn load_url(&mut self, id: &str, url: String, seconds: f64, play: bool) {
        if let Some(old) = &self.el {
            let _ = old.pause();
        }
        if let Ok(el) = web_sys::HtmlAudioElement::new_with_src(&url) {
            if seconds > 0.0 {
                let _ = el.set_current_time(seconds);
            }
            if play {
                let _ = el.play();
            }
            self.el = Some(el);
            self.current_id = Some(id.to_string());
        }
    }

    /// Record which media length/state the freshly loaded element corresponds to.
    pub fn set_stream_info(&mut self, id: &str, committed: f64, final_flag: bool) {
        if self.current_id.as_deref() == Some(id) {
            self.snapshot_committed = committed;
            self.loaded_final = final_flag;
        }
    }

    pub fn snapshot_committed(&self, id: &str) -> f64 {
        if self.current_id.as_deref() == Some(id) {
            self.snapshot_committed
        } else {
            0.0
        }
    }

    pub fn is_final(&self, id: &str) -> bool {
        self.current_id.as_deref() == Some(id) && self.loaded_final
    }

    pub fn is_ended(&self, id: &str) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            if self.current_id.as_deref() == Some(id) {
                if let Some(el) = &self.el {
                    return el.ended();
                }
            }
        }
        let _ = id;
        false
    }

    /// Reload the provisional live WAV snapshot (grown committed prefix) and continue.
    pub fn reload_live_at(&mut self, id: &str, base: &str, seconds: f64, committed: f64, resume: bool) {
        self.snapshot_committed = committed;
        self.loaded_final = false;
        #[cfg(target_arch = "wasm32")]
        {
            let stamp = web_sys::js_sys::Date::now() as u64;
            let url = format!("{base}/api/jobs/{id}/audio?live={stamp}");
            self.load_url(id, url, seconds, resume);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = (id, base, seconds, resume);
        }
    }

    /// Swap the live element for the mastered WAV while preserving position/playback.
    pub fn switch_to_final(&mut self, id: &str, base: &str, seconds: f64, resume: bool) {
        self.snapshot_committed = seconds;
        self.loaded_final = true;
        #[cfg(target_arch = "wasm32")]
        {
            let stamp = web_sys::js_sys::Date::now() as u64;
            let url = format!("{base}/api/jobs/{id}/audio?final={stamp}");
            self.load_url(id, url, seconds, resume);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = (id, base, seconds, resume);
        }
    }

    pub fn toggle(&mut self, id: &str, base: &str) {
        #[cfg(target_arch = "wasm32")]
        {
            let url = format!("{base}/api/jobs/{id}/audio");
            if self.current_id.as_deref() == Some(id) {
                if let Some(el) = &self.el {
                    if el.paused() {
                        let _ = el.play();
                    } else {
                        let _ = el.pause();
                    }
                }
            } else {
                if let Some(old) = &self.el {
                    let _ = old.pause();
                }
                if let Ok(el) = web_sys::HtmlAudioElement::new_with_src(&url) {
                    let _ = el.play();
                    self.el = Some(el);
                    self.current_id = Some(id.to_string());
                    self.snapshot_committed = 0.0;
                    self.loaded_final = false;
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = (id, base);
        }
    }

    pub fn is_playing(&self, id: &str) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            if self.current_id.as_deref() == Some(id) {
                if let Some(el) = &self.el {
                    return !el.paused();
                }
            }
        }
        let _ = id;
        false
    }

    pub fn position(&self, id: &str) -> f64 {
        #[cfg(target_arch = "wasm32")]
        {
            if self.current_id.as_deref() == Some(id) {
                if let Some(el) = &self.el {
                    return el.current_time();
                }
            }
        }
        let _ = id;
        0.0
    }

    /// Whether this song is the one loaded in the audio element.
    pub fn loaded(&self, id: &str) -> bool {
        self.current_id.as_deref() == Some(id)
    }

    pub fn seek(&mut self, id: &str, seconds: f64) {
        #[cfg(target_arch = "wasm32")]
        {
            if self.current_id.as_deref() == Some(id) {
                if let Some(el) = &self.el {
                    let _ = el.set_current_time(seconds.max(0.0));
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = (id, seconds);
        }
    }

    pub fn pause(&mut self, id: &str) {
        #[cfg(target_arch = "wasm32")]
        {
            if self.current_id.as_deref() == Some(id) {
                if let Some(el) = &self.el {
                    let _ = el.pause();
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = id;
        }
    }

    /// Seek relative to the playhead, clamped to the song.
    pub fn seek_by(&mut self, id: &str, delta: f64, duration: f64) {
        let pos = (self.position(id) + delta).clamp(0.0, duration.max(0.0));
        self.seek(id, pos);
    }

    pub fn progress(&self, id: &str, duration: f64) -> f32 {
        if duration > 0.0 {
            return (self.position(id) / duration).clamp(0.0, 1.0) as f32;
        }
        0.0
    }
}
