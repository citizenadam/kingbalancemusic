//! WAV parsing, waveform peak buckets and clip/silence markers.
//! Port of the previous Go `media.go`.

use std::fs;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::types::{ClipMarkers, Waveform};

const CLIP_THRESHOLD: f32 = 0.9985;
const SILENT_WINDOW: f64 = 0.25;
const SILENT_PEAK: f32 = 0.002;
const MIN_SILENCE_SECS: f64 = 0.75;

pub struct WavInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits: u16,
    pub frames: u64,
    pub data_offset: u64,
    pub data_size: u64,
}

fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Walks RIFF chunks from a reader, capturing fmt and the data chunk location.
pub fn parse_wav_chunks<R: Read>(r: &mut R) -> io::Result<WavInfo> {
    let mut head = [0u8; 12];
    r.read_exact(&mut head)?;
    if &head[0..4] != b"RIFF" || &head[8..12] != b"WAVE" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a RIFF/WAVE file",
        ));
    }
    let mut info = WavInfo {
        sample_rate: 0,
        channels: 0,
        bits: 0,
        frames: 0,
        data_offset: 0,
        data_size: 0,
    };
    let (mut have_fmt, mut have_data) = (false, false);
    let mut offset: u64 = 12;
    let mut chunk_head = [0u8; 8];
    while !(have_fmt && have_data) {
        if r.read_exact(&mut chunk_head).is_err() {
            break;
        }
        let size = read_u32(&chunk_head, 4) as u64;
        let body_start = offset + 8;
        let mut consumed = false;
        if &chunk_head[0..4] == b"fmt " {
            let mut b = vec![0u8; size as usize];
            r.read_exact(&mut b)?;
            consumed = true;
            if size < 16 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "short fmt chunk",
                ));
            }
            let format = read_u16(&b, 0);
            if format != 1 && format != 3 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unsupported WAV encoding",
                ));
            }
            info.channels = read_u16(&b, 2);
            info.sample_rate = read_u32(&b, 4);
            info.bits = read_u16(&b, 14);
            have_fmt = true;
        } else if &chunk_head[0..4] == b"data" {
            info.data_offset = body_start;
            info.data_size = size;
            have_data = true;
            consumed = true;
        }
        if !consumed {
            let skipped = io::copy(&mut r.by_ref().take(size), &mut io::sink())?;
            if skipped != size {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated WAV chunk",
                ));
            }
            if size % 2 == 1 {
                io::copy(&mut r.by_ref().take(1), &mut io::sink())?;
            }
        }
        offset = body_start + size + size % 2;
    }
    if !have_fmt || !have_data {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "missing fmt or data chunk",
        ));
    }
    if info.channels < 1 || info.channels > 8 || info.sample_rate == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid WAV format",
        ));
    }
    if info.bits / 8 == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid WAV bit depth",
        ));
    }
    info.frames = info.data_size / (u64::from(info.bits / 8) * u64::from(info.channels));
    Ok(info)
}

/// Parses only the header, leaving the file stream free.
pub fn read_wav_header(path: &Path) -> io::Result<WavInfo> {
    let mut f = fs::File::open(path)?;
    parse_wav_chunks(&mut f)
}

fn sample_at(data: &[u8], off: usize, bits: u16) -> f32 {
    match bits {
        16 => {
            let v = i16::from_le_bytes([data[off], data[off + 1]]);
            f32::from(v) / 32768.0
        }
        24 => {
            let b = &data[off..off + 3];
            let mut v = i32::from(b[0]) | i32::from(b[1]) << 8 | i32::from(b[2]) << 16;
            if v & 0x800000 != 0 {
                v |= !0xFFFFFF;
            }
            v as f32 / 8388608.0
        }
        32 => {
            let v = i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            v as f32 / 2147483648.0
        }
        _ => 0.0,
    }
}

pub fn waveform_from_wav(path: &Path, buckets: usize) -> io::Result<Waveform> {
    let (mins, maxs, rate, dur) = minmax_peaks(path, buckets)?;
    let peaks = maxs
        .iter()
        .zip(mins.iter())
        .map(|(mx, mn)| (*mx).max(mn.abs()))
        .collect();
    Ok(Waveform {
        sample_rate: rate,
        duration_seconds: dur,
        peaks,
    })
}

/// Waveform of a partially committed float32 stereo stream (48 kHz).
/// Reads only the first `frames * 8` bytes; non-finite values count as zero.
pub fn waveform_from_f32(
    path: &Path,
    buckets: usize,
    max_samples: Option<u64>,
) -> io::Result<Waveform> {
    let len = fs::metadata(path)?.len();
    let file_frames = len / 8;
    let frames = match max_samples {
        Some(n) => file_frames.min(n),
        None => file_frames,
    };
    let buckets = if buckets == 0 { 600 } else { buckets.min(4096) };
    let mut peaks = vec![0f32; buckets];
    if frames == 0 {
        return Ok(Waveform {
            sample_rate: 48_000,
            duration_seconds: 0.0,
            peaks,
        });
    }
    let f = fs::File::open(path)?;
    let mut reader = BufReader::with_capacity(8 * 4096, f);
    let mut buf = vec![0u8; 8 * 4096];
    let mut carry: Vec<u8> = Vec::new();
    let mut frame: u64 = 0;
    while frame < frames {
        let want = ((frames - frame).min(4096) as usize) * 8;
        let n = reader.read(&mut buf[..want])?;
        if n == 0 {
            break;
        }
        carry.extend_from_slice(&buf[..n]);
        let readable = carry.len() / 8;
        for i in 0..readable {
            if frame >= frames {
                break;
            }
            let base = i * 8;
            let l = f32::from_le_bytes([
                carry[base],
                carry[base + 1],
                carry[base + 2],
                carry[base + 3],
            ])
            .abs();
            let r = f32::from_le_bytes([
                carry[base + 4],
                carry[base + 5],
                carry[base + 6],
                carry[base + 7],
            ])
            .abs();
            let peak =
                (if l.is_finite() { l } else { 0.0 }).max(if r.is_finite() { r } else { 0.0 });
            let b = (((frame * buckets as u64) / frames) as usize).min(buckets - 1);
            if peak > peaks[b] {
                peaks[b] = peak.min(1.0);
            }
            frame += 1;
        }
        carry.drain(0..readable * 8);
    }
    Ok(Waveform {
        sample_rate: 48_000,
        duration_seconds: frames as f64 / 48_000.0,
        peaks,
    })
}

/// Per-bucket (min,max) for a dense waveform, computed in one streaming pass.
pub fn minmax_peaks(path: &Path, buckets: usize) -> io::Result<(Vec<f32>, Vec<f32>, i32, f64)> {
    let info = read_wav_header(path)?;
    let buckets = if buckets == 0 { 600 } else { buckets.min(4096) };
    let mut mins = vec![0f32; buckets];
    let mut maxs = vec![0f32; buckets];
    if info.frames == 0 {
        return Ok((mins, maxs, info.sample_rate as i32, 0.0));
    }
    let bytes_per_sample = usize::from(info.bits / 8);
    let frame_size = bytes_per_sample * usize::from(info.channels);
    let mut f = fs::File::open(path)?;
    f.seek(SeekFrom::Start(info.data_offset))?;
    let mut reader = BufReader::with_capacity(frame_size * 8192, f);
    let mut buf = vec![0u8; frame_size * 4096];
    let mut carry: Vec<u8> = Vec::new();
    let mut frame: u64 = 0;
    let frames = info.frames;
    while frame < frames {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        carry.extend_from_slice(&buf[..n]);
        let readable = carry.len() / frame_size;
        for i in 0..readable {
            if frame >= frames {
                break;
            }
            let base = i * frame_size;
            let mut peak = 0f32;
            for c in 0..usize::from(info.channels) {
                let v = sample_at(&carry, base + c * bytes_per_sample, info.bits).abs();
                if v > peak {
                    peak = v;
                }
            }
            let b = ((frame * buckets as u64) / frames) as usize;
            let b = b.min(buckets - 1);
            if peak > maxs[b] {
                maxs[b] = peak;
            }
            if -peak < mins[b] {
                mins[b] = -peak;
            }
            frame += 1;
        }
        carry.drain(0..readable * frame_size);
    }
    Ok((
        mins,
        maxs,
        info.sample_rate as i32,
        frames as f64 / f64::from(info.sample_rate),
    ))
}

/// Clip and silence markers for a partially committed float32 stereo stream (48 kHz).
pub fn clip_markers_from_f32(path: &Path) -> io::Result<ClipMarkers> {
    let len = fs::metadata(path)?.len();
    let frames = len / 8;
    let sample_rate = 48_000u32;
    let mut out = ClipMarkers {
        sample_rate: sample_rate as i32,
        clips: Vec::new(),
        silences: Vec::new(),
    };
    if frames == 0 {
        return Ok(out);
    }
    let secs = |n: u64| n as f64 / f64::from(sample_rate);
    let f = fs::File::open(path)?;
    let mut reader = BufReader::with_capacity(8 * 4096, f);
    let mut buf = vec![0u8; 8 * 4096];
    let mut carry: Vec<u8> = Vec::new();
    let window_frames = ((f64::from(sample_rate) * SILENT_WINDOW) as u64).max(1);
    let mut frame: u64 = 0;
    let mut in_clip = false;
    let mut silent_start: i64 = -1;
    let mut window_peak = 0f32;
    let mut window_count = 0u64;
    let mut window_start_frame = 0u64;
    while frame < frames {
        let want = ((frames - frame).min(4096) as usize) * 8;
        let n = reader.read(&mut buf[..want])?;
        if n == 0 {
            break;
        }
        carry.extend_from_slice(&buf[..n]);
        let readable = carry.len() / 8;
        for i in 0..readable {
            if frame >= frames {
                break;
            }
            let base = i * 8;
            let l = f32::from_le_bytes([
                carry[base],
                carry[base + 1],
                carry[base + 2],
                carry[base + 3],
            ])
            .abs();
            let r = f32::from_le_bytes([
                carry[base + 4],
                carry[base + 5],
                carry[base + 6],
                carry[base + 7],
            ])
            .abs();
            let peak =
                (if l.is_finite() { l } else { 0.0 }).max(if r.is_finite() { r } else { 0.0 });
            if peak > window_peak {
                window_peak = peak;
            }
            if peak >= CLIP_THRESHOLD {
                if !in_clip {
                    out.clips.push(secs(frame));
                    in_clip = true;
                }
            } else {
                in_clip = false;
            }
            window_count += 1;
            frame += 1;
            if window_count >= window_frames {
                if window_peak < SILENT_PEAK {
                    if silent_start < 0 {
                        silent_start = window_start_frame as i64;
                    }
                } else if silent_start >= 0 {
                    let start = silent_start as u64;
                    if secs(window_start_frame + window_count - start) >= MIN_SILENCE_SECS {
                        out.silences
                            .push([secs(start), secs(window_start_frame + window_count)]);
                    }
                    silent_start = -1;
                }
                window_peak = 0.0;
                window_count = 0;
                window_start_frame = frame;
            }
        }
        carry.drain(0..readable * 8);
    }
    if window_count > 0 {
        let end = window_start_frame + window_count;
        if window_peak < SILENT_PEAK {
            if silent_start < 0 {
                silent_start = window_start_frame as i64;
            }
        } else if silent_start >= 0 {
            let start = silent_start as u64;
            if secs(end - start) >= MIN_SILENCE_SECS {
                out.silences.push([secs(start), secs(end)]);
            }
            silent_start = -1;
        }
    }
    if silent_start >= 0 && secs(frame - silent_start as u64) >= MIN_SILENCE_SECS {
        out.silences.push([secs(silent_start as u64), secs(frame)]);
    }
    Ok(out)
}

/// Finds clipped runs (start seconds) and silent regions in one streaming pass.
pub fn clip_markers(path: &Path) -> io::Result<ClipMarkers> {
    let info = read_wav_header(path)?;
    let mut out = ClipMarkers {
        sample_rate: info.sample_rate as i32,
        clips: Vec::new(),
        silences: Vec::new(),
    };
    if info.frames == 0 {
        return Ok(out);
    }

    let mut f = fs::File::open(path)?;
    f.seek(SeekFrom::Start(info.data_offset))?;
    let bytes_per_sample = usize::from(info.bits / 8);
    let frame_size = bytes_per_sample * usize::from(info.channels);
    let window_frames = ((f64::from(info.sample_rate) * SILENT_WINDOW) as usize).max(1);
    let mut reader = BufReader::with_capacity(frame_size * 8192, f);
    let mut buf = vec![0u8; frame_size * 4096];
    let mut carry: Vec<u8> = Vec::new();
    let mut frame: u64 = 0;
    let mut in_clip = false;
    let mut silent_start: i64 = -1;
    let mut window_peak = 0f32;
    let mut window_count = 0usize;
    let frames = info.frames;
    let sample_rate = info.sample_rate;
    let secs = |n: u64| n as f64 / f64::from(sample_rate);

    fn flush_window(
        end: u64,
        out: &mut ClipMarkers,
        silent_start: &mut i64,
        window_peak: &mut f32,
        window_count: &mut usize,
        sample_rate: u32,
    ) {
        let secs = |n: u64| n as f64 / f64::from(sample_rate);
        if *window_peak < SILENT_PEAK {
            if *silent_start < 0 {
                *silent_start = end as i64 - *window_count as i64;
            }
        } else if *silent_start >= 0 {
            let start = *silent_start as u64;
            if secs(end - start) >= MIN_SILENCE_SECS {
                out.silences.push([secs(start), secs(end)]);
            }
            *silent_start = -1;
        }
        *window_peak = 0.0;
        *window_count = 0;
    }

    while frame < frames {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        carry.extend_from_slice(&buf[..n]);
        let readable = carry.len() / frame_size;
        for i in 0..readable {
            if frame >= frames {
                break;
            }
            let base = i * frame_size;
            let mut peak = 0f32;
            for c in 0..usize::from(info.channels) {
                let v = sample_at(&carry, base + c * bytes_per_sample, info.bits).abs();
                if v > peak {
                    peak = v;
                }
            }
            if peak > window_peak {
                window_peak = peak;
            }
            if peak >= CLIP_THRESHOLD {
                if !in_clip {
                    out.clips.push(secs(frame));
                    in_clip = true;
                }
            } else {
                in_clip = false;
            }
            window_count += 1;
            frame += 1;
            if window_count >= window_frames {
                flush_window(
                    frame,
                    &mut out,
                    &mut silent_start,
                    &mut window_peak,
                    &mut window_count,
                    sample_rate,
                );
            }
        }
        carry.drain(0..readable * frame_size);
    }
    if window_count > 0 {
        flush_window(
            frame,
            &mut out,
            &mut silent_start,
            &mut window_peak,
            &mut window_count,
            sample_rate,
        );
    }
    if silent_start >= 0 && secs(frame - silent_start as u64) >= MIN_SILENCE_SECS {
        out.silences.push([secs(silent_start as u64), secs(frame)]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_test_wav(path: &Path, frames: usize, channels: u16, bits: u16) {
        let bytes_per_sample = usize::from(bits / 8);
        let data_size = frames * usize::from(channels) * bytes_per_sample;
        let mut buf = vec![0u8; 44 + data_size];
        buf[0..4].copy_from_slice(b"RIFF");
        buf[4..8].copy_from_slice(&((36 + data_size) as u32).to_le_bytes());
        buf[8..12].copy_from_slice(b"WAVE");
        buf[12..16].copy_from_slice(b"fmt ");
        buf[16..20].copy_from_slice(&16u32.to_le_bytes());
        buf[20..22].copy_from_slice(&1u16.to_le_bytes());
        buf[22..24].copy_from_slice(&channels.to_le_bytes());
        buf[24..28].copy_from_slice(&48000u32.to_le_bytes());
        buf[28..32].copy_from_slice(
            &(48000 * u32::from(channels) * bytes_per_sample as u32).to_le_bytes(),
        );
        buf[32..34].copy_from_slice(
            &((u32::from(channels) * bytes_per_sample as u32) as u16).to_le_bytes(),
        );
        buf[34..36].copy_from_slice(&bits.to_le_bytes());
        buf[36..40].copy_from_slice(b"data");
        buf[40..44].copy_from_slice(&(data_size as u32).to_le_bytes());
        let mut off = 44;
        for f in 0..frames {
            let amp = (f as f64 * 0.05).sin();
            for _ in 0..channels {
                if bits == 24 {
                    let v = (amp * 0.5 * 8388607.0) as i32;
                    let u = (v as u32) & 0xFFFFFF;
                    buf[off] = u as u8;
                    buf[off + 1] = (u >> 8) as u8;
                    buf[off + 2] = (u >> 16) as u8;
                }
                off += bytes_per_sample;
            }
        }
        std::fs::write(path, buf).expect("write wav");
    }

    #[test]
    fn waveform_24bit_stereo() {
        let dir = std::env::temp_dir().join(format!("kb-wf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("song.wav");
        write_test_wav(&path, 4800, 2, 24);
        let wf = waveform_from_wav(&path, 100).expect("waveform");
        assert_eq!(wf.sample_rate, 48000);
        assert!(
            (wf.duration_seconds - 0.1).abs() < 1e-6,
            "duration = {}",
            wf.duration_seconds
        );
        assert_eq!(wf.peaks.len(), 100);
        let max_peak = wf.peaks.iter().fold(0f32, |a, b| a.max(*b));
        assert!((0.3..=0.6).contains(&max_peak), "max peak = {max_peak}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn waveform_from_f32_grows_with_committed_prefix() {
        let dir = std::env::temp_dir().join(format!("kb-wf32-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stream.f32");
        let mut bytes = Vec::new();
        for f in 0..4800u32 {
            let amp = ((f as f64) * 0.05).sin() as f32 * 0.5;
            bytes.extend_from_slice(&amp.to_le_bytes());
            bytes.extend_from_slice(&amp.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();
        let full = waveform_from_f32(&path, 100, None).expect("full waveform");
        assert_eq!(full.sample_rate, 48_000);
        assert!((full.duration_seconds - 0.1).abs() < 1e-6);
        assert_eq!(full.peaks.len(), 100);
        let partial = waveform_from_f32(&path, 100, Some(2400)).expect("partial waveform");
        assert!((partial.duration_seconds - 0.05).abs() < 1e-6);
        let max_partial = partial.peaks.iter().fold(0f32, |a, b| a.max(*b));
        assert!(
            (0.3..=0.6).contains(&max_partial),
            "max peak = {max_partial}"
        );
        let empty = waveform_from_f32(&path, 100, Some(0)).expect("empty waveform");
        assert_eq!(empty.duration_seconds, 0.0);
        assert!(empty.peaks.iter().all(|p| *p == 0.0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn waveform_rejects_non_wav() {
        let dir = std::env::temp_dir().join(format!("kb-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.wav");
        std::fs::write(&path, b"not a wav").unwrap();
        assert!(waveform_from_wav(&path, 10).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
