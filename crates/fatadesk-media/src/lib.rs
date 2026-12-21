//! Voice input, screen capture, and physical takeover watch for FataDesk.
//!
//! Privacy defaults are strict:
//! - The microphone is only opened for an explicit push-to-talk recording
//!   (or a WAV file the user supplies); there is no always-listening mode.
//! - Speech-to-text is local by default through a user-installed engine
//!   command. An external transcription endpoint runs only when the caller
//!   explicitly selects it; there is no silent fallback either way.
//! - Screen capture only happens when the caller asks for it, and this
//!   crate never sends the image anywhere. Sending a screenshot to an
//!   external vision model is a separate explicit opt-in in the CLI and
//!   `fatadesk-external`.
//! - The takeover watcher stops the agent when the human moves the mouse
//!   or presses a key, and also honours the emergency-stop file that the
//!   HUD Stop button writes.

use fatadesk_ui::EmergencyStop;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

// ---------------------------------------------------------------------------
// WAV handling
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WavInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub data_bytes: usize,
}

impl WavInfo {
    pub fn duration_seconds(&self) -> f64 {
        let bytes_per_second = self.sample_rate as f64
            * self.channels.max(1) as f64
            * (self.bits_per_sample.max(8) / 8) as f64;
        if bytes_per_second > 0.0 {
            self.data_bytes as f64 / bytes_per_second
        } else {
            0.0
        }
    }
}

/// Parse and validate a RIFF/WAVE byte stream (PCM or IEEE float).
pub fn parse_wav(bytes: &[u8]) -> Result<WavInfo, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".to_string());
    }
    let mut offset = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data_bytes = 0usize;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
        let start = offset + 8;
        let end = start.saturating_add(size).min(bytes.len());
        match id {
            b"fmt " if end - start >= 16 => {
                let format = u16::from_le_bytes(bytes[start..start + 2].try_into().unwrap());
                let channels = u16::from_le_bytes(bytes[start + 2..start + 4].try_into().unwrap());
                let sample_rate =
                    u32::from_le_bytes(bytes[start + 4..start + 8].try_into().unwrap());
                let bits = u16::from_le_bytes(bytes[start + 14..start + 16].try_into().unwrap());
                fmt = Some((format, channels, sample_rate, bits));
            }
            b"data" => data_bytes = end - start,
            _ => {}
        }
        offset = start + size + (size % 2);
    }
    let (format, channels, sample_rate, bits) = fmt.ok_or("WAV file has no fmt chunk")?;
    if format != 1 && format != 3 {
        return Err(format!("unsupported WAV format {format}; PCM or float required"));
    }
    if channels == 0 || sample_rate == 0 || data_bytes == 0 {
        return Err("WAV file has no audio data".to_string());
    }
    Ok(WavInfo {
        sample_rate,
        channels,
        bits_per_sample: bits,
        data_bytes,
    })
}

/// Write a 16-bit mono PCM WAV file (used by the Windows recorder and tests).
pub fn write_wav_pcm16(path: &Path, sample_rate: u32, samples: &[i16]) -> Result<(), String> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(path, out).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// Speech-to-text
// ---------------------------------------------------------------------------

/// How a recorded command is transcribed. `LocalCommand` is the default
/// route: a user-installed local engine (for example a Whisper-family CLI
/// with a model the user chose and licensed themselves). FataDesk does not
/// bundle a speech model; see the README for the honest limits.
/// `External` sends the audio to an OpenAI-compatible transcription
/// endpoint and must be selected explicitly per session.
#[derive(Debug, Clone)]
pub enum SttEngine {
    LocalCommand { command_line: String },
    External { base_url: String, model: String },
}

pub const STT_CMD_ENV: &str = "FATADESK_STT_CMD";
pub const STT_API_KEY_ENV: &str = "FATADESK_STT_API_KEY";

/// Transcribe a WAV file. The local command line may contain `{wav}` and
/// `{locale}` placeholders; without placeholders the WAV path and locale
/// are appended as the last two arguments. The engine must print only the
/// transcript on stdout. A non-zero exit or an empty transcript is an
/// error, never a guessed command.
pub fn transcribe(engine: &SttEngine, wav_path: &Path, locale: &str) -> Result<String, String> {
    let bytes = std::fs::read(wav_path).map_err(|e| format!("cannot read WAV: {e}"))?;
    parse_wav(&bytes)?;
    match engine {
        SttEngine::LocalCommand { command_line } => {
            let wav = wav_path.to_string_lossy().to_string();
            let expanded = command_line
                .replace("{wav}", &wav)
                .replace("{locale}", locale);
            let mut parts = expanded.split_whitespace();
            let program = parts
                .next()
                .ok_or("local speech-to-text command is empty")?;
            let mut args: Vec<String> = parts.map(str::to_string).collect();
            if !command_line.contains("{wav}") {
                args.push(wav);
            }
            if !command_line.contains("{locale}") {
                args.push(locale.to_string());
            }
            // Windows cannot execute .bat/.cmd scripts directly; route
            // them through cmd.exe so batch-file STT engines work there.
            #[cfg(windows)]
            let mut command = if program.to_ascii_lowercase().ends_with(".bat")
                || program.to_ascii_lowercase().ends_with(".cmd")
            {
                let mut cmd = Command::new("cmd");
                cmd.arg("/C").arg(program).args(&args);
                cmd
            } else {
                let mut cmd = Command::new(program);
                cmd.args(&args);
                cmd
            };
            #[cfg(not(windows))]
            let mut command = {
                let mut cmd = Command::new(program);
                cmd.args(&args);
                cmd
            };
            let output = command
                .output()
                .map_err(|e| format!("local speech-to-text engine failed to start: {e}"))?;
            if !output.status.success() {
                return Err(format!(
                    "local speech-to-text engine exited with {}: {}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr).trim()
                ));
            }
            let transcript = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if transcript.is_empty() {
                return Err("local speech-to-text engine returned an empty transcript".into());
            }
            Ok(transcript)
        }
        SttEngine::External { base_url, model } => {
            transcribe_external(base_url, model, &bytes, locale)
        }
    }
}

fn transcribe_external(
    base_url: &str,
    model: &str,
    wav_bytes: &[u8],
    locale: &str,
) -> Result<String, String> {
    let base = base_url.trim().trim_end_matches('/');
    if !(base.starts_with("https://") || base.starts_with("http://")) {
        return Err("external speech-to-text base URL must start with https://".into());
    }
    if model.trim().is_empty() {
        return Err("external speech-to-text model name is empty".into());
    }
    let endpoint = if base.ends_with("/audio/transcriptions") {
        base.to_string()
    } else {
        format!("{base}/audio/transcriptions")
    };
    // Minimal multipart/form-data body: file + model + language.
    let boundary = "fatadesk-stt-boundary-7d1a";
    let mut body: Vec<u8> = Vec::new();
    let mut field = |name: &str, value: &str| {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    };
    field("model", model.trim());
    // Whisper-style endpoints take a bare language code.
    let language = locale.split(['-', '_']).next().unwrap_or("en");
    field("language", language);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
             filename=\"command.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(wav_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(60)))
        .build()
        .into();
    let mut request = agent
        .post(&endpoint)
        .header(
            "Content-Type",
            &format!("multipart/form-data; boundary={boundary}"),
        );
    if let Ok(api_key) = std::env::var(STT_API_KEY_ENV) {
        if !api_key.trim().is_empty() {
            request = request.header("Authorization", &format!("Bearer {}", api_key.trim()));
        }
    }
    let mut response = request
        .send(&body[..])
        .map_err(|e| format!("external speech-to-text request failed: {e}"))?;
    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(format!(
            "external speech-to-text endpoint returned HTTP {status}"
        ));
    }
    let text = response
        .body_mut()
        .with_config()
        .limit(1_000_000)
        .read_to_string()
        .map_err(|e| format!("external speech-to-text response unreadable: {e}"))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|_| "transcription response is not JSON")?;
    let transcript = value
        .get("text")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .ok_or("transcription response has no text")?;
    Ok(transcript.to_string())
}

// ---------------------------------------------------------------------------
// Push-to-talk recording
// ---------------------------------------------------------------------------

/// Record the microphone for `seconds` into a 16 kHz mono WAV file.
/// Linux uses ffmpeg (PulseAudio, then ALSA). Windows uses the native
/// waveIn API. The microphone is open only for this call.
pub fn record_push_to_talk(seconds: u32, out_path: &Path) -> Result<WavInfo, String> {
    if seconds == 0 || seconds > 120 {
        return Err("recording length must be 1..=120 seconds".into());
    }
    #[cfg(target_os = "linux")]
    {
        record_linux(seconds, out_path)
    }
    #[cfg(windows)]
    {
        record_windows(seconds, out_path)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = (seconds, out_path);
        Err("microphone recording is only implemented on Linux and Windows".into())
    }
}

#[cfg(target_os = "linux")]
fn record_linux(seconds: u32, out_path: &Path) -> Result<WavInfo, String> {
    let mut last_error = String::new();
    for (format, device) in [("pulse", "default"), ("alsa", "default")] {
        let status = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                format,
                "-i",
                device,
                "-t",
                &seconds.to_string(),
                "-ar",
                "16000",
                "-ac",
                "1",
            ])
            .arg(out_path)
            .status();
        match status {
            Ok(s) if s.success() => {
                let bytes = std::fs::read(out_path).map_err(|e| e.to_string())?;
                return parse_wav(&bytes);
            }
            Ok(s) => last_error = format!("ffmpeg {format} exited with {s}"),
            Err(e) => last_error = format!("ffmpeg not available: {e}"),
        }
    }
    Err(format!(
        "microphone recording failed ({last_error}); check the microphone, \
         PulseAudio/ALSA, and that ffmpeg is installed, or supply --voice-wav"
    ))
}

#[cfg(windows)]
fn record_windows(seconds: u32, out_path: &Path) -> Result<WavInfo, String> {
    use windows::Win32::Media::Audio::{
        waveInAddBuffer, waveInClose, waveInOpen, waveInPrepareHeader, waveInReset, waveInStart,
        waveInStop, waveInUnprepareHeader, HWAVEIN, WAVEFORMATEX, WAVEHDR, WAVE_FORMAT_PCM,
    };
    const SAMPLE_RATE: u32 = 16_000;
    let total_samples = (SAMPLE_RATE * seconds) as usize;
    let mut buffer = vec![0i16; total_samples];
    let format = WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_PCM as u16,
        nChannels: 1,
        nSamplesPerSec: SAMPLE_RATE,
        nAvgBytesPerSec: SAMPLE_RATE * 2,
        nBlockAlign: 2,
        wBitsPerSample: 16,
        cbSize: 0,
    };
    unsafe {
        let mut handle = HWAVEIN::default();
        // WAVE_MAPPER (0xFFFF_FFFF) = default input device, no callback.
        let rc = waveInOpen(
            Some(&mut handle),
            0xFFFF_FFFF,
            &format,
            0,
            0,
            windows::Win32::Media::Audio::MIDI_WAVE_OPEN_TYPE(0),
        );
        if rc != 0 {
            return Err(format!("waveInOpen failed with code {rc}"));
        }
        let mut header = WAVEHDR {
            lpData: windows::core::PSTR(buffer.as_mut_ptr() as *mut u8),
            dwBufferLength: (total_samples * 2) as u32,
            ..Default::default()
        };
        let cleanup = |handle: HWAVEIN, header: &mut WAVEHDR| {
            let _ = waveInReset(handle);
            let _ = waveInUnprepareHeader(handle, header, std::mem::size_of::<WAVEHDR>() as u32);
            let _ = waveInClose(handle);
        };
        if waveInPrepareHeader(handle, &mut header, std::mem::size_of::<WAVEHDR>() as u32) != 0 {
            let _ = waveInClose(handle);
            return Err("waveInPrepareHeader failed".into());
        }
        if waveInAddBuffer(handle, &mut header, std::mem::size_of::<WAVEHDR>() as u32) != 0
            || waveInStart(handle) != 0
        {
            cleanup(handle, &mut header);
            return Err("waveInStart failed".into());
        }
        std::thread::sleep(Duration::from_millis(u64::from(seconds) * 1000 + 250));
        let _ = waveInStop(handle);
        let recorded_bytes = header.dwBytesRecorded as usize;
        cleanup(handle, &mut header);
        let recorded = (recorded_bytes / 2).min(total_samples);
        if recorded == 0 {
            return Err("no audio was recorded; check the microphone".into());
        }
        buffer.truncate(recorded);
    }
    write_wav_pcm16(out_path, SAMPLE_RATE, &buffer)?;
    let bytes = std::fs::read(out_path).map_err(|e| e.to_string())?;
    parse_wav(&bytes)
}

// ---------------------------------------------------------------------------
// Screen capture + PNG
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Screenshot {
    pub png: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Capture the screen as a PNG no wider than `max_width` pixels.
/// Linux reads the X11 root window through the GTK helper
/// (`tools/fatadesk_capture.py`); on Wayland the helper reports the limit
/// instead of pretending. Windows uses GDI BitBlt. The HUD/overlay is a
/// normal window, so it may appear in the capture; the CLI hides the HUD
/// status window before capturing when it can.
pub fn capture_screen(max_width: u32) -> Result<Screenshot, String> {
    #[cfg(target_os = "linux")]
    {
        capture_linux(max_width)
    }
    #[cfg(windows)]
    {
        capture_windows(max_width)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = max_width;
        Err("screen capture is only implemented on Linux and Windows".into())
    }
}

#[cfg(target_os = "linux")]
fn capture_linux(max_width: u32) -> Result<Screenshot, String> {
    let script = std::env::var_os("FATADESK_CAPTURE_HELPER")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("tools/fatadesk_capture.py"));
    if !script.exists() {
        return Err(format!(
            "capture helper not found at {} (set FATADESK_CAPTURE_HELPER)",
            script.display()
        ));
    }
    let python = std::env::var_os("FATADESK_PYTHON")
        .unwrap_or_else(|| std::ffi::OsString::from("python3"));
    let output = Command::new(python)
        .arg(&script)
        .output()
        .map_err(|e| format!("capture helper failed to start: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "screen capture failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let (width, height, rgb) = parse_ppm(&output.stdout)?;
    Ok(screenshot_from_rgb(width, height, &rgb, max_width))
}

/// Parse a binary PPM (P6, maxval 255) as produced by the capture helper.
pub fn parse_ppm(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let mut tokens: Vec<&[u8]> = Vec::new();
    let mut index = 0usize;
    while tokens.len() < 4 {
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index < bytes.len() && bytes[index] == b'#' {
            while index < bytes.len() && bytes[index] != b'\n' {
                index += 1;
            }
            continue;
        }
        let start = index;
        while index < bytes.len() && !bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if start == index {
            return Err("truncated PPM header".into());
        }
        tokens.push(&bytes[start..index]);
    }
    if tokens[0] != b"P6" {
        return Err("capture helper did not produce a P6 PPM".into());
    }
    let parse = |token: &[u8]| -> Result<u32, String> {
        std::str::from_utf8(token)
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .ok_or_else(|| "invalid PPM header number".to_string())
    };
    let width = parse(tokens[1])?;
    let height = parse(tokens[2])?;
    if parse(tokens[3])? != 255 || width == 0 || height == 0 {
        return Err("unsupported PPM format".into());
    }
    index += 1; // single whitespace after maxval
    let needed = width as usize * height as usize * 3;
    if bytes.len() < index + needed {
        return Err("truncated PPM pixel data".into());
    }
    Ok((width, height, bytes[index..index + needed].to_vec()))
}

pub fn screenshot_from_rgb(width: u32, height: u32, rgb: &[u8], max_width: u32) -> Screenshot {
    let (w, h, scaled) = downscale_rgb(width, height, rgb, max_width.max(16));
    Screenshot {
        png: encode_png_rgb(w, h, &scaled),
        width: w,
        height: h,
    }
}

/// Nearest-neighbour downscale so vision payloads stay bounded.
pub fn downscale_rgb(width: u32, height: u32, rgb: &[u8], max_width: u32) -> (u32, u32, Vec<u8>) {
    if width <= max_width || width == 0 {
        return (width, height, rgb.to_vec());
    }
    let new_width = max_width;
    let new_height = ((u64::from(height) * u64::from(max_width)) / u64::from(width)).max(1) as u32;
    let mut out = Vec::with_capacity(new_width as usize * new_height as usize * 3);
    for y in 0..new_height {
        let src_y = (u64::from(y) * u64::from(height) / u64::from(new_height)) as usize;
        for x in 0..new_width {
            let src_x = (u64::from(x) * u64::from(width) / u64::from(new_width)) as usize;
            let offset = (src_y * width as usize + src_x) * 3;
            out.extend_from_slice(&rgb[offset..offset + 3]);
        }
    }
    (new_width, new_height, out)
}

/// Minimal PNG encoder (fixed-Huffman DEFLATE with LZ77 matching) so the
/// bundle needs no image library and vision payloads stay bounded.
/// Screenshots are downscaled first.
pub fn encode_png_rgb(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let mut crc_input = kind.to_vec();
        crc_input.extend_from_slice(data);
        out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    }
    let mut raw = Vec::with_capacity((width as usize * 3 + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0); // filter: none
        let start = y * width as usize * 3;
        raw.extend_from_slice(&rgb[start..start + width as usize * 3]);
    }
    // zlib stream: fixed-Huffman DEFLATE + Adler-32.
    let mut idat = vec![0x78, 0x9C];
    idat.extend_from_slice(&deflate_fixed(&raw));
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &raw {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    idat.extend_from_slice(&((b << 16) | a).to_be_bytes());

    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit truecolor
    chunk(&mut png, b"IHDR", &ihdr);
    chunk(&mut png, b"IDAT", &idat);
    chunk(&mut png, b"IEND", &[]);
    png
}


/// DEFLATE (RFC 1951) fixed-Huffman compressor with greedy LZ77 matching.
/// Enough to keep screenshot PNGs small without an image/compression crate.
fn deflate_fixed(data: &[u8]) -> Vec<u8> {
    struct BitWriter { out: Vec<u8>, acc: u32, bits: u32 }
    impl BitWriter {
        fn push(&mut self, value: u32, count: u32) {
            self.acc |= value << self.bits;
            self.bits += count;
            while self.bits >= 8 {
                self.out.push(self.acc as u8);
                self.acc >>= 8;
                self.bits -= 8;
            }
        }
        fn huffman(&mut self, code: u32, count: u32) {
            // Huffman codes are written most-significant bit first.
            self.push(code.reverse_bits() >> (32 - count), count);
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 { self.out.push(self.acc as u8); }
            self.out
        }
    }
    fn literal_code(symbol: u16) -> (u32, u32) {
        match symbol {
            0..=143 => (0x30 + u32::from(symbol), 8),
            144..=255 => (0x190 + u32::from(symbol - 144), 9),
            256..=279 => (u32::from(symbol - 256), 7),
            _ => (0xC0 + u32::from(symbol - 280), 8),
        }
    }
    const LENGTH_BASE: [u16; 29] = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258];
    const LENGTH_EXTRA: [u32; 29] = [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0];
    const DIST_BASE: [u16; 30] = [1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577];
    const DIST_EXTRA: [u32; 30] = [0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13];

    let mut writer = BitWriter { out: Vec::new(), acc: 0, bits: 0 };
    writer.push(1, 1); // final block
    writer.push(0b01, 2); // fixed Huffman
    // Hash chains over 3-byte sequences for match finding.
    let mut head = vec![usize::MAX; 1 << 15];
    let mut prev = vec![usize::MAX; data.len()];
    let hash = |i: usize| -> usize {
        let v = (u32::from(data[i]) << 16) | (u32::from(data[i + 1]) << 8) | u32::from(data[i + 2]);
        ((v.wrapping_mul(0x9E37_79B1)) >> 17) as usize & ((1 << 15) - 1)
    };
    let mut i = 0usize;
    while i < data.len() {
        let (mut best_len, mut best_dist) = (0usize, 0usize);
        if i + 3 <= data.len() {
            let h = hash(i);
            let mut candidate = head[h];
            let mut tries = 0;
            while candidate != usize::MAX && i - candidate <= 32_768 && tries < 32 {
                let max_len = (data.len() - i).min(258);
                let mut len = 0;
                while len < max_len && data[candidate + len] == data[i + len] { len += 1; }
                if len >= 3 && len > best_len {
                    best_len = len;
                    best_dist = i - candidate;
                    if len >= 258 { break; }
                }
                candidate = prev[candidate];
                tries += 1;
            }
            prev[i] = head[h];
            head[h] = i;
        }
        if best_len >= 3 {
            let length = best_len as u16;
            let mut code_index = 28usize;
            while LENGTH_BASE[code_index] > length { code_index -= 1; }
            let (code, bits) = literal_code(257 + code_index as u16);
            writer.huffman(code, bits);
            if LENGTH_EXTRA[code_index] > 0 {
                writer.push(u32::from(length - LENGTH_BASE[code_index]), LENGTH_EXTRA[code_index]);
            }
            let dist = best_dist as u16;
            let mut dist_index = 29usize;
            while DIST_BASE[dist_index] > dist { dist_index -= 1; }
            writer.huffman(dist_index as u32, 5);
            if DIST_EXTRA[dist_index] > 0 {
                writer.push(u32::from(dist - DIST_BASE[dist_index]), DIST_EXTRA[dist_index]);
            }
            // Index the matched span so later matches can reference it.
            let end = i + best_len;
            i += 1;
            while i < end {
                if i + 3 <= data.len() {
                    let h = hash(i);
                    prev[i] = head[h];
                    head[h] = i;
                }
                i += 1;
            }
        } else {
            let (code, bits) = literal_code(u16::from(data[i]));
            writer.huffman(code, bits);
            i += 1;
        }
    }
    let (code, bits) = literal_code(256);
    writer.huffman(code, bits);
    writer.finish()
}

#[cfg(windows)]
fn capture_windows(max_width: u32) -> Result<Screenshot, String> {
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
        GetDeviceCaps, GetDIBits, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER,
        BI_RGB, DIB_RGB_COLORS, HORZRES, SRCCOPY, VERTRES,
    };
    unsafe {
        let screen_dc = GetDC(None);
        if screen_dc.is_invalid() {
            return Err("GetDC failed".into());
        }
        let width = GetDeviceCaps(screen_dc, HORZRES);
        let height = GetDeviceCaps(screen_dc, VERTRES);
        if width <= 0 || height <= 0 {
            let _ = ReleaseDC(None, screen_dc);
            return Err("could not read screen size".into());
        }
        let memory_dc = CreateCompatibleDC(screen_dc);
        let bitmap = CreateCompatibleBitmap(screen_dc, width, height);
        let old = SelectObject(memory_dc, bitmap);
        let blit = BitBlt(memory_dc, 0, 0, width, height, screen_dc, 0, 0, SRCCOPY);
        let mut info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height, // top-down
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bgra = vec![0u8; width as usize * height as usize * 4];
        let lines = if blit.is_ok() {
            GetDIBits(
                memory_dc,
                bitmap,
                0,
                height as u32,
                Some(bgra.as_mut_ptr() as *mut core::ffi::c_void),
                &mut info,
                DIB_RGB_COLORS,
            )
        } else {
            0
        };
        let _ = SelectObject(memory_dc, old);
        let _ = DeleteObject(bitmap);
        let _ = DeleteDC(memory_dc);
        let _ = ReleaseDC(None, screen_dc);
        if lines == 0 {
            return Err("screen capture (BitBlt/GetDIBits) failed".into());
        }
        let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
        for pixel in bgra.chunks_exact(4) {
            rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
        }
        Ok(screenshot_from_rgb(width as u32, height as u32, &rgb, max_width))
    }
}

// ---------------------------------------------------------------------------
// Physical takeover watch
// ---------------------------------------------------------------------------

/// Watches for the human taking over (mouse movement beyond a small
/// deadband, or any physical key press) and for the emergency-stop file
/// the HUD Stop button writes. On detection it trips the shared
/// emergency stop; the agent loop checks that flag before every step and
/// before execution, so a takeover can never be overridden by a model.
pub struct TakeoverWatcher {
    running: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TakeoverWatcher {
    pub fn start(emergency: EmergencyStop, stop_file: Option<PathBuf>) -> Self {
        let running = Arc::new(AtomicBool::new(true));
        let flag = running.clone();
        let handle = std::thread::spawn(move || {
            watch_loop(&flag, &emergency, stop_file.as_deref());
        });
        Self {
            running,
            handle: Some(handle),
        }
    }

    pub fn stop(mut self) {
        self.running.store(false, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn watch_loop(running: &AtomicBool, emergency: &EmergencyStop, stop_file: Option<&Path>) {
    let mut baseline = pointer_and_keys();
    while running.load(Ordering::SeqCst) {
        if let Some(path) = stop_file {
            if path.exists() {
                emergency.stop();
                return;
            }
        }
        if emergency.is_stopped() {
            return;
        }
        if let (Some((bx, by, bkeys)), Some((x, y, keys))) = (&baseline, pointer_and_keys()) {
            let moved = (x - bx).abs() > 24 || (y - by).abs() > 24;
            let new_key = keys.iter().zip(bkeys.iter()).any(|(now, before)| now & !before != 0);
            if moved || new_key {
                emergency.stop();
                return;
            }
            // Keep the original baseline so slow drift also counts.
            let _ = (bx, by);
        } else if baseline.is_none() {
            baseline = pointer_and_keys();
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// (pointer x, pointer y, 32-byte physical key state) when the platform
/// allows reading it; `None` on Wayland/headless without X11, where only
/// the HUD Stop button and stop file apply (reported honestly in the UI).
fn pointer_and_keys() -> Option<(i32, i32, [u8; 32])> {
    #[cfg(target_os = "linux")]
    {
        linux_pointer_and_keys()
    }
    #[cfg(windows)]
    {
        windows_pointer_and_keys()
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

#[cfg(target_os = "linux")]
fn linux_pointer_and_keys() -> Option<(i32, i32, [u8; 32])> {
    use std::ffi::c_void;
    #[link(name = "X11")]
    extern "C" {
        fn XOpenDisplay(name: *const u8) -> *mut c_void;
        fn XCloseDisplay(display: *mut c_void) -> i32;
        fn XDefaultRootWindow(display: *mut c_void) -> u64;
        fn XQueryPointer(
            display: *mut c_void,
            window: u64,
            root_return: *mut u64,
            child_return: *mut u64,
            root_x: *mut i32,
            root_y: *mut i32,
            win_x: *mut i32,
            win_y: *mut i32,
            mask: *mut u32,
        ) -> i32;
        fn XQueryKeymap(display: *mut c_void, keys: *mut u8) -> i32;
    }
    if std::env::var_os("DISPLAY").is_none() {
        return None;
    }
    unsafe {
        let display = XOpenDisplay(std::ptr::null());
        if display.is_null() {
            return None;
        }
        let root = XDefaultRootWindow(display);
        let (mut root_ret, mut child_ret) = (0u64, 0u64);
        let (mut root_x, mut root_y, mut win_x, mut win_y, mut mask) = (0, 0, 0, 0, 0u32);
        let ok = XQueryPointer(
            display,
            root,
            &mut root_ret,
            &mut child_ret,
            &mut root_x,
            &mut root_y,
            &mut win_x,
            &mut win_y,
            &mut mask,
        );
        let mut keys = [0u8; 32];
        let keys_ok = XQueryKeymap(display, keys.as_mut_ptr());
        XCloseDisplay(display);
        if ok == 0 || keys_ok == 0 {
            return None;
        }
        Some((root_x, root_y, keys))
    }
}

#[cfg(windows)]
fn windows_pointer_and_keys() -> Option<(i32, i32, [u8; 32])> {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;
    unsafe {
        let mut point = POINT::default();
        GetCursorPos(&mut point).ok()?;
        let mut keys = [0u8; 32];
        for vk in 0..256i32 {
            if GetAsyncKeyState(vk) < 0 {
                keys[vk as usize / 8] |= 1 << (vk % 8);
            }
        }
        Some((point.x, point.y, keys))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip_and_validation() {
        let path = std::env::temp_dir().join("fatadesk-media-test.wav");
        write_wav_pcm16(&path, 16_000, &vec![0i16; 16_000]).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let info = parse_wav(&bytes).unwrap();
        assert_eq!(info.sample_rate, 16_000);
        assert!((info.duration_seconds() - 1.0).abs() < 0.01);
        assert!(parse_wav(b"not a wav").is_err());
        assert!(parse_wav(&bytes[..20]).is_err());
    }

    #[test]
    fn local_stt_command_pipeline() {
        // Test engine only: a tiny script that prints a fixed transcript.
        // This proves the pipeline, not speech recognition quality.
        let wav = std::env::temp_dir().join("fatadesk-media-stt.wav");
        write_wav_pcm16(&wav, 16_000, &vec![100i16; 8_000]).unwrap();
        #[cfg(windows)]
        let script = std::env::temp_dir().join("fatadesk-fake-stt.bat");
        #[cfg(not(windows))]
        let script = std::env::temp_dir().join("fatadesk-fake-stt.sh");
        #[cfg(windows)]
        std::fs::write(&script, "@echo off\r\necho Klik Simpan\r\n").unwrap();
        #[cfg(not(windows))]
        std::fs::write(&script, "#!/bin/sh\necho \"Klik Simpan\"\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let engine = SttEngine::LocalCommand {
            command_line: format!("{} {{wav}} {{locale}}", script.display()),
        };
        assert_eq!(transcribe(&engine, &wav, "id").unwrap(), "Klik Simpan");
        let missing = SttEngine::LocalCommand {
            command_line: "/nonexistent/fatadesk-stt {wav}".into(),
        };
        assert!(transcribe(&missing, &wav, "id").is_err());
    }

    #[test]
    fn png_and_downscale_are_valid() {
        let rgb = vec![200u8; 64 * 32 * 3];
        let shot = screenshot_from_rgb(64, 32, &rgb, 16);
        assert_eq!((shot.width, shot.height), (16, 8));
        assert_eq!(&shot.png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(shot.png.windows(4).any(|w| w == b"IHDR"));
        assert!(shot.png.windows(4).any(|w| w == b"IEND"));
        // Repetitive pixels must compress far below the raw size.
        assert!(shot.png.len() < 16 * 8 * 3 / 2, "png not compressed: {}", shot.png.len());
    }

    #[test]
    fn ppm_parsing() {
        let mut bytes = b"P6\n2 1\n255\n".to_vec();
        bytes.extend_from_slice(&[255, 0, 0, 0, 255, 0]);
        let (w, h, rgb) = parse_ppm(&bytes).unwrap();
        assert_eq!((w, h, rgb.len()), (2, 1, 6));
        assert!(parse_ppm(b"P3\n1 1\n255\n0 0 0").is_err());
    }

    #[test]
    fn stop_file_trips_emergency_stop() {
        let stop_file = std::env::temp_dir().join("fatadesk-media-stop-test");
        let _ = std::fs::remove_file(&stop_file);
        let emergency = EmergencyStop::default();
        let watcher = TakeoverWatcher::start(emergency.clone(), Some(stop_file.clone()));
        std::fs::write(&stop_file, "stop\n").unwrap();
        for _ in 0..50 {
            if emergency.is_stopped() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(emergency.is_stopped());
        watcher.stop();
        let _ = std::fs::remove_file(&stop_file);
    }
}
