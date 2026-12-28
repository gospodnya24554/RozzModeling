//! Pure-Rust procedural 44.1 kHz 16-bit mono PCM WAV audio synthesizer.
//! Zero external audio crates required — renders crisp game SFX cues directly
//! from runtime events (`footstep`, `jump`, `land`, `pickup`, `door_creak`,
//! `impact`, `alert`, `victory`, `chime`) plus gentle ambient wind bed.
use std::{
    fs::File,
    io::{self, Write},
    path::Path,
};

pub const SAMPLE_RATE: u32 = 44_100;

#[derive(Debug, Clone)]
pub struct SfxEvent {
    pub time_s: f32,
    pub cue: String,
    pub gain: f32,
}

fn hash_noise(n: u32) -> f32 {
    let mut x = n.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = ((x >> ((x >> 28).wrapping_add(4))) ^ x).wrapping_mul(277_803_737);
    x ^= x >> 22;
    (x as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn mix_cue(buf: &mut [f32], start_s: f32, cue: &str, gain: f32) {
    let start = (start_s.max(0.0) * SAMPLE_RATE as f32) as usize;
    if start >= buf.len() {
        return;
    }
    let dur = match cue {
        "footstep" => 0.08,
        "jump" => 0.16,
        "land" => 0.14,
        "pickup" => 0.34,
        "door_creak" => 0.48,
        "impact" => 0.18,
        "alert" => 0.30,
        "victory" => 0.85,
        _ => 0.25,
    };
    let len = ((dur * SAMPLE_RATE as f32) as usize).min(buf.len() - start);
    let sr = SAMPLE_RATE as f32;
    let tau = std::f32::consts::TAU;

    for i in 0..len {
        let t = i as f32 / sr;
        let u = i as f32 / len.max(1) as f32;
        let s = match cue {
            "footstep" => {
                let env = (-t * 48.0).exp();
                let thud = (tau * (110.0 - 55.0 * u) * t).sin() * 0.65;
                let grit = hash_noise((start + i) as u32) * 0.35;
                (thud + grit) * env
            }
            "jump" => {
                let env = (u * std::f32::consts::PI).sin();
                let f = 180.0 + 340.0 * u;
                (tau * f * t).sin() * env * 0.42
            }
            "land" => {
                let env = (-t * 28.0).exp();
                let body = (tau * (88.0 - 40.0 * u) * t).sin() * 0.72;
                let grit = hash_noise((start + i) as u32) * 0.28;
                (body + grit) * env
            }
            "pickup" => {
                let env = (-t * 7.5).exp();
                let f = if u < 0.35 { 587.3 } else { 880.0 };
                ((tau * f * t).sin() * 0.65 + (tau * f * 2.0 * t).sin() * 0.25) * env
            }
            "door_creak" => {
                let env = (u * std::f32::consts::PI).sin();
                let f = 140.0 + 36.0 * (tau * 7.0 * t).sin();
                let buzz = (tau * f * t).sin() * 0.5 + (tau * f * 3.0 * t).sin() * 0.2;
                buzz * env * 0.55
            }
            "impact" => {
                let env = (-t * 22.0).exp();
                let low = (tau * 68.0 * t).sin() * 0.55;
                let hit = hash_noise((start + i) as u32) * 0.45;
                (low + hit) * env
            }
            "alert" => {
                let env = (-t * 6.0).exp();
                let f = if ((t * 10.0) as u32).is_multiple_of(2) {
                    660.0
                } else {
                    494.0
                };
                (tau * f * t).sin() * env * 0.48
            }
            "victory" => {
                let env = (-t * 3.2).exp();
                let chord = (tau * 523.25 * t).sin() * 0.35
                    + (tau * 659.25 * t).sin() * 0.30
                    + (tau * 783.99 * t).sin() * 0.25
                    + (tau * 1046.5 * t).sin() * 0.20;
                chord * env
            }
            _ => {
                // "chime"
                let env = (-t * 9.0).exp();
                (tau * 740.0 * t).sin() * env * 0.45
            }
        };
        buf[start + i] += s * gain;
    }
}

/// Mix SFX timeline + subtle dawn wind bed into standard 16-bit PCM WAV bytes.
pub fn synthesize_wav_bytes(events: &[SfxEvent], duration_s: f32, ambient_wind: f32) -> Vec<u8> {
    let samples = ((duration_s.max(0.25)) * SAMPLE_RATE as f32) as usize;
    let mut mix = vec![0.0f32; samples];

    if ambient_wind > 0.001 {
        let mut lp = 0.0f32;
        for (i, out) in mix.iter_mut().enumerate() {
            let n = hash_noise(i as u32);
            lp += (n - lp) * 0.015;
            let gust = 0.65 + 0.35 * ((i as f32 / SAMPLE_RATE as f32) * 0.9).sin();
            *out += lp * ambient_wind * gust * 0.45;
        }
    }

    for ev in events {
        mix_cue(&mut mix, ev.time_s, &ev.cue, ev.gain.clamp(0.0, 1.5));
    }

    // Soft tanh limiter prevents clipping cleanly
    let data_bytes = (samples * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits/sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());

    for s in mix {
        let limited = s.tanh().clamp(-1.0, 1.0);
        let q = (limited * 32767.0) as i16;
        wav.extend_from_slice(&q.to_le_bytes());
    }
    wav
}

pub fn write_wav(
    path: &Path,
    events: &[SfxEvent],
    duration_s: f32,
    ambient_wind: f32,
) -> io::Result<usize> {
    let bytes = synthesize_wav_bytes(events, duration_s, ambient_wind);
    let mut f = File::create(path)?;
    f.write_all(&bytes)?;
    Ok(bytes.len())
}
