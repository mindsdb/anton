"""A small NumPy synthesiser for soundtracks: music beds, effects and cues, written as WAV.

Nothing here can judge how it sounds. Measure the result (`ffmpeg.loudness`)
and ask the person to listen before calling the soundtrack good.

    s = music_bed("pad", duration=30, bpm=96)       # or Synth(30) for silence
    s.whoosh(3.0); s.impact(27.5); s.typing(5.0, "Plan your week")
    s.write("soundtrack.wav")
"""

from __future__ import annotations

import re
import wave
from pathlib import Path
from typing import Iterable, Sequence

SAMPLE_RATE = 44100
BEDS = ("none", "pad", "beat", "cinematic", "soft", "chiptune")
_NOTE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# Diatonic chord roots (semitones above the key) for I–V–vi–IV and i–VI–III–VII.
PROGRESSIONS = {
    "major": [(0, "maj"), (7, "maj"), (9, "min"), (5, "maj")],
    "minor": [(0, "min"), (8, "maj"), (3, "maj"), (10, "maj")],
}


def _np():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - exercised where numpy is absent
        raise ImportError("the soundtrack helpers need numpy: pass it in the scratchpad's `packages`") from exc
    return np


def note_freq(note: str | float) -> float:
    """Frequency of "A4" (440 Hz), "C#5", "Eb3", ...; numbers pass through."""
    if isinstance(note, (int, float)):
        return float(note)
    m = _NOTE.match(note.strip())
    if not m:
        raise ValueError(f"not a note: {note!r}")
    semis = _SEMITONES[m[1].upper()] + (1 if m[2] == "#" else -1 if m[2] == "b" else 0)
    midi = 12 * (int(m[3]) + 1) + semis
    return 440.0 * 2 ** ((midi - 69) / 12)


class Synth:
    """A mono buffer `duration` seconds long that sounds are added into."""

    def __init__(self, duration: float, sample_rate: int = SAMPLE_RATE, seed: int = 7):
        np = _np()
        self.sr = sample_rate
        self.buf = np.zeros(int(round(duration * sample_rate)), dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    @property
    def duration(self) -> float:
        return len(self.buf) / self.sr

    # ── building blocks ──
    def _t(self, dur: float):
        np = _np()
        return np.arange(max(1, int(dur * self.sr))) / self.sr

    def _env(self, n: int, attack: float, release: float, curve: float = 1.0):
        np = _np()
        env = np.ones(n)
        a, r = min(n, int(attack * self.sr)), min(n, int(release * self.sr))
        if a:
            env[:a] = np.linspace(0, 1, a) ** curve
        if r:
            env[n - r:] *= np.linspace(1, 0, r) ** curve
        return env

    def _osc(self, freq, t, wave: str, duty: float = 0.5):
        np = _np()
        phase = np.cumsum(np.broadcast_to(freq, t.shape) / self.sr) if not np.isscalar(freq) else freq * t
        frac = phase % 1.0
        if wave == "sine":
            return np.sin(2 * np.pi * phase)
        if wave == "square":
            return np.where(frac < duty, 1.0, -1.0)
        if wave == "triangle":
            return 4 * np.abs(frac - 0.5) - 1
        if wave == "saw":
            return 2 * frac - 1
        if wave == "noise":
            return self.rng.uniform(-1, 1, t.shape)
        raise ValueError(f"unknown wave {wave!r}")

    def lowpass(self, signal, cutoff: float, order: int = 2):
        """A gentle low-pass in the frequency domain (no SciPy needed)."""
        np = _np()
        spec = np.fft.rfft(signal)
        freqs = np.fft.rfftfreq(len(signal), 1 / self.sr)
        spec *= 1 / np.sqrt(1 + (freqs / max(cutoff, 1.0)) ** (2 * order))
        return np.fft.irfft(spec, len(signal))

    def add(self, t0: float, signal, vol: float = 1.0) -> None:
        """Mix `signal` in at `t0` seconds (clipped to the buffer)."""
        i = int(round(t0 * self.sr))
        if i >= len(self.buf) or i + len(signal) <= 0:
            return
        s = signal[max(0, -i):]
        i = max(0, i)
        end = min(len(self.buf), i + len(s))
        self.buf[i:end] += vol * s[: end - i]

    def tone(self, t0: float, dur: float, freq, *, wave: str = "sine", vol: float = 0.2,
             attack: float = 0.005, release: float = 0.05, freq_end: float | None = None,
             duty: float = 0.5, cutoff: float | None = None, vibrato: float = 0.0) -> None:
        np = _np()
        t = self._t(dur)
        f = note_freq(freq)
        if freq_end is not None:
            f = f * (note_freq(freq_end) / f) ** (t / max(dur, 1e-6))
        if vibrato:
            f = f * (1 + vibrato * np.sin(2 * np.pi * 5.5 * t))
        sig = self._osc(f, t, wave, duty) * self._env(len(t), attack, release)
        if cutoff:
            sig = self.lowpass(sig, cutoff)
        self.add(t0, sig, vol)

    def note(self, t0: float, dur: float, name: str, **kw) -> None:
        self.tone(t0, dur, note_freq(name), **kw)

    def chord(self, t0: float, dur: float, root: str | float, kind: str = "maj", *, wave: str = "saw",
              vol: float = 0.08, detune: float = 0.004, attack: float = 0.4, release: float = 0.6,
              cutoff: float | None = 1800) -> None:
        """A sustained chord, each note doubled and slightly detuned (a pad)."""
        base = note_freq(root)
        steps = (0, 4, 7) if kind == "maj" else (0, 3, 7)
        for st in steps:
            f = base * 2 ** (st / 12)
            for d in (-detune, detune):
                self.tone(t0, dur, f * (1 + d), wave=wave, vol=vol / 2, attack=attack, release=release, cutoff=cutoff)

    def melody(self, t0: float, notes: Sequence[tuple[str | None, float]], *, bpm: float = 120,
               wave: str = "square", vol: float = 0.12, gap: float = 0.1, **kw) -> float:
        """Play (note or None for a rest, beats) pairs from `t0`; returns the end time."""
        beat = 60 / bpm
        t = t0
        for name, beats in notes:
            if name:
                self.tone(t, beats * beat * (1 - gap), note_freq(name), wave=wave, vol=vol, **kw)
            t += beats * beat
        return t

    # ── drums ──
    def drum(self, t0: float, kind: str = "kick", vol: float = 0.5) -> None:
        np = _np()
        if kind == "kick":
            t = self._t(0.35)
            f = 50 + 110 * np.exp(-t * 25)
            sig = np.sin(2 * np.pi * np.cumsum(f) / self.sr) * np.exp(-t * 9)
        elif kind == "snare":
            t = self._t(0.22)
            sig = (self.rng.uniform(-1, 1, t.shape) * 0.8 + np.sin(2 * np.pi * 190 * t) * 0.4) * np.exp(-t * 18)
        elif kind == "clap":
            t = self._t(0.2)
            sig = self.lowpass(self.rng.uniform(-1, 1, t.shape), 2500) * np.exp(-t * 22) * 1.5
        elif kind == "hat":
            t = self._t(0.06)
            noise = self.rng.uniform(-1, 1, t.shape)
            sig = (noise - self.lowpass(noise, 7000)) * np.exp(-t * 70) * 2
        elif kind == "tom":
            t = self._t(0.5)
            f = 70 + 60 * np.exp(-t * 10)
            sig = np.sin(2 * np.pi * np.cumsum(f) / self.sr) * np.exp(-t * 6)
        else:
            raise ValueError(f"unknown drum {kind!r}")
        self.add(t0, sig, vol)

    def pattern(self, t0: float, bars: int, *, bpm: float, steps: dict[str, str], vol: float = 0.4) -> None:
        """A step pattern, 16 steps a bar: steps={"kick": "x...x...x...x...", "hat": "..x...x...x...x."}."""
        step = 60 / bpm / 4
        for bar in range(bars):
            for kind, row in steps.items():
                for i, ch in enumerate(row):
                    if ch in "xX":
                        self.drum(t0 + (bar * 16 + i) * step, kind, vol * (1.0 if ch == "X" else 0.75))

    # ── effects ──
    def blip(self, t0: float, freq: float = 1400, vol: float = 0.06, dur: float = 0.03, wave: str = "square") -> None:
        self.tone(t0, dur, freq, wave=wave, vol=vol, attack=0.001, release=0.01)

    def typing(self, t0: float, text: str, *, cps: float = 18, vol: float = 0.05, wave: str = "square") -> float:
        """One blip per visible character, `cps` characters a second; returns the end time."""
        t = t0
        for i, ch in enumerate(text):
            if not ch.isspace():
                self.blip(t, 1100 + 180 * ((ord(ch) * 7 + i) % 5), vol=vol, wave=wave)
            t += 1 / cps
        return t

    def whoosh(self, t0: float, dur: float = 0.5, vol: float = 0.25) -> None:
        """Filtered noise that swells and fades: a transition swish."""
        np = _np()
        t = self._t(dur)
        noise = self.rng.uniform(-1, 1, t.shape)
        sig = self.lowpass(noise, 1800) * np.sin(np.pi * t / dur) ** 2
        self.add(t0 - dur / 2, sig / (np.abs(sig).max() or 1), vol)

    def riser(self, t_end: float, dur: float = 2.0, vol: float = 0.18) -> None:
        """A rising sweep and noise that ends at `t_end` (lead-in to a reveal)."""
        np = _np()
        t = self._t(dur)
        sweep = np.sin(2 * np.pi * np.cumsum(200 * 2 ** (3 * t / dur)) / self.sr)
        noise = self.lowpass(self.rng.uniform(-1, 1, t.shape), 3000)
        sig = (0.5 * sweep + 0.5 * noise / (np.abs(noise).max() or 1)) * (t / dur) ** 2
        self.add(t_end - dur, sig, vol)

    def impact(self, t0: float, vol: float = 0.5) -> None:
        """A low boom with a bright hit on top: for a logo or end card."""
        np = _np()
        t = self._t(1.6)
        boom = np.sin(2 * np.pi * np.cumsum(38 + 60 * np.exp(-t * 8)) / self.sr) * np.exp(-t * 2.5)
        hit = self.lowpass(self.rng.uniform(-1, 1, t.shape), 5000) * np.exp(-t * 30)
        self.add(t0, boom + 0.4 * hit, vol)

    def slide_whistle(self, t0: float, dur: float = 0.6, f_start: float = 500, f_end: float = 1500, vol: float = 0.15) -> None:
        self.tone(t0, dur, f_start, freq_end=f_end, wave="sine", vol=vol, attack=0.02, release=0.08, vibrato=0.01)

    def laser(self, t0: float, dur: float = 0.25, vol: float = 0.12) -> None:
        self.tone(t0, dur, 1800, freq_end=200, wave="square", vol=vol, attack=0.001, release=0.05, duty=0.25)

    def fanfare(self, t0: float, root: str = "C5", *, bpm: float = 140, wave: str = "square", vol: float = 0.12) -> float:
        """A short triumphant arpeggio ending on a held chord tone; returns its end time."""
        r = note_freq(root)
        notes = [(r, 0.5), (r * 2 ** (4 / 12), 0.5), (r * 2 ** (7 / 12), 0.5), (r * 2, 1.5)]
        beat = 60 / bpm
        t = t0
        for f, beats in notes:
            self.tone(t, beats * beat * 0.92, f, wave=wave, vol=vol)
            t += beats * beat
        return t

    def chime(self, t0: float, note: str = "E6", vol: float = 0.1) -> None:
        """A bell-like ping: for a notification or a highlight."""
        np = _np()
        t = self._t(1.2)
        f = note_freq(note)
        sig = (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.76 * t)) * np.exp(-t * 4)
        self.add(t0, sig, vol)

    # ── output ──
    def fade(self, fade_in: float = 0.05, fade_out: float = 1.0) -> None:
        np = _np()
        a, b = int(fade_in * self.sr), int(fade_out * self.sr)
        if a:
            self.buf[:a] *= np.linspace(0, 1, a)
        if b:
            self.buf[-b:] *= np.linspace(1, 0, b)

    def mix(self, other: "Synth", vol: float = 1.0, at: float = 0.0) -> None:
        self.add(at, other.buf, vol)

    def write(self, path: str | Path, *, level_db: float | None = -16.0, peak_db: float = -1.0,
              stereo: bool = True) -> Path:
        """Level and write 16-bit PCM WAV (stdlib `wave`).

        `level_db` sets the RMS level (about -16 dBFS lands near the -14 LUFS
        web video usually sits at); peaks above `peak_db` are softly limited.
        `level_db=None` only normalises the peak to `peak_db`. Measure the
        result with `ffmpeg.loudness`.
        """
        np = _np()
        peak_cap = 10 ** (peak_db / 20)
        data = self.buf.copy()
        if level_db is not None and len(data):
            rms = float(np.sqrt(np.mean(data ** 2)))
            if rms > 0:
                data *= (10 ** (level_db / 20)) / rms
            data = peak_cap * np.tanh(data / peak_cap)
        else:
            peak = float(np.abs(data).max()) if len(data) else 0.0
            if peak > 0:
                data *= peak_cap / peak
        pcm = np.clip(data * 32767, -32768, 32767).astype("<i2")
        if stereo:
            pcm = np.repeat(pcm, 2)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2 if stereo else 1)
            w.setsampwidth(2)
            w.setframerate(self.sr)
            w.writeframes(pcm.tobytes())
        return path


def _key_root(key: str, octave: int) -> float:
    """The root of `key` ("C", "Am", "F#") in `octave`."""
    return note_freq(f"{key[:-1] if key.endswith('m') else key}{octave}")


def music_bed(kind: str, duration: float, *, bpm: float = 100, key: str = "C", sample_rate: int = SAMPLE_RATE) -> Synth:
    """A loopable background bed: "pad" (warm chords), "beat" (pads + four-on-the-floor),
    "cinematic" (low drone, pulses, toms), "soft" (gentle plucks), "chiptune" (square-wave
    arpeggios, triangle bass, noise drums), "none" (silence). `key` "C", "Am", "F#", ..."""
    if kind not in BEDS:
        raise ValueError(f"unknown bed {kind!r}; use one of {BEDS}")
    s = Synth(duration, sample_rate)
    if kind == "none":
        return s
    np = _np()
    minor = key.endswith("m") or kind == "cinematic"
    prog = PROGRESSIONS["minor" if minor else "major"]
    root = _key_root(key, 3)
    beat = 60 / bpm
    bar = 4 * beat
    bars = int(np.ceil(duration / bar)) + 1
    for b in range(bars):
        t = b * bar
        semis, quality = prog[b % len(prog)]
        f = root * 2 ** (semis / 12)
        if kind in ("pad", "beat"):
            s.chord(t, bar * 1.05, f, quality, wave="saw", vol=0.07, cutoff=1400 if kind == "pad" else 2200)
            s.tone(t, bar * 0.98, f / 2, wave="sine", vol=0.12, attack=0.05, release=0.2)
        elif kind == "soft":
            s.chord(t, bar * 1.05, f, quality, wave="sine", vol=0.05, attack=0.8, cutoff=None)
            steps = (0, 4 if quality == "maj" else 3, 7, 12)
            for i in range(8):
                fs = f * 2 * 2 ** (steps[(i * 3) % 4] / 12)
                s.tone(t + i * beat / 2, beat * 0.9, fs, wave="triangle", vol=0.05, attack=0.003, release=0.4, cutoff=3000)
        elif kind == "cinematic":
            s.chord(t, bar * 1.1, f / 2, quality, wave="saw", vol=0.06, attack=1.2, release=1.2, cutoff=700)
            for i in range(4):
                s.tone(t + i * beat, beat * 0.5, f / 4, wave="sine", vol=0.18, attack=0.01, release=0.3)
            if b % 2 == 1:
                s.drum(t + 3 * beat, "tom", 0.35)
        elif kind == "chiptune":
            steps = (0, 4 if quality == "maj" else 3, 7, 12)
            for i in range(16):
                fs = f * 2 * 2 ** (steps[i % 4] / 12)
                s.tone(t + i * beat / 4, beat / 4 * 0.85, fs, wave="square", vol=0.05, duty=0.25, attack=0.001, release=0.01)
            for i in range(4):
                s.tone(t + i * beat, beat * 0.9, f / 2, wave="triangle", vol=0.14, attack=0.002, release=0.03)
    if kind == "beat":
        s.pattern(0, bars, bpm=bpm, steps={"kick": "X...x...X...x...", "hat": "..x...x...x...x.", "clap": "....x.......x..."}, vol=0.45)
    elif kind == "chiptune":
        s.pattern(0, bars, bpm=bpm, steps={"kick": "x.......x.......", "hat": "..x...x...x...x.", "snare": "....x.......x..."}, vol=0.25)
    s.fade(0.3, min(1.5, duration / 6))
    return s


def score(timeline: Sequence[dict], style, *, duration: float | None = None, captions: Iterable = (),
          key: str = "C", sample_rate: int = SAMPLE_RATE) -> Synth:
    """A soundtrack timed to the edit: the style's bed, its effects on scene changes,
    an impact on the last scene, and typing blips under typewriter captions.

    `timeline` is what `render_edit_list` returns (or timeline.json's "scenes").
    """
    from anton.core.video.styles import Style, preset

    st: Style = preset(style) if isinstance(style, str) else style
    total = duration or max((row.get("end") or 0) for row in timeline)
    bed = music_bed(st.music, total, bpm=st.bpm, key=key, sample_rate=sample_rate)
    out = Synth(total, sample_rate)
    out.mix(bed, st.music_level)
    starts = [row["start"] for row in timeline[1:] if row.get("start") is not None]
    if "whoosh" in st.effects:
        for t in starts[:-1]:
            out.whoosh(t, 0.5, 0.18)
    if "laser" in st.effects:
        for t in starts[:-1]:
            out.laser(t)
    if "riser" in st.effects and starts:
        out.riser(starts[-1], min(2.0, starts[-1]))
    if "impact" in st.effects and starts:
        out.impact(starts[-1])
    if "fanfare" in st.effects and starts:
        out.fanfare(starts[-1], bpm=st.bpm)
    if "slide_whistle" in st.effects and len(starts) > 2:
        out.slide_whistle(starts[len(starts) // 2] - 0.3)
    if st.typing_blips or st.caption_anim == "typewriter":
        for cap in captions:
            text = cap["text"] if isinstance(cap, dict) else cap.text
            start = cap["start"] if isinstance(cap, dict) else cap.start
            end = cap["end"] if isinstance(cap, dict) else cap.end
            cps = max(len(text) / max(0.3, (end - start) * 0.5), 12.0)
            out.typing(start, text, cps=cps)
    out.fade(0.02, min(1.0, total / 8))
    return out


__all__ = ["SAMPLE_RATE", "BEDS", "PROGRESSIONS", "note_freq", "Synth", "music_bed", "score"]
