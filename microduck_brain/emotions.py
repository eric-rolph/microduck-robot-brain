"""Audio-synced emotional micro-expressions compatible with `pollen-robotics/microduck-emotions`.

Design invariants:
  - Compatible with Pollen's 30 fps JSON keyframe + WAV audio format (`emotions/<name>.json` + `.wav`).
  - Executes *closed-loop* on top of standing/locomotion balance controllers (`ClosedLoopEmotionOverlay`),
    limiting head/neck/beak offsets inside safe actuator bounds and automatically attenuating to 0.0
    whenever trunk tilt exceeds `balance_attenuate_deg` (16 deg) or balance arrest (> 25 deg) engages.
  - Ships 8 deterministic procedural emotions (`curious`, `angry`, `defiant`, `devastated`,
    `happy`, `startled`, `proud`, `shy`) with synchronized synthesized duck vocalization WAVs
    and seamlessly loads external `pollen-robotics/microduck-emotions` directories when provided.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any
import wave

import numpy as np

# Canonical 15-DOF indices for head/neck/beak expression channels
IDX_NECK_PITCH = 5
IDX_HEAD_PITCH = 6
IDX_HEAD_YAW = 7
IDX_HEAD_ROLL = 8
IDX_MOUTH = 9

# Hard physical safety clamps (rad) for additive head/beak micro-expressions
MAX_NECK_OFFSET_RAD = 0.42
MAX_HEAD_PITCH_OFFSET_RAD = 0.45
MAX_HEAD_YAW_OFFSET_RAD = 0.65
MAX_HEAD_ROLL_OFFSET_RAD = 0.35
MAX_MOUTH_RAD = 0.44

# Exact physical Pollen mouth-v1 XL330 URDF/MJCF hard-stop limits (strictly <= robot_allcollisions.xml jnt_range)
ABS_HEAD_LIMITS_RAD: dict[int, tuple[float, float]] = {
    IDX_NECK_PITCH: (-1.05, 1.04),
    IDX_HEAD_PITCH: (-0.85, 0.95),
    IDX_HEAD_YAW: (-1.15, 1.15),
    IDX_HEAD_ROLL: (-0.436, 0.436),
    IDX_MOUTH: (0.0, MAX_MOUTH_RAD),
}


@dataclass
class EmotionFrame:
    t_s: float
    neck_pitch: float = 0.0
    head_pitch: float = 0.0
    head_yaw: float = 0.0
    head_roll: float = 0.0
    mouth: float = 0.0


@dataclass
class EmotionClip:
    name: str
    fps: float
    frames: list[EmotionFrame]
    audio_path: Path | None = None
    source: str = "builtin"

    @property
    def duration_s(self) -> float:
        if not self.frames:
            return 0.0
        return max(float(self.frames[-1].t_s), len(self.frames) / max(1.0, self.fps))

    def sample(self, t_s: float) -> EmotionFrame:
        """Linearly interpolate head/neck/beak offsets at arbitrary 50 Hz control timestamp `t_s`."""
        if not self.frames:
            return EmotionFrame(t_s=0.0)
        if not math.isfinite(t_s):
            return self.frames[0]
        if t_s <= self.frames[0].t_s:
            return self.frames[0]
        if t_s >= self.frames[-1].t_s:
            return self.frames[-1]
        fps_safe = self.fps if (math.isfinite(self.fps) and self.fps > 0.0) else 30.0
        # Binary-like index lookup assuming monotonic timestamps
        idx = int(min(len(self.frames) - 2, max(0, math.floor(t_s * fps_safe))))
        while idx + 1 < len(self.frames) - 1 and self.frames[idx + 1].t_s < t_s:
            idx += 1
        while idx > 0 and self.frames[idx].t_s > t_s:
            idx -= 1
        f0, f1 = self.frames[idx], self.frames[idx + 1]
        span = max(1e-6, f1.t_s - f0.t_s)
        a = max(0.0, min(1.0, (t_s - f0.t_s) / span))
        return EmotionFrame(
            t_s=t_s,
            neck_pitch=f0.neck_pitch + a * (f1.neck_pitch - f0.neck_pitch),
            head_pitch=f0.head_pitch + a * (f1.head_pitch - f0.head_pitch),
            head_yaw=f0.head_yaw + a * (f1.head_yaw - f0.head_yaw),
            head_roll=f0.head_roll + a * (f1.head_roll - f0.head_roll),
            mouth=f0.mouth + a * (f1.mouth - f0.mouth),
        )


def _synthesize_duck_wav(out_wav: Path, *, f0_hz: float, dur_s: float, mod_hz: float, amp: float = 0.45) -> Path:
    """Synthesize a clean 16 kHz mono duck-chatter WAV matched to the emotion's beat duration."""
    sr = 16000
    n = max(160, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    env = np.sin(np.pi * np.clip(t / max(1e-3, dur_s), 0.0, 1.0)) ** 0.6
    # Dual-formant duck quack timbre
    pitch = f0_hz * (1.0 + 0.14 * np.sin(2.0 * np.pi * mod_hz * t))
    phase = 2.0 * np.pi * np.cumsum(pitch) / sr
    sig = 0.60 * np.sin(phase) + 0.28 * np.sin(2.0 * phase) + 0.12 * np.sin(3.0 * phase)
    pcm = np.clip(sig * env * amp, -0.95, 0.95)
    pcm_i16 = (pcm * 32767.0).astype(np.int16)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_i16.tobytes())
    return out_wav


def _build_procedural_emotion(name: str, fps: float = 30.0) -> tuple[dict[str, Any], tuple[float, float, float]]:
    """Build Pollen-compatible 30 fps keyframe JSON dict + audio synthesis params `(f0_hz, dur_s, mod_hz)`."""
    specs: dict[str, tuple[float, float, float]] = {
        "curious": (520.0, 1.4, 3.2),
        "angry": (310.0, 1.2, 7.5),
        "defiant": (380.0, 1.3, 5.0),
        "devastated": (260.0, 1.8, 1.4),
        "happy": (640.0, 1.4, 6.2),
        "startled": (740.0, 0.9, 9.0),
        "proud": (480.0, 1.5, 2.8),
        "shy": (440.0, 1.5, 2.2),
    }
    f0, dur, mod = specs.get(name, (500.0, 1.2, 4.0))
    n = max(12, int(round(dur * fps)))
    frames: list[dict[str, float]] = []
    for i in range(n):
        t = i / fps
        u = t / max(1e-6, dur)
        env = math.sin(math.pi * u) ** 0.75
        if name == "curious":
            np_, hp, hy, hr, m = 0.08 * env, -0.14 * env, 0.34 * math.sin(2.0 * math.pi * u), 0.32 * env, 0.16 * max(0.0, math.sin(3.0 * math.pi * u))
        elif name == "angry":
            np_, hp, hy, hr, m = 0.24 * env, 0.22 * env, 0.28 * math.sin(6.0 * math.pi * u) * env, -0.15 * math.sin(4.0 * math.pi * u), 0.36 * abs(math.sin(5.0 * math.pi * u)) * env
        elif name == "defiant":
            np_, hp, hy, hr, m = -0.16 * env, -0.22 * env, 0.35 * math.sin(3.0 * math.pi * u) * env, 0.20 * env, 0.24 * env
        elif name == "devastated":
            np_, hp, hy, hr, m = 0.34 * env, 0.32 * env, 0.12 * math.sin(2.0 * math.pi * u) * env, -0.22 * env, 0.08 * env
        elif name == "happy":
            np_, hp, hy, hr, m = -0.10 * env, -0.16 * abs(math.sin(4.0 * math.pi * u)) * env, 0.30 * math.sin(4.0 * math.pi * u) * env, 0.24 * math.sin(4.0 * math.pi * u) * env, 0.34 * abs(math.sin(6.0 * math.pi * u)) * env
        elif name == "startled":
            spike = math.exp(-((u - 0.18) ** 2) / 0.012)
            np_, hp, hy, hr, m = -0.28 * spike, -0.30 * spike, 0.18 * math.sin(8.0 * math.pi * u) * env, 0.22 * spike, 0.40 * spike
        elif name == "proud":
            np_, hp, hy, hr, m = -0.22 * env, -0.24 * env, 0.20 * math.sin(2.0 * math.pi * u) * env, 0.10 * env, 0.22 * max(0.0, math.sin(2.0 * math.pi * u))
        else:  # shy
            np_, hp, hy, hr, m = 0.18 * env, 0.20 * env, -0.36 * env, -0.26 * env, 0.06 * env
        frames.append({
            "t": round(t, 4),
            "neck_pitch": round(np_, 5),
            "head_pitch": round(hp, 5),
            "head_yaw": round(hy, 5),
            "head_roll": round(hr, 5),
            "mouth": round(max(0.0, m), 5),
        })
    return {"name": name, "fps": fps, "schema": "pollen-microduck-emotions-v1", "frames": frames}, (f0, dur, mod)


def load_emotion_json(json_path: Path | str, *, audio_path: Path | str | None = None) -> EmotionClip:
    """Parse Pollen `emotions/*.json` in all three schemas:
    1. Dict-list `frames` / `keyframes`: `{"fps": 30, "frames": [{"t": ..., "neck_pitch": ..., ...}]}`
    2. Columnar channel arrays: `{"fps": 30, "neck_pitch": [...], "head_pitch": [...], ...}`
    3. Pollen joints+positions matrix: `{"fps": 30, "joints": ["neck_pitch", ...], "positions": [[...], ...]}`
    """
    p = Path(json_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw_fps = raw.get("fps", 30.0)
    if isinstance(raw_fps, bool) or not isinstance(raw_fps, (int, float)) or not math.isfinite(float(raw_fps)) or float(raw_fps) <= 0.0:
        raise ValueError(f"Emotion file '{p}' has invalid fps: {raw_fps!r}")
    fps = float(raw_fps)
    name = str(raw.get("name", p.stem))
    frames: list[EmotionFrame] = []

    def _finite_float(val: Any, field: str) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Emotion file '{p}' has non-numeric {field}: {val!r}")
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"Emotion file '{p}' has non-finite {field}: {val!r}")
        return fv

    raw_frames = raw.get("frames") or raw.get("keyframes")
    if isinstance(raw_frames, list):
        for i, item in enumerate(raw_frames):
            if not isinstance(item, dict):
                continue
            t = _finite_float(item.get("t", item.get("time", i / max(1.0, fps))), "t")
            frames.append(EmotionFrame(
                t_s=t,
                neck_pitch=_finite_float(item.get("neck_pitch", 0.0), "neck_pitch"),
                head_pitch=_finite_float(item.get("head_pitch", item.get("pitch", 0.0)), "head_pitch"),
                head_yaw=_finite_float(item.get("head_yaw", item.get("yaw", 0.0)), "head_yaw"),
                head_roll=_finite_float(item.get("head_roll", item.get("roll", 0.0)), "head_roll"),
                mouth=_finite_float(item.get("mouth", item.get("beak", 0.0)), "mouth"),
            ))
    elif isinstance(raw.get("joints"), list) and isinstance(raw.get("positions"), list):
        jnames = [str(j) for j in raw["joints"]]
        times = raw.get("times") or raw.get("t")
        for i, row in enumerate(raw["positions"]):
            if not isinstance(row, list):
                continue
            m = {jnames[k]: _finite_float(row[k], jnames[k]) for k in range(min(len(jnames), len(row)))}
            t = _finite_float(times[i], "t") if isinstance(times, list) and i < len(times) else (i / max(1.0, fps))
            frames.append(EmotionFrame(
                t_s=t,
                neck_pitch=m.get("neck_pitch", 0.0),
                head_pitch=m.get("head_pitch", m.get("pitch", 0.0)),
                head_yaw=m.get("head_yaw", m.get("yaw", 0.0)),
                head_roll=m.get("head_roll", m.get("roll", 0.0)),
                mouth=m.get("mouth", m.get("beak", 0.0)),
            ))
    else:
        # Columnar channel dict: {"neck_pitch": [...], "head_yaw": [...], ...}
        chan_keys = ("neck_pitch", "head_pitch", "pitch", "head_yaw", "yaw", "head_roll", "roll", "mouth", "beak")
        cols = {k: raw[k] for k in chan_keys if isinstance(raw.get(k), list)}
        if cols:
            n = max(len(v) for v in cols.values())
            times = raw.get("t") or raw.get("times")
            def _col_at(k1: str, k2: str | None, i: int) -> float:
                arr = cols.get(k1) or (cols.get(k2) if k2 else None)
                return _finite_float(arr[i], k1) if arr and i < len(arr) else 0.0
            for i in range(n):
                t = _finite_float(times[i], "t") if isinstance(times, list) and i < len(times) else (i / max(1.0, fps))
                frames.append(EmotionFrame(
                    t_s=t,
                    neck_pitch=_col_at("neck_pitch", None, i),
                    head_pitch=_col_at("head_pitch", "pitch", i),
                    head_yaw=_col_at("head_yaw", "yaw", i),
                    head_roll=_col_at("head_roll", "roll", i),
                    mouth=_col_at("mouth", "beak", i),
                ))

    if not frames:
        raise ValueError(f"Emotion file '{p}' contains no valid frames")
    frames.sort(key=lambda fr: fr.t_s)

    wav_p = Path(audio_path) if audio_path is not None else p.with_suffix(".wav")
    if not wav_p.is_file():
        alt = p.with_name(f"{p.stem}_a.wav")
        wav_p = alt if alt.is_file() else None  # type: ignore[assignment]
    return EmotionClip(name=name, fps=fps, frames=frames, audio_path=wav_p if (wav_p and wav_p.is_file()) else None, source=str(p))


class EmotionLibrary:
    """Loads built-in procedural emotions and any external `pollen-robotics/microduck-emotions` pack."""

    BUILTIN_NAMES: tuple[str, ...] = ("curious", "angry", "defiant", "devastated", "happy", "startled", "proud", "shy")

    def __init__(self, emotions_dir: Path | str | None = None, *, create_builtins: bool | None = None) -> None:
        self._dir = Path(emotions_dir) if emotions_dir is not None else (Path(__file__).resolve().parents[1] / "assets" / "emotions")
        self._clips: dict[str, EmotionClip] = {}
        should_create = (emotions_dir is None) if create_builtins is None else bool(create_builtins)
        if should_create:
            self.ensure_builtin_assets()
        self.reload()

    def ensure_builtin_assets(self) -> None:
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            for name in self.BUILTIN_NAMES:
                jp = self._dir / f"{name}.json"
                wp = self._dir / f"{name}.wav"
                if not jp.is_file() or not wp.is_file():
                    payload, (f0, dur, mod) = _build_procedural_emotion(name)
                    jp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    _synthesize_duck_wav(wp, f0_hz=f0, dur_s=dur, mod_hz=mod)
        except OSError:
            # Read-only package installation fallback: cache generated built-ins in writable temp dir
            import tempfile
            fallback = Path(tempfile.gettempdir()) / "microduck_brain_assets" / "emotions"
            fallback.mkdir(parents=True, exist_ok=True)
            self._dir = fallback
            for name in self.BUILTIN_NAMES:
                jp = self._dir / f"{name}.json"
                wp = self._dir / f"{name}.wav"
                if not jp.is_file() or not wp.is_file():
                    payload, (f0, dur, mod) = _build_procedural_emotion(name)
                    jp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    _synthesize_duck_wav(wp, f0_hz=f0, dur_s=dur, mod_hz=mod)

    def reload(self) -> None:
        self._clips.clear()
        if not self._dir.is_dir():
            return
        for jp in sorted(self._dir.glob("*.json")):
            try:
                clip = load_emotion_json(jp)
                self._clips[clip.name.lower()] = clip
            except Exception:
                continue

    def list_emotions(self) -> list[str]:
        return sorted(self._clips.keys())

    def get(self, name: str) -> EmotionClip:
        key = name.strip().lower()
        if key not in self._clips:
            raise KeyError(f"Unknown emotion '{name}'. Available: {self.list_emotions()}")
        return self._clips[key]

    @staticmethod
    def infer_emotion_from_text(text: str) -> str | None:
        low = text.lower()
        mapping = [
            (("angry", "mad", "grumpy", "hey!", "furious"), "angry"),
            (("curious", "what is", "inspect", "look", "hmm", "wonder"), "curious"),
            (("no!", "refuse", "defiant", "never", "rebel"), "defiant"),
            (("sad", "sorry", "oh no", "miss", "devastated", "oops"), "devastated"),
            (("yay", "great", "awesome", "goal", "laugh", "haha", "nice", "good job"), "happy"),
            (("whoa", "watch out", "boo", "surprise", "startle"), "startled"),
            (("bow", "champion", "proud", "victory", "amazing"), "proud"),
            (("shy", "nervous", "uhh", "quiet"), "shy"),
        ]
        for keys, emo in mapping:
            if any(k in low for k in keys):
                return emo
        return None


class ClosedLoopEmotionOverlay:
    """Applies audio-synced emotion micro-expressions safely on top of closed-loop 50 Hz balance."""

    def __init__(
        self,
        library: EmotionLibrary | None = None,
        *,
        balance_attenuate_deg: float = 16.0,
        balance_cutoff_deg: float = 25.0,
    ) -> None:
        self.library = library or EmotionLibrary()
        self.balance_attenuate_deg = float(balance_attenuate_deg)
        self.balance_cutoff_deg = float(balance_cutoff_deg)
        self._active: EmotionClip | None = None
        self._elapsed_s: float = 0.0
        self._gain: float = 1.0

    @property
    def active_name(self) -> str | None:
        return self._active.name if self._active is not None else None

    @property
    def active_audio_path(self) -> Path | None:
        return self._active.audio_path if self._active is not None else None

    def trigger(self, name: str, *, gain: float = 1.0) -> EmotionClip:
        if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(float(gain)):
            raise ValueError(f"Emotion gain must be a finite number, got {gain!r}")
        clip = self.library.get(name)
        self._active = clip
        self._elapsed_s = 0.0
        self._gain = float(max(0.0, min(1.2, float(gain))))
        return clip

    def stop(self) -> None:
        self._active = None
        self._elapsed_s = 0.0

    def apply(
        self,
        base_target_q15: np.ndarray,
        *,
        dt_s: float = 0.02,
        tilt_deg: float = 0.0,
        balance_arrest: bool = False,
    ) -> np.ndarray:
        """Overlay clamped emotion offsets onto `base_target_q15` without ever breaking balance safety."""
        out = np.asarray(base_target_q15, dtype=np.float64).copy()
        if self._active is None or out.size < 15:
            return out
        dt_safe = float(dt_s) if (math.isfinite(float(dt_s)) and float(dt_s) >= 0.0) else 0.02
        # Strict fail-closed safety invariant: non-finite tilt, balance arrest, or >= 25 deg strictly zeroes offsets!
        if balance_arrest or (not math.isfinite(float(tilt_deg))) or float(tilt_deg) >= self.balance_cutoff_deg:
            self._elapsed_s += dt_safe
            if self._elapsed_s >= self._active.duration_s:
                self._active = None
            return out

        # Smooth linear attenuation between 16 deg and 25 deg tilt
        if tilt_deg <= self.balance_attenuate_deg:
            safety_scale = 1.0
        else:
            safety_scale = max(
                0.0,
                1.0 - (tilt_deg - self.balance_attenuate_deg) / max(1e-3, self.balance_cutoff_deg - self.balance_attenuate_deg),
            )
        g = self._gain * safety_scale
        fr = self._active.sample(self._elapsed_s)
        cand = out.copy()
        cand[IDX_NECK_PITCH] += np.clip(fr.neck_pitch * g, -MAX_NECK_OFFSET_RAD, MAX_NECK_OFFSET_RAD)
        cand[IDX_HEAD_PITCH] += np.clip(fr.head_pitch * g, -MAX_HEAD_PITCH_OFFSET_RAD, MAX_HEAD_PITCH_OFFSET_RAD)
        cand[IDX_HEAD_YAW] += np.clip(fr.head_yaw * g, -MAX_HEAD_YAW_OFFSET_RAD, MAX_HEAD_YAW_OFFSET_RAD)
        cand[IDX_HEAD_ROLL] += np.clip(fr.head_roll * g, -MAX_HEAD_ROLL_OFFSET_RAD, MAX_HEAD_ROLL_OFFSET_RAD)
        cand[IDX_MOUTH] += fr.mouth * g
        # Enforce physical XL330 URDF hard-stop limits on final absolute head/neck/beak angles
        for j_idx, (lo, hi) in ABS_HEAD_LIMITS_RAD.items():
            cand[j_idx] = float(np.clip(cand[j_idx], lo, hi))
        if np.all(np.isfinite(cand)):
            out = cand

        self._elapsed_s += dt_safe
        if self._elapsed_s >= self._active.duration_s:
            self._active = None
        return out
