from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class IntervalRecord:
    day_folder: Path
    nbf_name: str
    nbf_path: Path
    start_dt: datetime
    duration_s: float
    laeq: float | None
    lafmax: float | None
    la90: float | None
    la90_label: str
    wav_path: Path | None = None
    percentile_values: dict[str, float] = field(default_factory=dict)
    band_freqs_hz: np.ndarray | None = None
    band_levels_db: np.ndarray | None = None
    wav_sample_rate: int | None = None
    wav_frames: int | None = None
    wav_duration_s: float | None = None

    @property
    def start_ts(self) -> float:
        return self.start_dt.timestamp()

    @property
    def end_ts(self) -> float:
        return self.start_ts + self.duration_s

    @property
    def audio_available(self) -> bool:
        return self.wav_path is not None


@dataclass(slots=True)
class SpectrogramTile:
    x_start_ts: float
    x_end_ts: float
    image_db: np.ndarray  # shape: [freq_bins, time_cols]
    source_kind: str = "audio"


@dataclass(slots=True)
class WaveformTile:
    x_start_ts: float
    x_end_ts: float
    y_min: np.ndarray  # shape: [time_cols]
    y_max: np.ndarray  # shape: [time_cols]
    source_kind: str = "audio"


@dataclass(slots=True)
class KitDataset:
    kit_path: Path
    records: list[IntervalRecord]
    la90_label: str
    freq_axis_hz: np.ndarray
    spectrogram_tiles: list[SpectrogramTile]
    waveform_tiles: list[WaveformTile]
    spectrogram_levels: tuple[float, float]
    notes: list[str] = field(default_factory=list)

    @property
    def start_ts(self) -> float:
        return self.records[0].start_ts if self.records else 0.0

    @property
    def end_ts(self) -> float:
        return self.records[-1].end_ts if self.records else 0.0

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_ts - self.start_ts)

    @property
    def audio_record_count(self) -> int:
        return sum(1 for r in self.records if r.audio_available)

    def find_interval_index_for_ts(self, ts: float) -> int | None:
        if not self.records:
            return None
        lo, hi = 0, len(self.records) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            rec = self.records[mid]
            if ts < rec.start_ts:
                hi = mid - 1
            elif ts > rec.end_ts:
                lo = mid + 1
            else:
                return mid
        return None

    def nearest_interval_index(self, ts: float) -> int | None:
        if not self.records:
            return None
        if ts <= self.records[0].start_ts:
            return 0
        if ts >= self.records[-1].start_ts:
            return len(self.records) - 1
        lo, hi = 0, len(self.records) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self.records[mid].start_ts < ts:
                lo = mid + 1
            else:
                hi = mid
        idx = lo
        prev_idx = max(0, idx - 1)
        if abs(self.records[idx].start_ts - ts) < abs(self.records[prev_idx].start_ts - ts):
            return idx
        return prev_idx

    def next_audio_interval_index(self, start_idx: int, step: int = 1) -> int | None:
        idx = start_idx
        while 0 <= idx < len(self.records):
            if self.records[idx].audio_available:
                return idx
            idx += step
        return None

    def summary_dict(self) -> dict[str, Any]:
        return {
            "kit_path": str(self.kit_path),
            "records": len(self.records),
            "audio_records": self.audio_record_count,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "duration_s": self.duration_s,
            "la90_label": self.la90_label,
        }
