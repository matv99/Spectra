from __future__ import annotations

import math
import re
import wave
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
from openpyxl import load_workbook

from .models import IntervalRecord, KitDataset, SpectrogramTile, WaveformTile

ProgressCb = Callable[[str, int, int], None]

DATE_CELL_RE = re.compile(
    r"\((?P<y>\d{4})/(?P<m>\d{2})/(?P<d>\d{2}) (?P<h>\d{2}):(?P<mi>\d{2}):(?P<s>\d{2})(?:\.(?P<frac>\d+))?\)"
)
DURATION_CELL_RE = re.compile(
    r"\((?P<h>\d+):(?P<m>\d+):(?P<s>\d+(?:\.\d+)?)\)"
)
PERC_RE = re.compile(r"^LAF,\s*Perc(?P<idx>\d+)$", re.IGNORECASE)


def _emit(progress_cb: ProgressCb | None, stage: str, done: int, total: int) -> None:
    if progress_cb:
        progress_cb(stage, done, total)


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _parse_date_cell(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        return None
    match = DATE_CELL_RE.match(value.strip())
    if not match:
        return None
    frac = match.group("frac") or "0"
    micro = int((frac + "000000")[:6])
    return datetime(
        int(match.group("y")),
        int(match.group("m")),
        int(match.group("d")),
        int(match.group("h")),
        int(match.group("mi")),
        int(match.group("s")),
        micro,
    )


def _parse_duration_cell(value: object) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    match = DURATION_CELL_RE.match(value.strip())
    if not match:
        return None
    hours = int(match.group("h"))
    minutes = int(match.group("m"))
    seconds = float(match.group("s"))
    return hours * 3600.0 + minutes * 60.0 + seconds


def _parse_frequency_label_hz(label: object) -> float | None:
    if not isinstance(label, str):
        return None
    text = label.strip()
    if not text:
        return None
    if text.endswith("kHz"):
        num = text[:-3].strip()
        mult = 1000.0
    elif text.endswith("Hz"):
        num = text[:-2].strip()
        mult = 1.0
    else:
        return None
    try:
        return float(num) * mult
    except ValueError:
        return None


def _normalize_header(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _find_recording_wav(day_dir: Path, nbf_name: str) -> Path | None:
    stem = Path(nbf_name).stem
    recording_dir = day_dir / f"Recordings_{stem}"
    if not recording_dir.exists():
        return None
    wavs = sorted(recording_dir.glob("*.WAV")) or sorted(recording_dir.glob("*.wav"))
    if wavs:
        return wavs[0]
    nested_wavs = sorted(recording_dir.rglob("*.WAV")) or sorted(recording_dir.rglob("*.wav"))
    return nested_wavs[0] if nested_wavs else None


def _probe_wav(path: Path) -> tuple[int, int, int, float] | None:
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            rate = wav.getframerate()
            frames = wav.getnframes()
            return channels, rate, frames, (frames / rate if rate else 0.0)
    except Exception:
        return None


def _read_pcm_window_mono(
    wav: wave.Wave_read,
    start_frame: int,
    window_len: int,
) -> np.ndarray:
    wav.setpos(start_frame)
    raw = wav.readframes(window_len)
    sample_width = wav.getsampwidth()
    channels = wav.getnchannels()
    if sample_width != 2:
        raise ValueError(f"Unsupported PCM sample width: {sample_width}")
    data = np.frombuffer(raw, dtype="<i2")
    if data.size == 0:
        return np.zeros(window_len, dtype=np.float32)
    if channels > 1:
        frame_count = data.size // channels
        if frame_count == 0:
            return np.zeros(window_len, dtype=np.float32)
        data = data[: frame_count * channels].reshape(frame_count, channels).mean(axis=1)
    else:
        data = data.astype(np.float32)
    mono = np.asarray(data, dtype=np.float32) / 32768.0
    if mono.size < window_len:
        padded = np.zeros(window_len, dtype=np.float32)
        padded[: mono.size] = mono
        return padded
    return mono[:window_len]


def _build_waveform_tile_from_open_wav(
    wav: wave.Wave_read,
    record: IntervalRecord,
    frames: int,
    rate: int,
    cols_per_5min: int = 80,
    sample_window_frames: int = 4096,
) -> WaveformTile | None:
    if frames <= 0 or rate <= 0:
        return None
    scaled_cols = max(1, int(round(cols_per_5min * max(record.duration_s, 1.0) / 300.0)))
    cols = max(12, scaled_cols)
    window_len = min(sample_window_frames, frames)
    if window_len < 64:
        return None

    y_min = np.zeros(cols, dtype=np.float32)
    y_max = np.zeros(cols, dtype=np.float32)
    duration = frames / rate
    for col_idx in range(cols):
        center_s = (col_idx + 0.5) * (duration / cols)
        center_frame = int(center_s * rate)
        start_frame = max(0, min(frames - window_len, center_frame - (window_len // 2)))
        mono = _read_pcm_window_mono(wav, start_frame, window_len)
        if mono.size == 0:
            y_min[col_idx] = 0.0
            y_max[col_idx] = 0.0
            continue
        y_min[col_idx] = float(np.min(mono))
        y_max[col_idx] = float(np.max(mono))

    return WaveformTile(
        x_start_ts=record.start_ts,
        x_end_ts=record.end_ts,
        y_min=y_min,
        y_max=y_max,
        source_kind="audio",
    )


def _build_audio_tile(
    record: IntervalRecord,
    cols_per_5min: int,
    fft_size: int,
    expected_rate: int | None = None,
) -> tuple[SpectrogramTile | None, np.ndarray | None, WaveformTile | None]:
    if not record.wav_path:
        return None, None, None
    try:
        with wave.open(str(record.wav_path), "rb") as wav:
            rate = wav.getframerate()
            frames = wav.getnframes()
            channels = wav.getnchannels()
            duration = frames / rate if rate else 0.0
            record.wav_sample_rate = rate
            record.wav_frames = frames
            record.wav_duration_s = duration
            if frames <= 0 or rate <= 0:
                return None, None, None
            if expected_rate and rate != expected_rate:
                # Spectra keeps a single frequency axis. Skip mismatched sample rates.
                return None, None, None

            scaled_cols = max(1, int(round(cols_per_5min * max(record.duration_s, 1.0) / 300.0)))
            cols = max(2, scaled_cols)
            window_len = min(fft_size, frames)
            if window_len < 128:
                return None, None, None

            hann = np.hanning(window_len).astype(np.float32)
            spec_cols: list[np.ndarray] = []
            waveform_tile = _build_waveform_tile_from_open_wav(
                wav,
                record,
                frames=frames,
                rate=rate,
                cols_per_5min=80,
                sample_window_frames=min(4096, frames),
            )

            for col_idx in range(cols):
                center_s = (col_idx + 0.5) * (duration / cols)
                center_frame = int(center_s * rate)
                start_frame = max(0, min(frames - window_len, center_frame - (window_len // 2)))
                mono = _read_pcm_window_mono(wav, start_frame, window_len)
                mono = mono * hann
                fft_vals = np.fft.rfft(mono)
                mag = np.abs(fft_vals)
                db = 20.0 * np.log10(mag + 1e-7)
                spec_cols.append(db.astype(np.float32))

            image = np.column_stack(spec_cols) if spec_cols else None
            if image is None or image.size == 0:
                return None, None, waveform_tile
            freq_axis = np.fft.rfftfreq(window_len, d=1.0 / rate).astype(np.float32)
            tile = SpectrogramTile(
                x_start_ts=record.start_ts,
                x_end_ts=record.end_ts,
                image_db=image,
                source_kind="audio",
            )
            return tile, freq_axis, waveform_tile
    except Exception:
        return None, None, None


def build_audio_spectrogram_tile(
    record: IntervalRecord,
    cols_per_5min: int,
    fft_size: int,
    expected_rate: int | None = None,
) -> tuple[SpectrogramTile | None, np.ndarray | None]:
    tile, freq_axis, _waveform_tile = _build_audio_tile(
        record,
        cols_per_5min=cols_per_5min,
        fft_size=fft_size,
        expected_rate=expected_rate,
    )
    return tile, freq_axis


def _build_band_tile(record: IntervalRecord) -> SpectrogramTile | None:
    if record.band_levels_db is None or record.band_levels_db.size == 0:
        return None
    image = np.repeat(record.band_levels_db[:, None].astype(np.float32), 2, axis=1)
    return SpectrogramTile(
        x_start_ts=record.start_ts,
        x_end_ts=record.end_ts,
        image_db=image,
        source_kind="bands",
    )


def _load_day_records(day_dir: Path, notes: list[str]) -> tuple[list[IntervalRecord], str]:
    xlsx_files = sorted(day_dir.glob("Overview140_*.xlsx"))
    if not xlsx_files:
        notes.append(f"No Overview140 workbook found in {day_dir.name}")
        return [], "LA90"

    wb = load_workbook(xlsx_files[0], data_only=True, read_only=True)
    ws = wb[wb.sheetnames[0]]

    rows = list(ws.iter_rows(values_only=True))
    if len(rows) < 5:
        notes.append(f"Workbook {xlsx_files[0].name} in {day_dir.name} has no data rows")
        return [], "LA90"

    header_row = rows[2]
    freq_header_row = rows[3] if len(rows) > 3 else ()

    header_names = [_normalize_header(v) for v in header_row]
    header_lookup = {name: idx for idx, name in enumerate(header_names) if name}

    file_col = header_lookup.get("File")
    date_col = header_lookup.get("Date")
    duration_col = header_lookup.get("Duration")
    laeq_col = header_lookup.get("LAeq")
    lafmax_col = header_lookup.get("LAFmax")

    if file_col is None or date_col is None:
        notes.append(f"Workbook {xlsx_files[0].name} in {day_dir.name} missing File/Date columns")
        return [], "LA90"

    perc_cols: list[tuple[int, str, int]] = []
    explicit_la90_col: tuple[int, str] | None = None
    explicit_la10_col: tuple[int, str] | None = None
    for idx, name in enumerate(header_names):
        if not name:
            continue
        lowered = name.lower().replace(" ", "")
        match = PERC_RE.match(name)
        if match:
            perc_cols.append((idx, name, int(match.group("idx"))))
        if lowered in {"la90", "laf90", "laeq90"} or "perc90" in lowered:
            explicit_la90_col = (idx, name)
        if lowered in {"la10", "laf10", "laeq10"} or "perc10" in lowered:
            explicit_la10_col = (idx, name)

    lfeq_col = header_lookup.get("Lfeq")
    band_cols: list[int] = []
    band_freqs: list[float] = []
    if lfeq_col is not None and freq_header_row:
        for col_idx in range(lfeq_col, len(freq_header_row)):
            hz = _parse_frequency_label_hz(freq_header_row[col_idx])
            if hz is None:
                if band_cols:
                    break
                continue
            band_cols.append(col_idx)
            band_freqs.append(hz)

    day_records: list[IntervalRecord] = []

    if explicit_la90_col:
        la90_label = explicit_la90_col[1]
    elif perc_cols:
        # NorXfer often exports generic percentile slots (Perc4/5/6). Use the lowest available value as LA90 proxy.
        la90_label = "LA90 proxy (min LAF,Perc*)"
        notes.append(
            f"{day_dir.name}: no explicit LA90 column in workbook; using lowest LAF,Perc* value as LA90 proxy"
        )
    else:
        la90_label = "LA90 (missing)"
        notes.append(f"{day_dir.name}: no LA90 or LAF,Perc* columns found")

    for row in rows[4:]:
        if file_col >= len(row):
            continue
        file_cell = row[file_col]
        if not isinstance(file_cell, str):
            continue
        nbf_name = file_cell.strip()
        if not nbf_name or not nbf_name.lower().endswith(".nbf"):
            continue

        date_val = row[date_col] if date_col < len(row) else None
        start_dt = _parse_date_cell(date_val)
        if start_dt is None:
            continue
        duration_val = row[duration_col] if duration_col is not None and duration_col < len(row) else None
        duration_s = _parse_duration_cell(duration_val) or 300.0

        laeq = _to_float(row[laeq_col]) if laeq_col is not None and laeq_col < len(row) else None
        lafmax = _to_float(row[lafmax_col]) if lafmax_col is not None and lafmax_col < len(row) else None

        percentile_values: dict[str, float] = {}
        for col_idx, label, _ in perc_cols:
            if col_idx >= len(row):
                continue
            value = _to_float(row[col_idx])
            if value is not None:
                percentile_values[label] = value
        if explicit_la10_col is not None and explicit_la10_col[0] < len(row):
            la10_value = _to_float(row[explicit_la10_col[0]])
            if la10_value is not None:
                percentile_values.setdefault(explicit_la10_col[1], la10_value)

        la90: float | None = None
        if explicit_la90_col is not None and explicit_la90_col[0] < len(row):
            la90 = _to_float(row[explicit_la90_col[0]])
        elif percentile_values:
            la90 = min(percentile_values.values())

        freq_axis_np: np.ndarray | None = None
        band_levels_np: np.ndarray | None = None
        if band_cols and band_freqs:
            band_vals: list[float] = []
            for col_idx in band_cols:
                if col_idx >= len(row):
                    band_vals.append(float("nan"))
                    continue
                band_value = _to_float(row[col_idx])
                band_vals.append(float("nan") if band_value is None else band_value)
            freq_axis_np = np.asarray(band_freqs, dtype=np.float32)
            band_levels_np = np.asarray(band_vals, dtype=np.float32)

        wav_path = _find_recording_wav(day_dir, nbf_name)
        if wav_path:
            wav_meta = _probe_wav(wav_path)
            if wav_meta is not None:
                ch, rate, frames, wav_dur = wav_meta
            else:
                ch = rate = frames = 0
                wav_dur = 0.0
        else:
            ch = rate = frames = 0
            wav_dur = 0.0

        record = IntervalRecord(
            day_folder=day_dir,
            nbf_name=nbf_name,
            nbf_path=day_dir / nbf_name,
            start_dt=start_dt,
            duration_s=duration_s,
            laeq=laeq,
            lafmax=lafmax,
            la90=la90,
            la90_label=la90_label,
            wav_path=wav_path,
            percentile_values=percentile_values,
            band_freqs_hz=freq_axis_np,
            band_levels_db=band_levels_np,
            wav_sample_rate=rate or None,
            wav_frames=frames or None,
            wav_duration_s=wav_dur or None,
        )
        day_records.append(record)

    wb.close()
    return day_records, la90_label


def _day_dirs(kit_path: Path) -> list[Path]:
    return sorted([p for p in kit_path.iterdir() if p.is_dir()])


def load_kit_dataset(
    kit_path: str | Path,
    progress_cb: ProgressCb | None = None,
    spectrogram_cols_per_5min: int = 8,
    spectrogram_fft_size: int = 2048,
    allow_excel_band_spectrogram_fallback: bool = False,
) -> KitDataset:
    kit_dir = Path(kit_path)
    if not kit_dir.exists():
        raise FileNotFoundError(f"Kit folder not found: {kit_dir}")
    if not kit_dir.is_dir():
        raise NotADirectoryError(f"Kit path is not a folder: {kit_dir}")

    notes: list[str] = []
    records: list[IntervalRecord] = []
    la90_label = "LA90"

    days = _day_dirs(kit_dir)
    if not days:
        raise ValueError(f"No day folders found in {kit_dir}")

    _emit(progress_cb, "Reading day workbooks", 0, max(1, len(days)))
    for i, day_dir in enumerate(days, start=1):
        day_records, day_la90_label = _load_day_records(day_dir, notes)
        if day_records:
            records.extend(day_records)
            la90_label = day_la90_label or la90_label
        _emit(progress_cb, "Reading day workbooks", i, len(days))

    if not records:
        raise ValueError(f"No interval records found in {kit_dir}")

    records.sort(key=lambda r: r.start_dt)

    # Spectrogram tiles: audio-derived by default (Excel band fallback optional).
    first_audio = next((r for r in records if r.wav_path and r.wav_sample_rate), None)
    expected_rate = first_audio.wav_sample_rate if first_audio else None

    spectrogram_tiles: list[SpectrogramTile] = []
    waveform_tiles: list[WaveformTile] = []
    freq_axis_hz: np.ndarray | None = None
    tile_value_samples: list[np.ndarray] = []

    _emit(progress_cb, "Building spectrogram", 0, len(records))
    for idx, record in enumerate(records, start=1):
        tile: SpectrogramTile | None = None
        waveform_tile: WaveformTile | None = None
        if record.wav_path:
            tile, tile_freq_axis, waveform_tile = _build_audio_tile(
                record,
                cols_per_5min=spectrogram_cols_per_5min,
                fft_size=spectrogram_fft_size,
                expected_rate=expected_rate,
            )
            if tile is not None and tile_freq_axis is not None and freq_axis_hz is None:
                freq_axis_hz = tile_freq_axis
            if waveform_tile is not None:
                waveform_tiles.append(waveform_tile)
            elif record.wav_path is not None:
                notes.append(f"{record.nbf_name}: audio found but spectrogram tile generation failed")
        if tile is None and allow_excel_band_spectrogram_fallback:
            tile = _build_band_tile(record)
            if tile is not None and freq_axis_hz is None and record.band_freqs_hz is not None:
                freq_axis_hz = record.band_freqs_hz.astype(np.float32)
        if tile is not None:
            spectrogram_tiles.append(tile)
            # Sample values for level scaling.
            if tile.image_db.size:
                flat = tile.image_db.ravel()
                if flat.size > 1024:
                    stride = max(1, flat.size // 1024)
                    tile_value_samples.append(flat[::stride])
                else:
                    tile_value_samples.append(flat)
        _emit(progress_cb, "Building spectrogram", idx, len(records))

    if freq_axis_hz is None:
        # Last-resort axis for empty spectrogram case
        freq_axis_hz = np.asarray([0.0, 1.0], dtype=np.float32)

    if tile_value_samples:
        all_vals = np.concatenate(tile_value_samples).astype(np.float32)
        finite_vals = all_vals[np.isfinite(all_vals)]
        if finite_vals.size:
            vmin = float(np.percentile(finite_vals, 5))
            vmax = float(np.percentile(finite_vals, 98))
            if math.isclose(vmin, vmax):
                vmax = vmin + 1.0
            levels = (vmin, vmax)
        else:
            levels = (0.0, 1.0)
    else:
        levels = (0.0, 1.0)

    return KitDataset(
        kit_path=kit_dir,
        records=records,
        la90_label=la90_label,
        freq_axis_hz=freq_axis_hz,
        spectrogram_tiles=spectrogram_tiles,
        waveform_tiles=waveform_tiles,
        spectrogram_levels=levels,
        notes=notes,
    )
