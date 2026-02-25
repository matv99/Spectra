from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

from .models import KitDataset


class TimelineAudioPlayer(QObject):
    playheadTsChanged = Signal(float)
    bufferWindowChanged = Signal(float, float, bool)
    volumeChanged = Signal(float)
    mutedChanged = Signal(bool)
    stateTextChanged = Signal(str)
    playbackActiveChanged = Signal(bool)
    errorText = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._dataset: KitDataset | None = None
        self._current_interval_idx: int | None = None
        self._pending_seek_ms: int | None = None
        self._pending_autoplay = False
        self._resume_on_loaded = False
        self._buffer_progress = 0.0
        self._buffer_anchor_ms: int = 0

        self._audio_output = QAudioOutput(self)
        self._player = QMediaPlayer(self)
        self._player.setAudioOutput(self._audio_output)

        self._player.positionChanged.connect(self._on_position_changed)
        self._player.mediaStatusChanged.connect(self._on_media_status_changed)
        self._player.playbackStateChanged.connect(self._on_playback_state_changed)
        self._player.errorOccurred.connect(self._on_error)
        try:
            self._player.bufferProgressChanged.connect(self._on_buffer_progress_changed)
        except Exception:
            pass
        try:
            self._audio_output.volumeChanged.connect(self._on_volume_changed)
        except Exception:
            pass
        try:
            self._audio_output.mutedChanged.connect(self._on_muted_changed)
        except Exception:
            pass

    @property
    def dataset(self) -> KitDataset | None:
        return self._dataset

    @property
    def current_interval_idx(self) -> int | None:
        return self._current_interval_idx

    @property
    def current_player(self) -> QMediaPlayer:
        return self._player

    def volume(self) -> float:
        try:
            return float(self._audio_output.volume())
        except Exception:
            return 0.95

    def set_volume(self, volume: float) -> None:
        v = max(0.0, min(1.0, float(volume)))
        try:
            self._audio_output.setVolume(v)
        except Exception:
            return
        self.volumeChanged.emit(v)

    def is_muted(self) -> bool:
        try:
            return bool(self._audio_output.isMuted())
        except Exception:
            return False

    def set_muted(self, muted: bool) -> None:
        try:
            self._audio_output.setMuted(bool(muted))
        except Exception:
            return
        self.mutedChanged.emit(bool(muted))

    def toggle_muted(self) -> None:
        self.set_muted(not self.is_muted())

    def set_dataset(self, dataset: KitDataset | None) -> None:
        self.stop()
        self._dataset = dataset
        self._current_interval_idx = None
        self._pending_seek_ms = None
        self._pending_autoplay = False
        self._resume_on_loaded = False
        self._buffer_progress = 0.0
        self._buffer_anchor_ms = 0
        self.bufferWindowChanged.emit(0.0, 0.0, False)
        self.stateTextChanged.emit("Ready" if dataset else "No dataset loaded")

    def has_media_loaded(self) -> bool:
        return self._current_interval_idx is not None

    def is_playing(self) -> bool:
        return self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def stop(self) -> None:
        self._player.stop()
        self._pending_seek_ms = None
        self._pending_autoplay = False
        self._resume_on_loaded = False
        self._buffer_progress = 0.0
        self._buffer_anchor_ms = 0
        self.bufferWindowChanged.emit(0.0, 0.0, False)
        self.playbackActiveChanged.emit(False)

    def pause(self) -> None:
        self._player.pause()

    def play(self) -> None:
        if self._current_interval_idx is None:
            self.stateTextChanged.emit("No audio selected")
            return
        self._player.play()

    def toggle_play_pause(self) -> None:
        if self.is_playing():
            self.pause()
        else:
            self.play()

    def seek_to_ts(self, ts: float, auto_play: bool = False) -> bool:
        dataset = self._dataset
        if dataset is None:
            self.stateTextChanged.emit("No dataset loaded")
            return False

        interval_idx = dataset.find_interval_index_for_ts(ts)
        if interval_idx is None:
            interval_idx = dataset.nearest_interval_index(ts)
        if interval_idx is None:
            self.stateTextChanged.emit("No intervals available")
            return False

        interval_idx = dataset.next_audio_interval_index(interval_idx, step=1) or dataset.next_audio_interval_index(interval_idx, step=-1)
        if interval_idx is None:
            self.stateTextChanged.emit("No audio files available in this kit")
            return False

        record = dataset.records[interval_idx]
        if not record.wav_path:
            self.stateTextChanged.emit("Selected interval has no audio")
            return False

        offset_ms = max(0, int(round((ts - record.start_ts) * 1000.0)))
        if record.wav_duration_s is not None:
            offset_ms = min(offset_ms, int(record.wav_duration_s * 1000.0))

        same_interval = (self._current_interval_idx == interval_idx)
        self._pending_autoplay = auto_play
        self._pending_seek_ms = offset_ms
        self._buffer_anchor_ms = offset_ms
        self._buffer_progress = 0.0

        if same_interval:
            self._player.setPosition(offset_ms)
            if auto_play:
                self._player.play()
            self.stateTextChanged.emit(f"Seek {record.nbf_name} @ {offset_ms/1000:.1f}s")
            self.playheadTsChanged.emit(record.start_ts + offset_ms / 1000.0)
            self._emit_buffer_window()
            return True

        self._current_interval_idx = interval_idx
        self._resume_on_loaded = auto_play
        self._load_source(record.wav_path)
        self.stateTextChanged.emit(f"Loaded {record.nbf_name}")
        self.playheadTsChanged.emit(record.start_ts + offset_ms / 1000.0)
        self._emit_buffer_window()
        return True

    def _load_source(self, wav_path: Path) -> None:
        url = QUrl.fromLocalFile(str(wav_path))
        self._player.setSource(url)

    def _on_position_changed(self, position_ms: int) -> None:
        dataset = self._dataset
        idx = self._current_interval_idx
        if dataset is None or idx is None or idx >= len(dataset.records):
            return
        record = dataset.records[idx]
        ts = record.start_ts + (position_ms / 1000.0)
        self.playheadTsChanged.emit(ts)
        self._emit_buffer_window()

    def _on_media_status_changed(self, status: QMediaPlayer.MediaStatus) -> None:
        if status == QMediaPlayer.MediaStatus.LoadedMedia:
            if self._pending_seek_ms is not None:
                self._player.setPosition(self._pending_seek_ms)
            if self._resume_on_loaded or self._pending_autoplay:
                self._player.play()
            self._resume_on_loaded = False
        elif status == QMediaPlayer.MediaStatus.EndOfMedia:
            self._advance_to_next_interval()
        elif status == QMediaPlayer.MediaStatus.InvalidMedia:
            self.errorText.emit("Invalid media file")
        self._emit_buffer_window()

    def _advance_to_next_interval(self) -> None:
        dataset = self._dataset
        idx = self._current_interval_idx
        if dataset is None or idx is None:
            return
        next_idx = dataset.next_audio_interval_index(idx + 1, step=1)
        if next_idx is None:
            self.stateTextChanged.emit("Playback finished")
            self.playbackActiveChanged.emit(False)
            return
        next_record = dataset.records[next_idx]
        if not next_record.wav_path:
            self.stateTextChanged.emit("Playback finished")
            self.playbackActiveChanged.emit(False)
            return
        self._current_interval_idx = next_idx
        self._pending_seek_ms = 0
        self._pending_autoplay = True
        self._resume_on_loaded = True
        self._buffer_anchor_ms = 0
        self._buffer_progress = 0.0
        self._load_source(next_record.wav_path)
        self.stateTextChanged.emit(f"Advancing to {next_record.nbf_name}")
        self.playheadTsChanged.emit(next_record.start_ts)
        self._emit_buffer_window()

    def _on_playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.playbackActiveChanged.emit(playing)
        if state == QMediaPlayer.PlaybackState.PlayingState:
            self.stateTextChanged.emit("Playing")
        elif state == QMediaPlayer.PlaybackState.PausedState:
            self.stateTextChanged.emit("Paused")
        else:
            self.stateTextChanged.emit("Stopped")

    def _on_error(self, *args) -> None:
        err_text = self._player.errorString() or "Audio playback error"
        self.errorText.emit(err_text)
        self.bufferWindowChanged.emit(0.0, 0.0, False)

    def _on_buffer_progress_changed(self, progress: float) -> None:
        try:
            self._buffer_progress = max(0.0, min(1.0, float(progress)))
        except Exception:
            self._buffer_progress = 0.0
        self._emit_buffer_window()

    def _on_volume_changed(self, volume: float) -> None:
        try:
            self.volumeChanged.emit(float(volume))
        except Exception:
            self.volumeChanged.emit(0.0)

    def _on_muted_changed(self, muted: bool) -> None:
        self.mutedChanged.emit(bool(muted))

    def _emit_buffer_window(self) -> None:
        dataset = self._dataset
        idx = self._current_interval_idx
        if dataset is None or idx is None or not (0 <= idx < len(dataset.records)):
            self.bufferWindowChanged.emit(0.0, 0.0, False)
            return
        rec = dataset.records[idx]
        if not rec.wav_path:
            self.bufferWindowChanged.emit(0.0, 0.0, False)
            return
        total_s = float(rec.wav_duration_s if rec.wav_duration_s is not None else rec.duration_s)
        total_s = max(0.05, total_s)
        anchor_s = max(0.0, min(total_s, float(self._buffer_anchor_ms) / 1000.0))
        if self._buffer_progress <= 0.0:
            pos_s = max(0.0, float(self._player.position()) / 1000.0)
            buf_start_s = min(anchor_s, pos_s)
            buf_end_s = min(total_s, max(pos_s, buf_start_s + 0.15))
        else:
            buf_start_s = anchor_s
            remaining_s = max(0.0, total_s - buf_start_s)
            buf_end_s = min(total_s, buf_start_s + (remaining_s * self._buffer_progress))
        if buf_end_s <= buf_start_s:
            buf_end_s = min(total_s, buf_start_s + 0.05)
        self.bufferWindowChanged.emit(
            float(rec.start_ts + buf_start_s),
            float(rec.start_ts + buf_end_s),
            True,
        )
