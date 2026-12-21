from __future__ import annotations

import time
from typing import Any, Callable

from app.config.settings import Settings
from app.voice.core import (
    AudioInput,
    AudioStreamManager,
    SoundDeviceAudioDeviceManager,
    VoiceActivityDetector,
    VoiceController,
)
from app.voice.local_providers import (
    FasterWhisperRecognizer,
    pcm16_to_float32,
    resolve_cached_whisper_model,
)
from app.voice.providers import MockTextToSpeechEngine
from app.voice.wake_word_providers import OpenWakeWordDetector, resample_pcm16


def run_voice_check(
    settings: Settings,
    *,
    playback: bool = False,
    output: Callable[[str], Any] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    if settings.stt_provider != "faster-whisper":
        output(
            "Voice check requires STT_PROVIDER=faster-whisper; "
            "no alternate model will be selected."
        )
        return 2
    model_path = resolve_cached_whisper_model(settings.stt_model)
    if model_path is None:
        output(
            "Configured Faster-Whisper model is not cached locally: "
            f"{settings.stt_model}"
        )
        return 2

    recognizer = FasterWhisperRecognizer(
        model_path=settings.stt_model,
        language=settings.stt_language,
        compute_type="int8",
        vocabulary_hint=settings.stt_vocabulary_hint,
        beam_size=settings.stt_beam_size,
        no_speech_threshold=settings.stt_no_speech_threshold,
        sample_rate=settings.voice_sample_rate,
        channels=1,
    )
    try:
        recognizer.warm_up()
    except Exception as exc:
        output(f"Unable to load the configured local speech model: {exc}")
        return 2

    device_id = settings.input_device or "default"
    try:
        devices = SoundDeviceAudioDeviceManager().list_input_devices()
    except RuntimeError as exc:
        output(f"Unable to inspect microphone devices: {exc}")
        return 2
    selected_device = next(
        (device for device in devices if device.device_id == str(device_id)),
        None,
    )
    if device_id == "default":
        selected_device = next(
            (device for device in devices if device.is_default), None
        )
    output(
        "Microphone: "
        + (
            f"{selected_device.name} (device {selected_device.device_id})"
            if selected_device is not None
            else f"{device_id} (default device)"
        )
    )
    output(
        "Whisper: "
        f"{recognizer._model_identifier()} | {model_path} | "
        f"CPU INT8 | language={settings.stt_language} | "
        f"beam_size={settings.stt_beam_size}"
    )
    output(
        "Capture: requested 16000 Hz mono PCM16; "
        f"pre-roll={settings.vad_pre_roll_ms} ms; "
        f"end silence={settings.vad_silence_timeout:.2f} s; "
        f"minimum speech={settings.vad_min_speech_duration:.2f} s; "
        f"maximum={settings.voice_max_utterance_seconds:.1f} s."
    )

    microphone = AudioInput(
        device_id=device_id,
        sample_rate=16000,
        channels=1,
        chunk_size=settings.voice_chunk_size,
    )
    stream = AudioStreamManager(microphone)
    vad = VoiceActivityDetector(
        silence_timeout=settings.vad_silence_timeout,
        threshold=settings.vad_threshold,
        pre_roll_ms=settings.vad_pre_roll_ms,
        neural_enabled=settings.vad_neural_enabled,
        neural_threshold=settings.vad_neural_threshold,
    )
    controller = VoiceController(
        object(),
        recognizer=recognizer,
        tts=MockTextToSpeechEngine(),
        enabled=True,
        settings=settings,
        audio_stream=stream,
        activity_detector=vad,
    )

    try:
        stream.start_stream()
        for value in (3, 2, 1):
            output(f"Recording begins in {value}...")
            sleep(1.0)
        output("Speak one utterance now.")
        frames: list[bytes] = []
        speech_started = False
        capture_started_at = time.monotonic()
        last_frame_at = capture_started_at
        max_duration = max(
            1.0, float(settings.voice_max_utterance_seconds)
        )
        while time.monotonic() - capture_started_at < max_duration:
            chunk = stream.read_chunk(timeout=0.1)
            if not chunk:
                if (
                    speech_started
                    and time.monotonic() - last_frame_at >= vad.silence_timeout
                ):
                    vad.finish_active_speech()
                    break
                continue
            last_frame_at = time.monotonic()
            state = vad.process_audio_frame(
                chunk, sample_rate=microphone.capture_sample_rate
            )
            if state == "start":
                speech_started = True
                frames.extend(vad.take_pre_roll())
            elif speech_started:
                frames.append(chunk)
            if state == "end" and speech_started:
                break

        if not speech_started:
            output("No speech activity detected; no transcription was requested.")
            return 1
        audio = b"".join(frames)
        duration = len(audio) / (
            2 * max(1, microphone.capture_sample_rate)
            * microphone.capture_channels
        )
        voiced_duration = vad.last_speech_duration_seconds
        if voiced_duration < settings.vad_min_speech_duration:
            output(
                "Recording rejected as too short or unreliable "
                f"({voiced_duration:.2f} s of detected speech)."
            )
            return 1

        import numpy

        samples = pcm16_to_float32(audio, channels=microphone.capture_channels)
        peak = float(abs(samples).max()) if samples.size else 0.0
        clipping = float((abs(samples) >= 0.999).mean()) if samples.size else 0.0
        rms = float(numpy.mean(samples * samples) ** 0.5) if samples.size else 0.0
        output(
            f"Audio: {duration:.2f} s | RMS={rms:.4f} | peak={peak:.4f} | "
            f"clipped samples={clipping * 100:.3f}% | "
            f"capture rate={microphone.capture_sample_rate} Hz"
        )
        if vad.neural_vad_error:
            output(
                "VAD: local Silero model unavailable "
                f"({vad.neural_vad_error}); energy detector was used."
            )
        else:
            output(
                "VAD: "
                + ("local Silero neural VAD" if vad._neural_vad_loaded else "energy detector")
            )
        if playback:
            import sounddevice

            playback_samples = numpy.asarray(samples, dtype=numpy.float32)
            output("Playing the in-memory recording locally.")
            sounddevice.play(
                playback_samples,
                samplerate=microphone.capture_sample_rate,
                blocking=True,
            )

        recognizer.sample_rate = microphone.capture_sample_rate
        recognizer.channels = microphone.capture_channels

        paths = (
            ("Direct transcription", recognizer.recognize_audio),
            ("Continuous capture path", controller._recognize_audio),
            ("Wake conversation path", controller._recognize_audio),
        )
        for label, transcribe in paths:
            started_at = time.monotonic()
            result = transcribe(audio)
            elapsed_ms = (time.monotonic() - started_at) * 1000
            output(
                f"{label} ({elapsed_ms:.0f} ms, "
                f"confidence={result.confidence:.3f}): "
                f"{result.transcript or '[no transcript]'}"
            )
            if result.error is not None:
                output(
                    f"{label} error: {result.error.code}: "
                    f"{result.error.message}"
                )
                return 2
        output(
            "Diagnostic transcripts remain in this process only. "
            "No AI provider or action executor was called."
        )
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        output(f"Voice check failed: {exc}")
        return 2
    finally:
        stream.release()


def _wake_advice(scores: list[float], noise: float, current: float, dropped: int) -> str:
    """Suggest a trial only when most measured peaks support it. Never persist."""
    if dropped or len(scores) < 3:
        return "Repeat the check with at least three attempts and no dropped chunks."
    if noise >= current:
        return "Background reached the threshold. Check for false wakes before changing sensitivity."
    if all(score >= current for score in scores):
        return "All peaks reached the current threshold. Test ordinary conversation for false wakes."
    # Require at least 80% coverage and a margin over the measured noise.
    target = sorted(scores)[len(scores) // 5]
    candidate = min(90, int(target * 100)) / 100
    if candidate < 0.25 or candidate < noise + 0.05 or candidate >= current:
        return "No reliable lower threshold from this sample. Check microphone position and repeat."
    count = sum(score >= candidate for score in scores)
    return (f"Trial threshold {candidate:.2f} would cover {count}/{len(scores)} recorded peaks. "
            "Check for false wakes. No setting changed.")


def run_wake_check(
    settings: Settings,
    *,
    output: Callable[[str], Any] = print,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    input_factory: Callable[..., AudioInput] = AudioInput,
    detector_factory: Callable[..., OpenWakeWordDetector] = OpenWakeWordDetector,
    attempts: int = 5,
    background_seconds: float = 3.0,
    attempt_seconds: float = 5.0,
) -> int:
    if attempts < 5 or background_seconds <= 0 or attempt_seconds <= 0:
        raise ValueError("Wake diagnostics require five attempts and positive durations.")
    if settings.wake_word_provider != "openwakeword":
        output("Wake check requires WAKE_WORD_PROVIDER=openwakeword.")
        return 2

    detector = detector_factory(
        wake_phrase=settings.wake_word,
        model_path=settings.wake_word_model,
        asset_dir=settings.wake_word_asset_dir,
        threshold=settings.wake_word_threshold,
    )
    device_id = settings.input_device or "default"
    output(
        f"Wake model: {settings.wake_word_model} | provider=openwakeword | "
        f"threshold={settings.wake_word_threshold:.2f} | "
        "local inference | target=16000 Hz mono PCM16"
    )
    try:
        devices = SoundDeviceAudioDeviceManager().list_input_devices()
    except RuntimeError as exc:
        output(f"Unable to inspect microphone devices: {exc}")
        return 2
    selected_device = next(
        (device for device in devices if device.device_id == str(device_id)),
        None,
    )
    if device_id == "default":
        selected_device = next(
            (device for device in devices if device.is_default), None
        )
    output(
        "Microphone: "
        + (
            f"{selected_device.name} (device {selected_device.device_id})"
            if selected_device is not None
            else f"{device_id} (default device)"
        )
    )
    status = detector.get_status()
    if not status.get("available", False):
        output(
            "The configured local OpenWakeWord model or feature assets are unavailable; "
            "no model will be downloaded."
        )
        return 2

    microphone = input_factory(
        device_id=device_id,
        sample_rate=settings.voice_sample_rate,
        channels=1,
        chunk_size=settings.voice_chunk_size,
    )
    stream = AudioStreamManager(microphone)

    def observe(duration: float) -> tuple[float, float, float, bool, float | None]:
        deadline = monotonic() + duration
        max_score = 0.0
        max_rms = 0.0
        peak_level = 0.0
        detected = False
        detection_latency = None
        observed_drops = microphone.dropped_chunks
        started = deadline - duration
        while monotonic() < deadline:
            remaining = deadline - monotonic()
            chunk = stream.read_chunk(timeout=min(0.1, max(0.0, remaining)))
            if not chunk:
                sleep(min(0.01, max(0.0, remaining)))
                continue
            if microphone.dropped_chunks != observed_drops:
                # Match standby behavior across discontinuities.
                detector.reset_state()
                observed_drops = microphone.dropped_chunks
            samples = _wake_diagnostic_samples(
                chunk, microphone.capture_sample_rate
            )
            if samples.size:
                max_rms = max(
                    max_rms,
                    float((samples.astype("float32") ** 2).mean() ** 0.5) / 32768.0,
                )
                peak_level = max(
                    peak_level,
                    float(abs(samples.astype("int32")).max()) / 32768.0,
                )
            result = detector.detect_audio_result(samples.tobytes())
            if result.error is not None:
                raise RuntimeError(
                    f"Wake inference failed: {result.error.code}: {result.error.message}"
                )
            max_score = max(max_score, result.confidence)
            if result.detected and not detected:
                detected = True
                detection_latency = max(0.0, monotonic() - started)
        return max_score, max_rms, peak_level, detected, detection_latency

    try:
        detector.start()
        stream.start_stream()
        output(
            f"Capture ready: {microphone.capture_sample_rate} Hz mono PCM16; "
            "background noise observation begins."
        )
        noise_score, noise_rms, noise_peak, _, _ = observe(background_seconds)
        output(
            f"Background ({background_seconds:.1f} s): peak score={noise_score:.3f} | "
            f"RMS={noise_rms:.4f} | peak={noise_peak:.4f}"
        )

        detector.reset_state()
        attempt_scores: list[float] = []
        detected_scores: list[float] = []
        for attempt in range(1, attempts + 1):
            detector.reset_state()
            output(
                f'Attempt {attempt}/{attempts}: say "{settings.wake_word}" '
                f"once now ({attempt_seconds:.1f} seconds)."
            )
            score, rms, peak, detected, latency = observe(attempt_seconds)
            attempt_scores.append(score)
            if detected:
                detected_scores.append(score)
            latency_text = f"{latency * 1000:.0f} ms" if latency is not None else "n/a"
            output(
                f"Attempt {attempt}: peak score={score:.3f} | "
                f"{'detected' if detected else 'not detected'} | "
                f"latency={latency_text} | RMS={rms:.4f} | peak={peak:.4f}"
            )

        dropped = microphone.dropped_chunks
        output(f"Dropped microphone chunks: {dropped}")
        output(f"Wake detections: {len(detected_scores)}/{len(attempt_scores)} "
               f"at threshold {settings.wake_word_threshold:.2f}.")
        output(_wake_advice(attempt_scores, noise_score, settings.wake_word_threshold, dropped))
        output(
            "Diagnostic audio remained in memory only. No AI provider or task "
            "execution was initialized."
        )
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        output(f"Wake check failed: {exc}")
        return 2
    finally:
        try:
            detector.stop()
        finally:
            stream.release()


def _wake_diagnostic_samples(audio: bytes, sample_rate: int):
    import numpy

    data = resample_pcm16(audio, sample_rate, 16000)
    if not data:
        return numpy.empty(0, dtype=numpy.int16)
    return numpy.frombuffer(data, dtype=numpy.int16)
