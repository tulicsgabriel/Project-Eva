"""Piper-based text-to-speech utilities for Eva."""

from __future__ import annotations

import io
import wave
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Tuple

from piper import PiperVoice

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIPER_DIR = PROJECT_ROOT / "models" / "piper"


def _locate_voice_files() -> Tuple[Path, Path]:
    if not PIPER_DIR.exists():
        raise FileNotFoundError(
            f"Piper voice directory missing: {PIPER_DIR}. Please add a voice model."
        )
    for model_path in sorted(PIPER_DIR.glob("*.onnx")):
        config_path = Path(str(model_path) + ".json")
        if config_path.exists():
            return model_path, config_path
    raise FileNotFoundError(
        "No Piper voice model (.onnx + .json) found in models/piper."
    )


@lru_cache(maxsize=1)
def _get_voice() -> PiperVoice:
    model_path, config_path = _locate_voice_files()
    return PiperVoice.load(str(model_path), config_path=str(config_path))


def speak(text: str) -> bytes:
    """Convert text to WAV audio bytes using Piper."""
    if not text:
        return b""
    
    voice = _get_voice()
    sample_rate = getattr(voice.config, "sample_rate", 16000)
    channels = getattr(voice.config, "num_channels", 1)
    
    print(f"[TTS] Starting synthesis for: {text[:50]}...")
    print(f"[TTS] Sample rate: {sample_rate}, Channels: {channels}")
    
    # The standard Piper API: synthesize() returns a generator of AudioChunk objects
    synthesize = getattr(voice, "synthesize", None)
    print(f"[TTS] synthesize available: {callable(synthesize)}")
    
    if callable(synthesize):
        try:
            print(f"[TTS] Calling synthesize()...")
            synth_generator = synthesize(text)
            print(f"[TTS] synthesize() returned: {type(synth_generator)}")
            
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, "wb") as wav_file:
                wav_file.setnchannels(channels)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                
                chunk_count = 0
                total_bytes = 0
                
                # Iterate through the generator of AudioChunk objects
                for chunk in synth_generator:
                    chunk_count += 1
                    print(f"[TTS] Got chunk {chunk_count}: type={type(chunk)}")
                    
                    # Handle piper.voice.AudioChunk objects
                    if hasattr(chunk, "audio_float_array"):
                        # AudioChunk has audio_float_array (numpy float32 array)
                        try:
                            import numpy as np
                            audio_array = chunk.audio_float_array
                            print(f"[TTS] Chunk has audio_float_array: shape={audio_array.shape}, dtype={audio_array.dtype}")
                            # Convert float32 [-1, 1] to int16 [-32768, 32767]
                            audio_int16 = (audio_array * 32767).astype(np.int16)
                            audio_bytes = audio_int16.tobytes()
                            print(f"[TTS] Converted to int16, writing {len(audio_bytes)} bytes")
                            wav_file.writeframes(audio_bytes)
                            total_bytes += len(audio_bytes)
                        except Exception as e:
                            print(f"[TTS] Failed to process audio_float_array: {e}")
                            continue
                    elif isinstance(chunk, bytes):
                        print(f"[TTS] Chunk is raw bytes, writing {len(chunk)} bytes")
                        wav_file.writeframes(chunk)
                        total_bytes += len(chunk)
                    elif isinstance(chunk, bytearray):
                        print(f"[TTS] Chunk is bytearray, writing {len(chunk)} bytes")
                        wav_file.writeframes(bytes(chunk))
                        total_bytes += len(chunk)
                    elif hasattr(chunk, "tobytes"):
                        try:
                            b = chunk.tobytes()
                            print(f"[TTS] Chunk.tobytes() gave {len(b)} bytes")
                            wav_file.writeframes(b)
                            total_bytes += len(b)
                        except (TypeError, ValueError) as e:
                            print(f"[TTS] chunk.tobytes() failed: {e}")
                            continue
                    else:
                        print(f"[TTS] Unknown chunk type: {type(chunk)}")
                
                print(f"[TTS] Processed {chunk_count} chunks, total {total_bytes} bytes of PCM data")
            
            result = wav_buffer.getvalue()
            print(f"[TTS] WAV file size: {len(result)} bytes (header=44 bytes)")
            if result and len(result) > 44:
                print(f"[TTS] ✓ Success!")
                return result
            else:
                print(f"[TTS] WAV too small: {len(result)} bytes")
                
        except Exception as e:
            print(f"[TTS] synthesize() failed: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
    
    raise RuntimeError("Could not synthesize speech with available Piper methods")

