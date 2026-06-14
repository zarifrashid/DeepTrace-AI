"""
Compatibility entrypoint.

The original Stage 4 plan used WhisperX, but on this Windows machine full
WhisperX was blocked by Application Control while loading a native DLL.
This wrapper keeps the old command working and runs the stable faster-whisper
fallback that still creates transcription.json with word-level timestamps.
"""

try:
    from stage4_faster_whisper_transcribe import main, run_stage4
except ImportError:
    main = None
    run_stage4 = None


if __name__ == "__main__":
    if main is None:
        raise SystemExit(
            "stage4_faster_whisper_transcribe could not be imported "
            "(faster_whisper_not_installed); stage4_whisperx_transcribe is a "
            "compatibility wrapper and cannot run without it."
        )
    main()
