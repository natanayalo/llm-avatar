# Real-Time LLM Avatar – Plan

## Current State
- Voice-activated capture with RMS-based VAD, offline Whisper transcription, Ollama LLM, Edge TTS playback.
- Synchronous, chunked pipeline (no streaming); history bounded locally.

## Near-Term Improvements
- Streaming ASR: switch to faster-whisper with VAD or another low-latency streaming ASR; emit partial hypotheses for quicker LLM starts.
- TTS streaming: stream Edge TTS audio as it’s generated to reduce time-to-speech.
- Pipeline concurrency: async/worker pipeline so capture, ASR, LLM, and TTS can overlap; support cancelling stale generations.
- Latency tuning: adjust chunk sizes, VAD thresholds, and choose faster models; prefer GPU acceleration where available.
- UX loops: handle wake word/push-to-talk modes; add visual cues (VU meter, “thinking”, “speaking” states).
- Context control: add summarization or rolling window policies beyond hard truncation; persist persona/system prompt centrally.

## Validation
- Measure end-to-end latency (speech start → TTS start) and per-stage timings.
- Test under noisy conditions and silence/short utterance edges.
- Record failures (ASR confidence drops, TTS errors, audio I/O issues) with clear user feedback.

## Longer-Term Ideas
- Multimodal avatar: lip-sync/viseme timing driven by TTS phoneme timing.
- Interruptibility: allow user barge-in to cancel current TTS/LLM.
- Tool use: structured tool-calling or function routing for tasks (search, control apps, RAG).
