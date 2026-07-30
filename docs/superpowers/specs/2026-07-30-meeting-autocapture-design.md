# Meeting auto-capture

Turn the daily Teams-meeting workflow from six manual steps into zero.

## The problem

Today a meeting costs six hand-operated steps: start Voice Memos, export the
`.m4a`, open Audio2Text, upload, copy the transcript, paste it into claude.ai and
ask for a summary. Four of those six are pure carrying.

Two things keep the workflow stuck where it is:

- **Voice Memos records through the microphone.** The mic picks up the other
  participants second-hand off the speakers, along with the room. That is the
  single largest source of transcription error in the current setup.
- **The in-app summariser is not used.** Local Ollama output is not good enough,
  an Anthropic API key would be a second bill on top of the Claude Team seat, and
  a one-shot summary would not replace the back-and-forth that follows it.

## What was verified before designing

Every load-bearing assumption was executed on the target machine (macOS 26.5.1,
Apple Silicon), not reasoned about:

| Question | Result |
|---|---|
| Does `claude -p` summarise on the existing Team seat? | Yes — Vietnamese output, no API spend |
| Can `screencapture` capture system audio? | **No.** The binary exposes only `captureMicrophone` / `setMicrophoneCaptureDeviceID:` |
| Can system audio be captured without BlackHole? | Yes — CoreAudio process tap, 359 936 frames @ 48 kHz, peak 0.36 |
| Can the microphone be captured at the same time? | Yes — `ffmpeg -f avfoundation -i ":1"` |
| Can a Teams call be detected automatically? | Yes — per-process `piri`/`piro` flags read and observed flipping |

The `screencapture` result killed the first draft of this design, which assumed
Cmd+Shift+5 could capture system audio on macOS 26. It cannot.

One gap remains: the tap has not been exercised during a live Teams call, because
that cannot be staged here. The global tap works and the Teams processes are
enumerable, so the risk is low, but the first real meeting is the confirmation.

## Design

```
Teams call starts
      │  CoreAudio poll sees com.microsoft.teams2* mic=true for >20s
      ▼
a2t-record ─┬─ process tap ──► them.wav   participants, straight off the app
            └─ ffmpeg mic  ──► me.wav     the user
      │  mic=false for >45s → stop
      ▼
transcribe both tracks (MLX turbo, ~21x realtime)
      ▼
claude -p ──► summary
      ▼
~/Meetings/2026-07-30-1400/
    meeting.m4a, transcript.txt, transcript.srt, summary.md, CLAUDE.md
      ▼
macOS notification
```

Manual start/stop stays available as the fallback path.

### Two tracks, two speakers

Because the microphone and the tap are separate captures, the transcript can be
labelled `[Tôi]` / `[Họ]` without any diarisation model. This is the one
capability the folder-watcher approach was missing. It costs a second ASR pass —
about six minutes for a sixty-minute meeting, in the background.

### Components

| File | Responsibility |
|---|---|
| `desktop/recorder/a2t-record.swift` | `--watch` emits Teams audio state as JSON lines; `--record` taps system audio to a WAV until SIGTERM |
| `core/claude_cli_provider.py` | `LLMProvider` implemented over `claude -p` |
| `core/meeting_recorder.py` | Drives the tap and the mic, mixes, writes the output folder |
| `server.py` | `/meeting/start`, `/meeting/stop`, `/meeting/status`, watcher and pipeline |
| `app.py` | Record button, live status, recent meetings |

`transcriber.py`, `asr_backend.py`, `summarizer.py` and `translator.py` are not
touched. `ClaudeCLIProvider` satisfies the existing `LLMProvider` ABC, so
summarisation and translation inherit Claude-quality output for free.

### Error handling

- The Swift helper is optional. If it is missing or fails to compile, the
  meeting endpoints report unavailable and the existing upload flow is untouched.
- If the tap fails mid-recording the mic track is still written, so a meeting is
  degraded rather than lost.
- `claude -p` failure leaves the transcript on disk and reports the error; the
  transcript is the artefact worth protecting, the summary is regenerable.
- Auto-detect never deletes a recording it started. Runs shorter than the
  minimum duration are discarded only after transcription finds no speech.

### Testing

Unit tests cover the pure logic: JSON-line parsing from the watcher, the
start/stop state machine and its thresholds, output-folder naming, the
`claude -p` argument construction and its failure modes. The audio path itself is
verified by a real recording round-trip, not mocked.

## What implementation changed

Four things the design got wrong, each found by running the thing rather than
reasoning about it.

**Speaker bleed was missed entirely.** The first end-to-end run played four
Vietnamese sentences through the laptop speakers; the microphone heard them and
transcribed them too, so every sentence appeared twice — once as `[Họ]`, once
as `[Tôi]`. The feature the two-track design existed to provide was actively
producing wrong attribution. `drop_echo_segments` compares overlapping segments
across the tracks and keeps the tap's copy: measured similarity was 0.78-0.96
for bleed and 0.26-0.33 for genuine exchanges, so the threshold sits at 0.55.
Headphones make the problem disappear, but the tool cannot assume them.

**The two captures do not start together.** ffmpeg spends around three seconds
opening the input device while the tap is already running. Worse, the first
implementation resolved the microphone index *between* the two spawns, adding
its own two seconds. Device resolution now happens before either process starts,
and the residual lag is measured per recording — both captures stop together, so
the difference in file length is exactly the lag — and applied with
`shift_segments`.

**Tapping only the call app risks losing the meeting.** Narrowing the tap to the
Teams processes snapshots the process list at start; if the process that ends up
carrying the audio spawns later, the tap records silence and says nothing. A test
run produced `seconds: 0, silent: true` this way. The default is now a global
tap, with a silence warning after 45 seconds.

**Whisper fills trailing silence with noise.** A recording ended with ~200 "・"
characters, which reached the transcript and would have been paid for again at
summary time. `drop_degenerate_segments` removes runs of a single repeated
character.

## Known limits

- Auto-detect recognises Teams only. Zoom and Meet need their bundle IDs added.
- `claude -p` consumes the Claude plan's usage allowance.
- macOS will prompt once for audio-recording permission.
- The start threshold drops roughly the first twenty seconds of a call, and
  ffmpeg's device-open lag drops about three more from the user's own track.
- A global tap records any other audio playing at the time.
- Echo removal is textual, so a user who genuinely repeats what was just said
  verbatim, within three seconds, loses that line.
- Recording participants is the user's responsibility to have cleared.
