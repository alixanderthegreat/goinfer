- **serve: transcription keeps a quiet voice in a clip with a loud one.** A window with only a speaker more than 35 dB under the clip's loud
  parts was skipped as silence. It is now also measured against its own background noise. Sound that starts in a silent window's
  last 90 ms is no longer passed over, and only the last 64 KiB of a `prompt` is read.
