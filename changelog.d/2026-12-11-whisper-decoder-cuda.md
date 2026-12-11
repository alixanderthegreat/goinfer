- **Whisper's decoder runs on the GPU under `--backend cuda` (#168).** It was the CPU's, with only the encoder on the card. Float32, like
  the encoder; large-v3-turbo's takes 0.8 GB, and stays on the CPU if that does not fit. On an RTX 3050 a token goes from 16.4 ms to 4.1 and
  a 151 s clip from 12.2 s to 7.2, with the same 378 tokens and segment times as the decoder on the CPU.
