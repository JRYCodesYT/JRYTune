# JRYTune

I made my own pitch correction app in Python because I literally can’t sing.

## Download

[**Download JRYTune**](https://github.com/JRYCodesYT/JRYTune/releases)

- **Windows (x64):** download the Windows ZIP, extract it, and open `JRYTune.exe`.
- **macOS:** choose Apple Silicon (M-series) or Intel (x64), extract the ZIP, and open `JRYTune.app`.
- **Linux (x64):** extract the `.tar.gz` and launch `JRYTune/JRYTune`. A compatible Linux desktop and PortAudio (`libportaudio2` on Debian/Ubuntu) may be needed.

The Windows and macOS packages are not officially signed or notarized. Verify the downloaded file against the release checksums.

## How to use it

- **Record** a vocal or **Open WAV** to import a 16-bit PCM WAV.
- Adjust **Correction** (how far pitch moves toward the closest note) and **Retune Time** (how quickly it gets there).
- Click **Tune**. Use **Before** and **After** to listen, spacebar to play/pause, or the timeline to seek.
- Click **Save WAVs** to export your original and tuned recordings.

Everything runs locally. No API key or cloud processing required. Best suited to one voice at a time.

## Build from source

For developers, install Python 3.11 or 3.12 with Tkinter, download or clone the repository, and run:

```bash
python -m pip install -r requirements.txt
python JRYTune.py
```

Source tests: `python -m unittest -v test_jrytune`. The desktop packaging workflow runs a native self-test on each platform.

Optional Windows knob sound: place your own 16-bit PCM `ratchet.wav` next to the app.

## License and credits

JRYTune is licensed under GPL-3.0. See [LICENSE](LICENSE).

The app uses NumPy, sounddevice, Tkinter and the [Praat-Parselmouth](https://github.com/YannickJadoul/Parselmouth) pitch engine (GPL-3.0-or-later), which includes Praat. JRYTune uses pitch-synchronous overlap-add to preserve the duration of the original recording.
