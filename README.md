# JRYTune

A homemade pitch correction app built in Python because I literally can't sing.

## Run it

1. Install Python 3.11 or 3.12 with Tkinter. On Windows, the official Python installer includes Tkinter.
2. Download the repository using **Code → Download ZIP**, then extract it.
3. Open a terminal in the extracted folder and run:

```bash
python -m pip install -r requirements.txt
python JRYTune.py
```

## How to use it

- Click **Record**, sing, and click the button again to finish. Alternatively, use **Open WAV** to load a 16-bit PCM WAV.
- Use **Correction** to choose how strongly the pitch moves toward the nearest chromatic note, and **Retune Time** to choose how quickly it gets there.
- Click **Tune** to process the recording.
- Use **Before** and **After** to listen to the results. Space pauses or resumes playback. You can drag the timeline to seek.
- **Save WAVs** saves the original and tuned audio as separate files.

JRYTune estimates pitch and uses Praat's pitch-synchronous overlap-add resynthesis through Parselmouth to preserve recording duration. It works best with one voice or monophonic audio. It is an experimental app, not a professional vocal tuning plugin.

The processing is local. No API key or cloud service is needed. The optional Windows knob sound can be enabled by placing your own 16-bit PCM `ratchet.wav` next to `JRYTune.py`.

## CLI

```bash
python JRYTune.py --file recording.wav --strength 65 --retune-ms 80
```

This writes `before.wav` and `after.wav` in the current directory.

## Dependencies

NumPy, sounddevice, and [Praat-Parselmouth](https://parselmouth.readthedocs.io/). Python's built-in Tkinter provides the interface.

## Desktop builds

The GitHub Actions workflow builds native Windows (x64), Linux (x64), and macOS (Apple Silicon and Intel) packages. Windows/macOS builds are unsigned or ad-hoc signed; they are not notarized. Linux may require the system PortAudio library (`libportaudio2` on Debian/Ubuntu) and a compatible desktop environment.

Run the source tests with `python -m unittest -v test_jrytune`.

The pitch engine is Praat-Parselmouth (GPL-3.0-or-later), which includes Praat. See its [source and license](https://github.com/YannickJadoul/Parselmouth).

## License

JRYTune is distributed under the GNU General Public License v3. See LICENSE.
