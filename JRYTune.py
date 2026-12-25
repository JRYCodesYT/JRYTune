import argparse
import math
import sys
import threading
import wave
import numpy as np

NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def detect_pitch(samples, rate):
    # Skip silence and clips that are too short to estimate a period.
    x = np.asarray(samples, dtype=np.float64)
    if len(x) < rate // 35:
        return None
    x = x - x.mean()
    if np.sqrt(np.mean(x * x)) < 0.006:
        return None
    max_lag = min(rate // 65, len(x) // 2)
    min_lag = max(2, rate // 1000)
    n = len(x) - max_lag
    # YIN: difference function calculated by FFT correlation.
    size = 1 << (2 * len(x) - 1).bit_length()
    ac = np.fft.irfft(np.conj(np.fft.rfft(x[:n], size)) * np.fft.rfft(x, size), size)[
        : max_lag + 1
    ]
    sq = np.r_[0.0, np.cumsum(x * x)]
    lags = np.arange(max_lag + 1)
    d = np.maximum(sq[n] + sq[n + lags] - sq[lags] - 2 * ac, 0)
    score = np.ones_like(d)
    score[1:] = d[1:] * lags[1:] / np.maximum(np.cumsum(d[1:]), 1e-12)
    # Pick the first strong minimum rather than a later octave.
    for i in range(min_lag, max_lag):
        if score[i] < 0.16:
            while i < max_lag and score[i + 1] < score[i]:
                i += 1
            lag = float(i)
            # Interpolate around the minimum for fractional-sample accuracy.
            if i < max_lag:
                a, b, c = score[i - 1 : i + 2]
                denom = a - 2 * b + c
                if abs(denom) > 1e-12:
                    lag += np.clip(0.5 * (a - c) / denom, -0.5, 0.5)
            return rate / lag
    return None


# Convert frequency to the nearest MIDI note (A4 = 440 Hz).
def note_from_pitch(hz):
    n = round(69 + 12 * math.log2(hz / 440.0))
    return NOTES[n % 12] + str(n // 12 - 1)


def target_pitch(hz):
    n = round(69 + 12 * math.log2(hz / 440.0))
    return 440.0 * 2 ** ((n - 69) / 12)


def tune(samples, rate, strength=1.0, retune_ms=0):
    original = np.asarray(samples, dtype=np.float32).reshape(-1)
    strength = float(np.clip(strength, 0, 1))
    retune_ms = float(np.clip(retune_ms, 0, 500))
    if strength == 0 or len(original) < int(rate * 0.06):
        return original.copy()

    try:
        import parselmouth
        from parselmouth.praat import call
    except ImportError:
        raise RuntimeError(
            "Install the pitch engine: python -m pip install praat-parselmouth"
        ) from None

    sound = parselmouth.Sound(original.astype(np.float64), sampling_frequency=rate)
    manipulation = call(sound, "To Manipulation", 0.01, 65, 650)
    pitch = call(manipulation, "Extract pitch tier")
    count = call(pitch, "Get number of points")
    if not count:
        return original.copy()

    # Build a replacement pitch curve from the voiced points.
    corrected_pitch = call("Create PitchTier", "corrected", 0, len(original) / rate)
    last_time = -1.0
    offset = 0.0
    for i in range(1, count + 1):
        t = call(pitch, "Get time from index", i)
        hz = call(pitch, "Get value at index", i)
        if not 65 <= hz <= 650:
            continue

        # Work in octaves so the correction is proportional to pitch.
        desired = strength * math.log2(target_pitch(hz) / hz)
        # Reset smoothing after a gap in the detected pitch.
        if t - last_time > 0.035:
            offset = 0.0
        dt = min(0.02, t - last_time)
        # Retune time smooths the pitch offset between adjacent frames.
        alpha = 1.0 if retune_ms == 0 else 1 - math.exp(-1000 * dt / retune_ms)
        offset += alpha * (desired - offset)
        call(corrected_pitch, "Add point", t, hz * 2**offset)
        last_time = t

    if call(corrected_pitch, "Get number of points") == 0:
        return original.copy()

    # Resynthesize with PSOLA to preserve duration.
    call([manipulation, corrected_pitch], "Replace pitch tier")
    result = call(manipulation, "Get resynthesis (overlap-add)").values[0]
    output = original.copy()
    # Keep the exported take the same length as the original.
    length = min(len(result), len(output))
    if not np.all(np.isfinite(result)):
        raise RuntimeError(
            "Pitch processing failed. The original recording was preserved."
        )
    output[:length] = result[:length]
    return np.clip(output, -1, 1).astype(np.float32)


def load_wav(path):
    with wave.open(str(path), "rb") as f:
        rate = f.getframerate()
        channels = f.getnchannels()
        if f.getsampwidth() != 2:
            raise ValueError("Please use a 16-bit PCM WAV file.")
        audio = (
            np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32)
            / 32768
        )
    return audio.reshape(-1, channels).mean(axis=1), rate


def save_wav(path, audio, rate):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def show_notes(audio, rate):
    size = int(rate * 0.18)
    pitches = []
    for center in range(size // 2, len(audio) - size // 2, size):
        hz = detect_pitch(audio[center - size // 2 : center + size // 2], rate)
        if hz is not None:
            pitches.append((note_from_pitch(hz), hz))
    # Combine consecutive readings of the same note for the CLI summary.
    groups = []
    for label, hz in pitches:
        if not groups or groups[-1][0] != label:
            groups.append((label, []))
        groups[-1][1].append(hz)
    return (
        "  |  ".join(
            f"{name} · {np.median(hz):.1f} Hz" for name, hz in groups if len(hz) >= 2
        )
        or "No steady note"
    )


# Optional local ratchet sample (not bundled).
_RATCHET_RATE = 22050


class RatchetSound:
    def __init__(self):
        import tempfile
        from pathlib import Path

        self.files = []
        self.directory = None
        self.last = 0.0
        self.degrees = 0.0
        self.pending = 0
        try:
            import winsound
        except ImportError:
            return
        self.winsound = winsound
        app_path = Path(sys.executable if getattr(sys, "frozen", False) else __file__)
        sample_path = app_path.with_name("ratchet.wav")
        if not sample_path.is_file():
            return
        try:
            samples, sample_rate = load_wav(sample_path)
        except (OSError, ValueError, wave.Error):
            return
        if not len(samples):
            return
        if sample_rate != _RATCHET_RATE:
            positions = np.arange(0, len(samples), sample_rate / _RATCHET_RATE)
            samples = np.interp(positions, np.arange(len(samples)), samples)
        self.directory = tempfile.TemporaryDirectory(prefix="jrytune_ratchet_")
        # 1 through 7 clicks, using progressively longer sections of the same sample.
        for steps in range(1, 8):
            length = min(
                len(samples), round(_RATCHET_RATE * (0.05 + 0.04 * (steps - 1)))
            )
            chunk = samples[:length].copy()
            fade = min(round(_RATCHET_RATE * 0.003), len(chunk) // 2)
            if fade:
                chunk[:fade] *= np.linspace(0, 1, fade)
                chunk[-fade:] *= np.linspace(1, 0, fade)
            path = Path(self.directory.name) / f"click_{steps}.wav"
            save_wav(path, chunk, _RATCHET_RATE)
            self.files.append((str(path), length / _RATCHET_RATE))

    def rotate(self, degrees):
        import time

        if not self.files or degrees <= 0:
            return
        self.degrees += abs(degrees)
        ticks = int(self.degrees / 9)
        if ticks:
            self.degrees -= ticks * 9
            self.pending = min(7, self.pending + ticks)
        now = time.monotonic()
        if not self.pending or now < self.last:
            return
        path, duration = self.files[self.pending - 1]
        self.pending = 0
        self.last = now + duration * 0.93
        try:
            self.winsound.PlaySound(
                path,
                self.winsound.SND_FILENAME
                | self.winsound.SND_ASYNC
                | self.winsound.SND_NODEFAULT,
            )
        except RuntimeError:
            pass

    def reset(self):
        self.degrees = 0.0
        self.pending = 0

    def close(self):
        if self.files:
            self.winsound.PlaySound(None, 0)
        if self.directory is not None:
            self.directory.cleanup()


def dial_value(x, y, cx, cy, maximum):
    # The dial sweeps clockwise from the lower left (135°) to the lower right (405°).
    angle = (math.degrees(math.atan2(y - cy, x - cx)) - 135) % 360
    if angle > 270:
        angle = 270 if angle < 315 else 0
    return round(maximum * angle / 270)


def gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox
    import sounddevice as sd

    # Window setup and shared app state.
    root = tk.Tk()
    root.title("JRYTune")
    root.geometry("960x560")
    root.minsize(900, 430)
    root.configure(bg="#25282b")
    bg = "#25282b"
    panel = "#25282b"
    fg = "#eef1f5"
    muted = "#a0a9b2"
    accent = "#51ACFD"
    audio = None
    corrected = None
    rate = 44100
    stream = None
    frames = []
    busy = False
    strength = tk.IntVar(value=100)
    retune = tk.IntVar(value=0)
    rendered_settings = None
    ratchet = RatchetSound()
    status = tk.StringVar(value="")
    notes = tk.StringVar(value="")

    def label(parent, text="", font=("Segoe UI", 11), **kw):
        return tk.Label(
            parent, text=text, font=font, bg=kw.pop("bg", bg), fg=kw.pop("fg", fg), **kw
        )

    def button(parent, text, command, primary=False, record=False):
        color = "#a83e38" if record else accent if primary else "#373d42"
        text_color = "#15212b" if primary else "#f5f2e9"
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=color,
            fg=text_color,
            activebackground="#48525a" if not primary else "#8BCBFF",
            activeforeground=text_color,
            relief="flat",
            borderwidth=0,
            padx=14,
            pady=10,
            font=("Segoe UI", 11, "bold"),
            cursor="hand2",
        )

    class ActionButton(tk.Canvas):
        def __init__(self, parent, text, command, kind):
            super().__init__(
                parent,
                width=138,
                height=48,
                bg="#363c40",
                highlightthickness=0,
                takefocus=True,
                cursor="hand2",
            )
            self.caption = text
            self.action = command
            self.kind = kind
            self.disabled = False
            self.hover = False
            self.pressed = False
            self.bind("<Configure>", self.draw)
            self.bind("<Enter>", lambda e: self.over(True))
            self.bind("<Leave>", lambda e: self.over(False))
            self.bind("<ButtonPress-1>", self.down)
            self.bind("<ButtonRelease-1>", self.up)
            self.bind("<Return>", lambda e: self.invoke())
            self.draw()

        def over(self, hover):
            self.hover = hover
            if not hover:
                self.pressed = False
            self.draw()

        def down(self, e):
            if not self.disabled:
                self.focus_set()
                self.pressed = True
                self.draw()

        def up(self, e):
            activate = (
                self.pressed
                and 0 <= e.x < self.winfo_width()
                and 0 <= e.y < self.winfo_height()
            )
            self.pressed = False
            self.draw()
            if activate:
                self.invoke()

        def invoke(self):
            if not self.disabled:
                self.action()

        def config(self, **kwargs):
            if "text" in kwargs:
                self.caption = kwargs.pop("text")
            if "state" in kwargs:
                self.disabled = kwargs.pop("state") == "disabled"
            if kwargs:
                super().configure(**kwargs)
            self.draw()

        def draw(self, *_):
            self.delete("all")
            w = max(138, self.winfo_width())
            h = max(48, self.winfo_height())
            r = 8
            x0, y0, x1, y1 = 2, 2, w - 2, h - 2
            if self.kind == "tune":
                fill = (
                    "#324958"
                    if self.disabled
                    else "#3497eb"
                    if self.pressed
                    else "#8bcaff"
                    if self.hover
                    else accent
                )
                ink = "#bac3ca" if self.disabled else "#102333"
            else:
                fill = (
                    "#21272c"
                    if self.pressed
                    else "#47525b"
                    if self.hover
                    else "#2c343a"
                )
                ink = "#f1f4f7"
            self.create_polygon(
                x0 + r,
                y0,
                x0 + r,
                y0,
                x1 - r,
                y0,
                x1 - r,
                y0,
                x1,
                y0,
                x1,
                y0 + r,
                x1,
                y0 + r,
                x1,
                y1 - r,
                x1,
                y1 - r,
                x1,
                y1,
                x1 - r,
                y1,
                x1 - r,
                y1,
                x0 + r,
                y1,
                x0 + r,
                y1,
                x0,
                y1,
                x0,
                y1 - r,
                x0,
                y1 - r,
                x0,
                y0 + r,
                x0,
                y0 + r,
                x0,
                y0,
                fill=fill,
                smooth=True,
            )
            cy = h / 2
            ix = 24
            if self.kind == "record":
                if self.caption == "Stop":
                    self.create_rectangle(
                        ix - 6, cy - 6, ix + 6, cy + 6, fill="#ff665d", outline=""
                    )
                else:
                    self.create_oval(
                        ix - 7, cy - 7, ix + 7, cy + 7, fill="#ff665d", outline=""
                    )
            else:
                self.create_line(
                    ix - 8,
                    cy,
                    ix - 4,
                    cy,
                    ix - 1,
                    cy - 8,
                    ix + 3,
                    cy + 8,
                    ix + 6,
                    cy,
                    ix + 10,
                    cy,
                    fill=ink,
                    width=2,
                    capstyle="round",
                    joinstyle="round",
                )
            self.create_text(
                (w + 25) / 2,
                cy,
                text=self.caption,
                fill=ink,
                font=("Segoe UI", 13, "bold"),
            )

    header = tk.Frame(root, bg="#363c40")
    header.pack(fill="x")
    header.grid_columnconfigure(0, weight=1, uniform="header")
    header.grid_columnconfigure(1, weight=1, uniform="header")
    header.grid_columnconfigure(2, weight=1, uniform="header")
    left_header = tk.Frame(header, bg="#363c40")
    left_header.grid(row=0, column=0, sticky="w", padx=12)
    wordmark = tk.Frame(header, bg="#363c40")
    wordmark.grid(row=0, column=1, pady=9)
    label(wordmark, "JRY", ("Segoe UI Semibold", 21), bg="#363c40", fg=accent).pack(
        side="left"
    )
    label(wordmark, "Tune", ("Segoe UI Light", 21), bg="#363c40", fg=fg).pack(
        side="left"
    )
    right_header = tk.Frame(header, bg="#363c40")
    right_header.grid(row=0, column=2, sticky="e", padx=12)

    main = tk.Frame(root, bg=bg)
    main.pack(expand=True, fill="both", padx=12, pady=12)
    main.grid_rowconfigure(0, weight=3)
    main.grid_rowconfigure(1, weight=2)
    main.grid_columnconfigure(0, weight=1)
    controls = tk.Frame(
        main, bg=panel, highlightthickness=1, highlightbackground="#44413d"
    )
    controls.grid(row=0, column=0, sticky="nsew")
    controls.grid_rowconfigure(0, weight=1)
    controls.grid_columnconfigure(0, weight=1, uniform="knob")
    controls.grid_columnconfigure(1, weight=2, uniform="knob")
    controls.grid_columnconfigure(2, weight=1, uniform="knob")

    # Both controls use the same drawing and drag logic.
    def create_knob(index, title, variable, maximum, unit, note):
        canvas = tk.Canvas(
            controls,
            bg=panel,
            highlightthickness=0,
            width=165,
            height=230,
            cursor="hand2",
        )
        canvas.grid(row=0, column=index, sticky="nsew")

        def geometry():
            w = max(1, canvas.winfo_width())
            h = max(1, canvas.winfo_height())
            radius = max(24, min(w * 0.37, h * 0.25))
            return w, h, w / 2, h * 0.48, radius

        def draw(*_):
            canvas.delete("all")
            w, h, cx, cy, r = geometry()
            value = variable.get()
            f = value / maximum
            fontsize = max(11, min(20, int(r * 0.21)))
            canvas.create_text(
                cx, cy - r * 1.40, text=title, fill=fg, font=("Segoe UI", fontsize)
            )
            for i in range(11):
                a = math.radians(135 + 270 * i / 10)
                inner = r * 1.10
                outer = r * 1.20
                canvas.create_line(
                    cx + inner * math.cos(a),
                    cy + inner * math.sin(a),
                    cx + outer * math.cos(a),
                    cy + outer * math.sin(a),
                    fill=accent if i / 10 <= f else "#535f67",
                    width=2 if i % 5 == 0 else 1,
                )
            canvas.create_oval(
                cx - r, cy - r + 3, cx + r, cy + r + 3, fill="#191c1f", outline=""
            )
            canvas.create_oval(
                cx - r,
                cy - r,
                cx + r,
                cy + r,
                fill="#32383d",
                outline="#171b1f",
                width=3,
            )
            canvas.create_oval(
                cx - r * 0.84,
                cy - r * 0.84,
                cx + r * 0.84,
                cy + r * 0.84,
                fill="#3a4147",
                outline="#4c535a",
                width=1,
            )
            angle = math.radians(135 + 270 * f)
            canvas.create_line(
                cx + math.cos(angle) * r * 0.57,
                cy + math.sin(angle) * r * 0.57,
                cx + math.cos(angle) * r * 0.86,
                cy + math.sin(angle) * r * 0.86,
                fill="#ebf1f5",
                width=max(3, int(r * 0.06)),
                capstyle="round",
            )
            canvas.create_text(
                cx,
                cy + r * 1.52,
                text=f"{value}{unit}",
                fill=accent,
                font=("Consolas", max(14, int(r * 0.29)), "bold"),
            )

        def change(value):
            if busy:
                return
            value = max(0, min(maximum, int(value)))
            old = variable.get()
            if stream is None:
                ratchet.rotate(abs(value - old) * 270 / maximum)
            variable.set(value)
            draw()
            if audio is not None:
                status.set("")

        def down(e):
            canvas.focus_set()
            _, _, cx, cy, r = geometry()
            # Map the cursor to the dial angle.
            if math.hypot(e.x - cx, e.y - cy) > r * 0.8:
                change(dial_value(e.x, e.y, cx, cy, maximum))
            drag[:] = [
                math.degrees(math.atan2(e.y - cy, e.x - cx)),
                float(variable.get()),
            ]

        drag = [0, 0]

        def move(e):
            _, _, cx, cy, r = geometry()
            if math.hypot(e.x - cx, e.y - cy) < r * 0.12:
                return
            angle = math.degrees(math.atan2(e.y - cy, e.x - cx))
            # Wrap the angle so dragging across 180 degrees stays smooth.
            delta = (angle - drag[0] + 180) % 360 - 180
            drag[0] = angle
            drag[1] = max(0, min(maximum, drag[1] + delta * maximum / 270))
            change(round(drag[1]))

        canvas.bind("<Configure>", draw)
        canvas.bind("<Button-1>", down)
        canvas.bind("<B1-Motion>", move)
        canvas.bind("<ButtonRelease-1>", lambda e: ratchet.reset())
        canvas.bind(
            "<MouseWheel>",
            lambda e: change(
                variable.get() + (maximum // 20 if e.delta > 0 else -maximum // 20)
            ),
        )
        canvas.bind("<Left>", lambda e: change(variable.get() - maximum // 20))
        canvas.bind("<Right>", lambda e: change(variable.get() + maximum // 20))
        canvas.configure(takefocus=True)
        return canvas

    create_knob(0, "Correction", strength, 100, "%", "")
    create_knob(2, "Retune Time", retune, 500, " ms", "")

    # Display real detected pitch from the recording being played.
    meter = tk.Canvas(controls, bg=panel, highlightthickness=0, width=245, height=180)
    meter.grid(row=0, column=1, sticky="nsew")
    current_pitch = None
    play_token = 0
    selected_after = False
    playback_position = 0
    play_started = 0.0
    play_start_index = 0
    playing = False
    resume_after_scrub = False

    def draw_meter(*_):
        meter.delete("all")
        w, h = max(1, meter.winfo_width()), max(1, meter.winfo_height())
        cx, cy = w / 2, h * 0.48
        r = max(22, min(w * 0.33, h * 0.37))
        meter.create_oval(
            cx - r, cy - r, cx + r, cy + r, fill="#1e2226", outline="#101214", width=2
        )
        hz = current_pitch
        # Distance from the nearest note in cents (100 cents = one semitone).
        cents = 0 if hz is None else 1200 * math.log2(hz / target_pitch(hz))
        mark = int(round((max(-50, min(50, cents)) + 50) / 2.5))
        for i in range(41):
            a = math.radians(135 + 270 * i / 40)
            c = (
                accent
                if hz is not None and min(mark, 20) <= i <= max(mark, 20)
                else "#505a61"
            )
            meter.create_line(
                cx + math.cos(a) * r * 0.77,
                cy + math.sin(a) * r * 0.77,
                cx + math.cos(a) * r * 0.92,
                cy + math.sin(a) * r * 0.92,
                fill=c,
                width=max(2, int(r * 0.034)),
                capstyle="round",
            )
        meter.create_text(
            cx,
            cy - 8,
            text=note_from_pitch(hz) if hz is not None else "—",
            fill=accent if hz is not None else muted,
            font=("Segoe UI", max(18, int(r * 0.43))),
        )
        meter.create_text(
            cx,
            cy + r * 0.38,
            text=f"{hz:.1f} Hz"
            if hz is not None
            else ("Listening..." if stream is not None else "Detected note"),
            fill=muted,
            font=("Consolas", max(9, int(r * 0.12))),
        )

    meter.bind("<Configure>", draw_meter)

    waveform = tk.Canvas(
        main,
        bg="#181c20",
        highlightthickness=1,
        highlightbackground="#454d53",
        width=400,
        height=130,
    )
    waveform.grid(row=1, column=0, sticky="nsew", pady=(8, 0))

    def draw_wave(*_):
        waveform.delete("all")
        w = max(1, waveform.winfo_width())
        h = max(1, waveform.winfo_height())
        peak = max(
            [0.01]
            + [
                float(np.max(np.abs(d)))
                for d in (audio, corrected)
                if d is not None and len(d)
            ]
        )
        for pos, (name, data, color) in enumerate(
            (("INPUT", audio, "#899aa9"), ("TUNED", corrected, accent))
        ):
            x0 = pos * w / 2 + 14
            x1 = (pos + 1) * w / 2 - 14
            width = max(1, int(x1 - x0))
            top = 5
            bottom = h - 5
            center = (top + bottom) / 2 + 4
            height = max(1, (bottom - top) * 0.38)
            waveform.create_text(
                x0,
                top + 13,
                text=name,
                anchor="w",
                fill=fg,
                font=("Segoe UI", 10, "bold"),
            )
            for i in range(1, 5):
                xx = x0 + (x1 - x0) * i / 5
                waveform.create_line(xx, top + 30, xx, bottom - 10, fill="#292929")
            waveform.create_line(x0, center, x1, center, fill="#41403c")
            if data is None or len(data) == 0:
                continue
            # Min/max waveform columns with shared vertical scaling across original and tuned.
            edges = np.linspace(0, len(data), width + 1, dtype=int)
            for px in range(width):
                chunk = data[edges[px] : edges[px + 1]]
                if len(chunk):
                    waveform.create_line(
                        x0 + px,
                        center - float(np.max(chunk)) * height / peak,
                        x0 + px,
                        center - float(np.min(chunk)) * height / peak,
                        fill=color,
                    )
            waveform.create_text(
                x1,
                top + 13,
                text=f"{len(data) / rate:.2f} s",
                anchor="e",
                fill=muted,
                font=("Consolas", 10),
            )
        waveform.create_line(w / 2, 0, w / 2, h, fill="#454d53")

    waveform.bind("<Configure>", draw_wave)

    def finish_recording():
        nonlocal stream, audio, corrected, frames, current_pitch
        try:
            stream.stop()
            stream.close()
            stream = None
            current_pitch = None
            draw_meter()
            audio = np.concatenate(frames).reshape(-1) if frames else None
            corrected = None
            record_btn.config(text="Record")
            update_audio()
        except Exception as e:
            status.set(str(e))
            stream = None
            record_btn.config(text="Record")

    def record():
        nonlocal stream, frames, rate, current_pitch
        if busy:
            return
        if stream is not None:
            finish_recording()
            return
        try:
            stop_playback()
            frames = []
            rate = int(sd.query_devices(kind="input")["default_samplerate"])

            # Copy audio blocks here; pitch detection runs outside the callback.
            def callback(indata, count, timing, flags):
                frames.append(indata[:, 0].copy())

            stream = sd.InputStream(
                samplerate=rate, channels=1, dtype="float32", callback=callback
            )
            stream.start()
            record_btn.config(text="Stop")
            status.set("Recording…")
            notes.set("")
            current_pitch = None
            capture = stream

            def monitor():
                nonlocal current_pitch
                if stream is not capture:
                    return
                # Work only with the most recent 180 ms, not the whole recording.
                need = int(rate * 0.18)
                recent = []
                count = 0
                for part in reversed(frames):
                    recent.append(part)
                    count += len(part)
                    if count >= need:
                        break
                if count >= int(rate * 0.065):
                    block = np.concatenate(recent[::-1])[-need:]
                    current_pitch = detect_pitch(block, rate)
                else:
                    current_pitch = None
                draw_meter()
                root.after(70, monitor)

            monitor()
        except Exception as e:
            stream = None
            messagebox.showerror("Microphone", str(e))

    def update_audio():
        nonlocal selected_after, playback_position
        selected_after = False
        playback_position = 0
        status.set("")
        notes.set("")
        draw_wave()
        update_player()

    def open_audio():
        nonlocal audio, rate, corrected
        if busy or stream is not None:
            return
        path = filedialog.askopenfilename(filetypes=[("WAV audio", "*.wav")])
        if not path:
            return
        try:
            stop_playback()
            audio, rate = load_wav(path)
            corrected = None
            update_audio()
        except Exception as e:
            messagebox.showerror("Open WAV", str(e))

    def track():
        return corrected if selected_after else audio

    def seek_position(x, width, frames):
        span = max(1, width - 24)
        return max(0, min(frames, round((x - 12) / span * frames)))

    def update_player():
        timeline.delete("all")
        w = max(1, timeline.winfo_width())
        h = max(1, timeline.winfo_height())
        data = track()
        total = len(data) if data is not None else 0
        fraction = min(1, max(0, playback_position / max(1, total)))
        cy = h / 2
        end = max(12, w - 12)
        timeline.create_line(12, cy, end, cy, fill="#4b535a", width=4, capstyle="round")
        if total:
            x = 12 + (end - 12) * fraction
            if x > 12:
                timeline.create_line(
                    12, cy, x, cy, fill=accent, width=4, capstyle="round"
                )
            timeline.create_oval(x - 6, cy - 6, x + 6, cy + 6, fill=accent, outline="")
        time_label.config(
            text=f"{playback_position / rate:.2f} / {total / rate:.2f} s"
            if total
            else "—"
        )
        before_btn.config(bg="#4a687d" if not selected_after else "#373d42")
        after_btn.config(bg="#4a687d" if selected_after else "#373d42")
        play_btn.config(text="Pause" if playing else "Play")

    def halt(reset=True):
        nonlocal play_token, current_pitch, playing, playback_position
        import time

        if playing and not reset:
            data = track()
            if data is not None:
                playback_position = min(
                    len(data),
                    play_start_index + int((time.monotonic() - play_started) * rate),
                )
        sd.stop()
        play_token += 1
        playing = False
        current_pitch = None
        if reset:
            playback_position = 0
        draw_meter()
        update_player()

    def stop_playback():
        halt(True)

    def start_playback():
        nonlocal \
            play_token, \
            current_pitch, \
            playing, \
            play_started, \
            play_start_index, \
            playback_position
        if busy or stream is not None:
            return
        # A change to either knob makes the previous render stale.
        if selected_after and rendered_settings != (strength.get(), retune.get()):
            messagebox.showinfo(
                "Tune first", "Click Tune to apply the current settings."
            )
            return
        data = track()
        if data is None or len(data) == 0:
            messagebox.showinfo(
                "No audio",
                "Tune a recording first."
                if selected_after
                else "Record or open a WAV first.",
            )
            return
        try:
            import time

            if playback_position >= len(data):
                playback_position = 0
            sd.stop()
            play_token += 1
            token = play_token
            play_start_index = playback_position
            sd.play(data[play_start_index:], rate)
            play_started = time.monotonic()
            playing = True
            status.set("")
            update_player()

            def refresh():
                nonlocal current_pitch, playing, playback_position
                # Ignore callbacks left over from a stopped track.
                if token != play_token:
                    return
                i = play_start_index + int((time.monotonic() - play_started) * rate)
                playback_position = min(len(data), i)
                if i >= len(data):
                    playing = False
                    current_pitch = None
                    draw_meter()
                    update_player()
                    return
                span = int(0.12 * rate)
                segment = data[max(0, i - span // 2) : min(len(data), i + span // 2)]
                current_pitch = detect_pitch(segment, rate)
                draw_meter()
                update_player()
                root.after(65, refresh)

            refresh()
        except Exception as e:
            playing = False
            update_player()
            messagebox.showerror("Playback", str(e))

    def toggle_play():
        if playing:
            halt(False)
        else:
            start_playback()

    def play(processed):
        nonlocal selected_after, playback_position
        if busy or stream is not None:
            return
        if processed and (
            corrected is None or rendered_settings != (strength.get(), retune.get())
        ):
            messagebox.showinfo(
                "Tune first", "Click Tune to apply the current settings."
            )
            return
        if not processed and audio is None:
            messagebox.showinfo("No audio", "Record or open a WAV first.")
            return
        halt(True)
        selected_after = processed
        playback_position = 0
        update_player()
        start_playback()

    def scrub(e, new=False):
        nonlocal playback_position, resume_after_scrub
        data = track()
        if busy or stream is not None or data is None:
            return
        # Pause while dragging, then resume only if playback was active.
        if new:
            resume_after_scrub = playing
            if playing:
                halt(False)
        playback_position = seek_position(e.x, timeline.winfo_width(), len(data))
        update_player()
        i = playback_position
        span = int(0.12 * rate)
        nonlocal current_pitch
        current_pitch = detect_pitch(
            data[max(0, i - span // 2) : min(len(data), i + span // 2)], rate
        )
        draw_meter()

    def finish_scrub(e):
        nonlocal resume_after_scrub
        if resume_after_scrub:
            resume_after_scrub = False
            start_playback()

    def do_tune():
        nonlocal busy
        if busy or stream is not None or audio is None:
            return
        stop_playback()
        busy = True
        settings = (strength.get(), retune.get())
        amount = settings[0] / 100
        status.set("Tuning…")
        tune_btn.config(state="disabled")

        # Run the pitch engine off the GUI thread; return updates through Tk.
        def worker():
            try:
                out = tune(audio, rate, amount, settings[1])
                root.after(0, lambda: complete(out, "", "", settings))
            except Exception as e:
                root.after(0, lambda msg=str(e): failed(msg))

        threading.Thread(target=worker, daemon=True).start()

    def failed(msg):
        nonlocal busy
        busy = False
        tune_btn.config(state="normal")
        messagebox.showerror("Tuning", msg)

    def complete(out, before, after, settings):
        nonlocal busy, corrected, rendered_settings, selected_after, playback_position
        rendered_settings = settings
        corrected = out
        busy = False
        tune_btn.config(state="normal")
        notes.set("")
        status.set("")
        selected_after = True
        playback_position = 0
        draw_wave()
        update_player()

    def save():
        if corrected is None or audio is None or busy:
            return
        if rendered_settings != (strength.get(), retune.get()):
            messagebox.showinfo("Tune first", "Click Tune before saving.")
            return
        folder = filedialog.askdirectory(title="Save before.wav and after.wav")
        if not folder:
            return
        from pathlib import Path

        p = Path(folder)
        if (p / "before.wav").exists() or (p / "after.wav").exists():
            if not messagebox.askyesno(
                "Replace files", "Replace existing before.wav and after.wav?"
            ):
                return
        try:
            save_wav(p / "before.wav", audio, rate)
            save_wav(p / "after.wav", corrected, rate)
            status.set("Saved before.wav and after.wav")
        except Exception as e:
            messagebox.showerror("Save", str(e))

    record_btn = ActionButton(left_header, "Record", record, "record")
    record_btn.pack(side="left", pady=5)
    tune_btn = ActionButton(left_header, "Tune", do_tune, "tune")
    tune_btn.pack(side="left", padx=(6, 0), pady=5)

    transport = tk.Frame(root, bg="#363c40")
    transport.pack(fill="x", padx=12, pady=(0, 4))
    transport.grid_columnconfigure(3, weight=1)
    before_btn = button(transport, "Before", lambda: play(False))
    before_btn.grid(row=0, column=0, padx=(6, 3), pady=6)
    after_btn = button(transport, "After", lambda: play(True))
    after_btn.grid(row=0, column=1, padx=3, pady=6)
    play_btn = button(transport, "Play", toggle_play)
    play_btn.grid(row=0, column=2, padx=3, pady=6)
    timeline = tk.Canvas(
        transport, bg="#363c40", height=38, highlightthickness=0, cursor="hand2"
    )
    timeline.grid(row=0, column=3, sticky="ew", padx=(12, 0))
    time_label = label(transport, "—", ("Consolas", 11), bg="#363c40", fg=fg)
    time_label.grid(row=0, column=4, padx=12)
    timeline.bind("<Configure>", lambda e: update_player())
    timeline.bind("<ButtonPress-1>", lambda e: scrub(e, True))
    timeline.bind("<B1-Motion>", scrub)
    timeline.bind("<ButtonRelease-1>", finish_scrub)

    footer = tk.Frame(root, bg=bg)
    footer.pack(fill="x", padx=12, pady=(0, 7))
    button(footer, "Open WAV", open_audio).pack(side="left")
    button(footer, "Save WAVs", save).pack(side="left", padx=(6, 0))
    update_player()

    def space_play_pause(event):
        toggle_play()
        return "break"

    root.bind_class("JRYTransport", "<space>", space_play_pause)

    # Put the spacebar shortcut ahead of individual widget bindings.
    def install_transport_shortcut(widget):
        tags = widget.bindtags()
        widget.bindtags(
            ("JRYTransport",) + tuple(t for t in tags if t != "JRYTransport")
        )
        for child in widget.winfo_children():
            install_transport_shortcut(child)

    install_transport_shortcut(root)
    root.bind(
        "<F11>",
        lambda e: root.attributes("-fullscreen", not root.attributes("-fullscreen")),
    )
    root.bind("<Escape>", lambda e: root.attributes("-fullscreen", False))

    def close():
        if stream is not None:
            stream.abort()
            stream.close()
        sd.stop()
        ratchet.close()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    root.mainloop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--file", help="Process a 16-bit WAV without opening the GUI")
    p.add_argument("--strength", type=float, default=100)
    p.add_argument("--retune-ms", type=float, default=0)
    p.add_argument("--self-test", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.self_test:
        import tkinter
        import sounddevice

        # Check that the packaged Tk and PortAudio libraries can load.
        tkinter.Tcl()
        sounddevice.get_portaudio_version()
        rate = 44100
        tone = (0.2 * np.sin(2 * np.pi * 216 * np.arange(rate * 3) / rate)).astype(
            np.float32
        )
        output = tune(tone, rate, 1, 0)
        hz = detect_pitch(output[rate : 2 * rate], rate)
        if len(output) != len(tone) or hz is None or abs(hz - 220) > 2:
            raise SystemExit(1)
        if sys.stdout is not None:
            print("Self-test passed.")
        raise SystemExit(0)
    if args.file:
        audio, rate = load_wav(args.file)
        corrected = tune(audio, rate, args.strength / 100, args.retune_ms)
        save_wav("before.wav", audio, rate)
        save_wav("after.wav", corrected, rate)
        print("Before:", show_notes(audio, rate))
        print("After: ", show_notes(corrected, rate))
        print(f"Length: {len(audio) / rate:.2f} s → {len(corrected) / rate:.2f} s")
    else:
        gui()
