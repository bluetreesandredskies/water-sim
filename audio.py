import glob
import json
import subprocess
import sys
import os
import threading
import numpy as np

SR = 44100
rng = np.random.default_rng(7)


def band(n, lo, hi):
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    spec *= 1 / (1 + (lo / (f + 1)) ** 4) / (1 + (f / hi) ** 4)
    out = np.fft.irfft(spec, n)
    return out / (np.abs(out).max() + 1e-9)


def bubble(f0, decay, rise):
    t = np.arange(int(SR * decay * 6)) / SR
    phase = 2 * np.pi * f0 * (t + 0.5 * rise * t * t)
    return np.sin(phase) * np.exp(-t / decay) * np.minimum(t * 500, 1)


def splash(size):
    n = int(SR * (0.6 + 1.0 * size))
    t = np.arange(n) / SR
    swell = np.minimum(t / 0.025, 1) ** 2
    out = band(n, 500, 4000) * swell * np.exp(-t / (0.09 + 0.22 * size)) * (0.18 + 0.3 * size)
    out += band(n, 70, 350) * swell * np.exp(-t / 0.1) * 0.5 * size
    for _ in range(int(15 + 70 * size)):
        f0 = np.exp(rng.uniform(np.log(350 - 180 * size), np.log(2000 - 700 * size)))
        b = bubble(f0, rng.uniform(4, 10) / f0, rng.uniform(2, 9))
        start = int(rng.gamma(2.0, 0.05 + 0.1 * size) * SR)
        if start + len(b) < n:
            out[start:start + len(b)] += b * rng.uniform(0.04, 0.22)
    return (out / np.abs(out).max() * 0.7).astype(np.float32)


def plunge(size):
    out = splash(size * 0.6).astype(float)
    for delay, f0, amp in ((0.03, 420 - 230 * size, 0.9), (0.14, 700 - 250 * size, 0.4)):
        b = bubble(f0, 0.045 + 0.03 * size, 9.0) * amp
        start = int(delay * SR)
        out[start:start + len(b)] += b
    return (out / np.abs(out).max() * 0.8).astype(np.float32)


def knock(freqs, decay):
    t = np.arange(int(SR * decay * 7)) / SR
    out = sum(np.sin(2 * np.pi * f * t) * np.exp(-t / decay * (1 + i)) / (1 + i) for i, f in enumerate(freqs))
    out *= np.minimum(t * 1500, 1)
    return (out / np.abs(out).max() * 0.6).astype(np.float32)


def recordings(kind):
    found = []
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sounds")
    for path in sorted(glob.glob(os.path.join(folder, kind + "*"))):
        try:
            import soundfile as sf
            data, rate = sf.read(path, dtype="float32", always_2d=True)
        except Exception as err:
            print("Could not load", path, err)
            continue
        mono = data.mean(axis=1)[: rate * 3]
        t = np.arange(int(len(mono) * SR / rate)) / SR
        mono = np.interp(t, np.arange(len(mono)) / rate, mono)
        mono *= np.minimum((len(mono) - np.arange(len(mono))) / (SR * 0.05), 1)
        found.append((mono / (np.abs(mono).max() + 1e-9) * 0.7).astype(np.float32))
    return found


def dull(x):
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(spec / (1 + (f / 1400) ** 2), len(x)).astype(np.float32)


class Engine:
    def __init__(self):
        small = recordings("small") or [splash(rng.uniform(0.05, 0.3)) for _ in range(8)]
        big = recordings("big") or [splash(rng.uniform(0.7, 1.0)) for _ in range(5)]
        plunk = recordings("plunk") or [plunge(s) for s in (0.3, 0.6, 0.9)]
        banks = {"small": small, "big": big, "plunk": plunk,
                 "wood": [knock((230, 540, 1130), 0.035)],
                 "steel": [knock((880, 2310, 3900), 0.16)],
                 "beach": [knock((140, 290), 0.06)]}
        self.banks = {k: [(x, dull(x)) for x in v] for k, v in banks.items()}
        loop = np.zeros(SR * 6)
        for _ in range(220):
            f0 = np.exp(rng.uniform(np.log(300), np.log(1300)))
            b = bubble(f0, rng.uniform(4, 9) / f0, rng.uniform(2, 8))
            start = rng.integers(len(loop) - len(b))
            loop[start:start + len(b)] += b * rng.uniform(0.02, 0.1)
        loop = (loop + band(len(loop), 200, 900) * 0.06).astype(np.float32)
        self.flow = (loop, dull(loop))
        self.flow_pos = np.array([0.5, 0.1, 0.5])
        self.flow_gain = self.flow_now = 0.0
        self.flow_at = 0
        self.cam = np.array([0.5, 1.0, 2.0])
        self.right = np.array([1.0, 0, 0])
        self.fwd = np.array([0, 0, -1.0])
        self.voices = []
        self.lock = threading.Lock()

    def listener(self, cam, right, fwd):
        self.cam, self.right, self.fwd = np.array(cam), np.array(right), np.array(fwd)

    def play(self, kind, pos, strength):
        bank = self.banks[kind]
        sound = bank[rng.integers(len(bank))]
        with self.lock:
            self.voices = self.voices[-5:] + [[sound, 0, np.array(pos, float), float(strength)]]

    def set_flow(self, pos, gain):
        self.flow_pos = np.array(pos, float)
        self.flow_gain = gain

    def spatial(self, pos):
        d = pos - self.cam
        dist = np.linalg.norm(d) + 1e-6
        d = d / dist
        side = float(np.clip(d @ self.right * 1.8, -1, 1))
        back = max(-float(d @ self.fwd), 0.0)
        amp = 1.3 / (0.3 + dist * dist * 0.5)
        ears = []
        for sign in (-1, 1):
            facing = side * sign
            gain = amp * np.sqrt(max(0.5 * (1 + 0.92 * facing), 0.02))
            delay = int(max(-facing, 0) * 0.00066 * SR)
            muffle = min(max(-facing, 0) * 0.8 + back * 0.6, 1.0)
            ears.append((gain, delay, muffle))
        return ears

    def callback(self, out, frames, info, status):
        out.fill(0)
        with self.lock:
            voices = list(self.voices)
        for voice in voices:
            (bright, soft), at, pos, vol = voice
            for ch, (gain, delay, muffle) in enumerate(self.spatial(pos)):
                a = max(at - delay, 0)
                b = min(max(at - delay + frames, 0), len(bright))
                if b > a:
                    s = a - (at - delay)
                    mix = bright[a:b] * (1 - muffle) + soft[a:b] * muffle
                    out[s:s + b - a, ch] += mix * gain * vol
            voice[1] += frames
        with self.lock:
            self.voices = [v for v in self.voices if v[1] < len(v[0][0]) + 64]
        self.flow_now += (self.flow_gain - self.flow_now) * 0.08
        idx = (self.flow_at + np.arange(frames)) % len(self.flow[0])
        for ch, (gain, _, muffle) in enumerate(self.spatial(self.flow_pos)):
            out[:, ch] += (self.flow[0][idx] * (1 - muffle) + self.flow[1][idx] * muffle) * gain * self.flow_now
        self.flow_at = (self.flow_at + frames) % len(self.flow[0])
        np.tanh(out, out=out)


class Audio:
    def __init__(self):
        self.proc = None
        self.muted = False

    def start(self):
        try:
            self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__)], stdin=subprocess.PIPE, text=True)
        except Exception as err:
            print("Sound disabled:", err)

    def send(self, *message):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps(message) + "\n")
                self.proc.stdin.flush()
            except OSError:
                self.proc = None

    def listener(self, cam, right, fwd):
        self.send("listener", list(map(float, cam)), list(map(float, right)), list(map(float, fwd)))

    def play(self, kind, pos, strength):
        if not self.muted:
            self.send("play", kind, list(map(float, pos)), float(strength))

    def set_flow(self, pos, gain):
        self.send("set_flow", list(map(float, pos)), 0.0 if self.muted else float(gain))


def serve():
    import sounddevice as sd
    engine = Engine()
    with sd.OutputStream(samplerate=SR, channels=2, blocksize=1024, latency="high", callback=engine.callback):
        for line in sys.stdin:
            name, *args = json.loads(line)
            getattr(engine, name)(*args)


if __name__ == "__main__":
    serve()
