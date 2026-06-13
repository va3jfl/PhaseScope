#!/usr/bin/env python3
"""
PhaseScope v1.0 — a sound-card differential phase interferometer
================================================================

WHAT THIS IS
------------
PhaseScope turns an ordinary stereo sound card into a sensitive *differential
phase* instrument. It plays one continuous tone out of both the Left and Right
output channels. You loop both channels back into the stereo line input:

    Left  out -> plain wire        -> Left  in   (REFERENCE arm)
    Right out -> through your coil -> Right in   (PROBE arm)

A software lock-in amplifier measures the phase of each returning channel and
displays the DIFFERENCE between the two arms. Because both arms share the same
DAC, the same ADC, the same crystal clock, the same buffers, and the same
driver, every common-mode error — clock drift, buffer hiccups, CPU stalls,
USB jitter, thermal drift of the converters — cancels in the subtraction.
What remains is, to a very good approximation, only what physically happened
inside the probe arm.

With a coil (optionally near a magnet) in the probe arm, this readily detects:
  * vibration, footsteps, table taps (magnet + coil = a crude geophone)
  * a magnet moving anywhere near the coil
  * inductance changes (ferrite core moving, temperature drift)
  * electromagnetic interference (mains hum bursts, motors, chargers)

WHAT IT IS NOT
--------------
It is not a gravitational-wave detector. Astrophysical gravitational waves have
strain amplitudes near 1e-21; LIGO needs 4 km laser interferometer arms plus
heroic isolation to see them. This instrument resolves phase to roughly
1e-6..1e-7 rad with patience — a wonderful number for a $20 setup, and still
~13+ orders of magnitude short. "Scalar waves" are not part of established
physics. Treat every anomaly as vibration, EMI, or temperature until you have
excluded those with the control experiments in README.md.

RUN
---
    pip install numpy sounddevice PySide6 pyqtgraph
    python phasescope.py

See README.md for wiring, Windows sound settings, and experiment ideas.
"""

import sys
import os
import time
import math
import struct
import socket
import threading
import queue
import csv
import datetime
from collections import deque

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

try:
    import numpy as np
    import sounddevice as sd
    from PySide6 import QtCore, QtGui, QtWidgets
    import pyqtgraph as pg
except ImportError as exc:  # pragma: no cover
    print("Missing dependency:", exc)
    print("Install everything with:")
    print("    pip install numpy sounddevice PySide6 pyqtgraph")
    sys.exit(1)

TWO_PI = 2.0 * math.pi
APP_NAME = "PhaseScope"
APP_VERSION = "1.0"

NTP_SERVERS = ["pool.ntp.org", "time.windows.com", "time.google.com",
               "time.nist.gov"]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def fmt_phase(rad):
    """Format a phase in radians as milli-degrees."""
    mdeg = math.degrees(rad) * 1000.0
    if abs(mdeg) >= 1000.0:
        return f"{mdeg / 1000.0:+.4f} deg"
    return f"{mdeg:+.4f} mdeg"


def fmt_timeshift(seconds):
    """Format a small time interval with an adaptive ps/ns/us unit."""
    a = abs(seconds)
    if a < 1e-9:
        return f"{seconds * 1e12:+.2f} ps"
    if a < 1e-6:
        return f"{seconds * 1e9:+.3f} ns"
    if a < 1e-3:
        return f"{seconds * 1e6:+.3f} \u00b5s"
    return f"{seconds * 1e3:+.3f} ms"


def db_full_scale(amp):
    """Linear sine amplitude (1.0 = full scale) to dBFS."""
    return 20.0 * math.log10(max(amp, 1e-12))


def utc_iso(t_unix):
    dt = datetime.datetime.fromtimestamp(t_unix, datetime.timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "Z"


# --------------------------------------------------------------------------
# SNTP client (background thread). Used for TIMESTAMPING ONLY — internet time
# has tens of milliseconds of jitter and can never serve as the phase
# reference. Phase coherence comes from the shared sound-card clock instead.
# --------------------------------------------------------------------------

class NtpClient(threading.Thread):
    def __init__(self, interval=64.0):
        super().__init__(daemon=True)
        self.interval = interval
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.offset = None     # seconds to ADD to local time
        self.rtt = None
        self.last_sync = None
        self.error = None
        self.server_used = None
        self._server_idx = 0

    def run(self):
        while not self._stop.is_set():
            server = NTP_SERVERS[self._server_idx % len(NTP_SERVERS)]
            try:
                off, rtt = self._query(server)
                with self._lock:
                    self.offset, self.rtt = off, rtt
                    self.last_sync = time.time()
                    self.error = None
                    self.server_used = server
            except Exception as exc:
                with self._lock:
                    self.error = f"{server}: {exc}"
                self._server_idx += 1
            self._stop.wait(self.interval)

    @staticmethod
    def _query(server):
        pkt = b"\x1b" + 47 * b"\x00"
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.settimeout(2.0)
            t0 = time.time()
            s.sendto(pkt, (server, 123))
            data, _ = s.recvfrom(512)
            t3 = time.time()
        finally:
            s.close()
        if len(data) < 48:
            raise ValueError("short reply")
        secs, frac = struct.unpack("!II", data[40:48])
        server_t = secs - 2208988800 + frac / 2**32
        offset = server_t - (t0 + t3) / 2.0
        return offset, (t3 - t0)

    def now_utc(self):
        """Best-known UTC unix time and whether it is NTP-disciplined."""
        with self._lock:
            off = self.offset
        return time.time() + (off or 0.0), off is not None

    def status(self):
        with self._lock:
            return self.offset, self.rtt, self.last_sync, self.error, \
                self.server_used

    def stop(self):
        self._stop.set()


# --------------------------------------------------------------------------
# Live parameters shared between GUI, audio engine and processor.
# Plain attribute reads/writes of floats and bools are safe under the GIL.
# --------------------------------------------------------------------------

class Live:
    def __init__(self):
        self.amp = 0.5                 # output sine amplitude, 1.0 = 0 dBFS
        self.tc = 3.0                  # lock-in display time constant (s)
        self.drift_comp = True         # subtract slow drift before scoring
        self.drift_tc = 120.0          # drift estimator time constant (s)
        self.pilot_on = True           # self-test heartbeat modulation
        self.pilot_depth = 0.020       # radians of phase modulation
        self.pilot_freq = 0.5          # Hz
        self.threshold = 6.0           # anomaly threshold in robust sigma
        self.log_enabled = False
        self.log_path = ""
        self.log_decim = 4             # write every Nth measurement


# --------------------------------------------------------------------------
# Audio engine: full-duplex stream. The callback is kept minimal — generate
# the TX tone from a phase accumulator and hand the input block to a queue.
# --------------------------------------------------------------------------

class Engine:
    def __init__(self, live):
        self.live = live
        self.stream = None
        self.q = None
        self.running = False
        # configured at start()
        self.fs = 48000
        self.block = 1024
        self.freq = 5000.0
        self.w0 = 0.0
        # callback state
        self._tx_phase = 0.0
        self._pilot_phase = 0.0
        self._pilot_w = 0.0
        self._sample_index = 0
        self._n_cache = None
        # health counters (read by GUI)
        self.xruns = 0
        self.q_drops = 0
        self.exclusive_active = False

    def start(self, in_dev, out_dev, fs, block, freq, exclusive):
        self.fs = int(fs)
        self.block = int(block)
        self.freq = float(freq)
        self.w0 = TWO_PI * self.freq / self.fs
        self._pilot_w = TWO_PI * self.live.pilot_freq / self.fs
        self._tx_phase = 0.0
        self._pilot_phase = 0.0
        self._sample_index = 0
        self._n_cache = None
        self.xruns = 0
        self.q_drops = 0
        self.q = queue.Queue(maxsize=128)

        attempts = []
        if exclusive:
            try:
                ws = sd.WasapiSettings(exclusive=True)
                attempts.append(((ws, ws), True))
            except Exception:
                pass
        attempts.append((None, False))

        last_exc = None
        for extra, is_excl in attempts:
            try:
                self.stream = sd.Stream(
                    samplerate=self.fs,
                    blocksize=self.block,
                    device=(in_dev, out_dev),
                    channels=2,
                    dtype="float32",
                    callback=self._callback,
                    extra_settings=extra,
                )
                self.stream.start()
                self.exclusive_active = is_excl
                self.running = True
                return
            except Exception as exc:
                last_exc = exc
                self.stream = None
        raise RuntimeError(str(last_exc))

    def stop(self):
        self.running = False
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    # ---- audio callback (real-time thread) -------------------------------
    def _callback(self, indata, outdata, frames, time_info, status):
        flag = 0
        if status:
            # Any PortAudio status (input overflow, output underflow, ...)
            # marks this block as untrusted data.
            self.xruns += 1
            flag = 1

        n = self._n_cache
        if n is None or len(n) != frames:
            n = np.arange(frames, dtype=np.float64)
            self._n_cache = n

        ph = self._tx_phase + self.w0 * n
        amp = self.live.amp
        left = amp * np.sin(ph)
        if self.live.pilot_on and self.live.pilot_depth > 0.0:
            pp = self._pilot_phase + self._pilot_w * n
            right = amp * np.sin(ph + self.live.pilot_depth * np.sin(pp))
        else:
            right = left
        outdata[:, 0] = left.astype(np.float32, copy=False)
        outdata[:, 1] = right.astype(np.float32, copy=False)

        self._tx_phase = (self._tx_phase + self.w0 * frames) % TWO_PI
        self._pilot_phase = (self._pilot_phase + self._pilot_w * frames) \
            % TWO_PI

        try:
            self.q.put_nowait((self._sample_index, indata.copy(), flag))
        except queue.Full:
            # GUI/processor stalled: drop the block. The processor detects
            # the sample-index gap and resynchronises its demodulator, so a
            # drop creates a masked gap — never a fake anomaly.
            self.q_drops += 1
        self._sample_index += frames


# --------------------------------------------------------------------------
# Processor: software lock-in + differential phase + anomaly statistics.
# Runs in its own thread; consumes blocks from the engine queue.
# --------------------------------------------------------------------------

class Processor(threading.Thread):
    def __init__(self, engine, live, ntp):
        super().__init__(daemon=True)
        self.e = engine
        self.live = live
        self.ntp = ntp
        self._stop = threading.Event()
        self.lock = threading.Lock()

        # outbox of measurement tuples for the GUI:
        # (t, disp_phase_or_nan, z_or_nan, dbL, dbR, good, pilot_lock)
        self.outbox = []
        self.event_outbox = []

        # demodulator state
        self.rx_phase = 0.0
        self.expected_index = 0
        self._n_cache = None

        # streams
        self.prev_raw = None
        self.unwrapped = 0.0
        self.fast = None              # ~0.2 s smoothed diff phase
        self.slow = None              # user-TC smoothed diff phase
        self.drift = None             # very slow EMA (drift estimator)
        self.zero = 0.0
        self.aL_ema = None
        self.aR_ema = None

        # pilot correlator
        self.pilot_c = 0.0 + 0.0j
        self.pilot_lock = 0.0

        # clock skew estimate (between out-device and in-device crystals)
        self.prev_angL = None
        self.unw_angL = 0.0
        self.skew_hist = deque(maxlen=600)
        self.clock_ppm = 0.0

        # robust statistics
        self.stats = deque(maxlen=8000)
        self.med = 0.0
        self.mad = 0.0
        self.stat_count = 0
        self.z_valid = False

        # event state machine
        self.in_event = False
        self.ev_above = 0
        self.ev_below = 0
        self.ev_start_t = 0.0
        self.ev_start_utc = 0.0
        self.ev_peak_z = 0.0
        self.ev_peak_phase = 0.0
        self.events_total = 0

        # requests from GUI
        self.req_zero = False
        self.req_reset = False

        # logging
        self._log_file = None
        self._log_writer = None
        self._log_counter = 0

        self.sample_count = 0
        self.last_good = False

    # ---- public requests --------------------------------------------------
    def request_zero(self):
        self.req_zero = True

    def request_reset(self):
        self.req_reset = True

    def stop(self):
        self._stop.set()

    # ---- main loop ---------------------------------------------------------
    def run(self):
        e = self.e
        while not self._stop.is_set():
            try:
                idx, x, flag = e.q.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                self._process_block(idx, x, flag)
            except Exception:
                # Never let a numerical edge case kill the measurement loop.
                pass
        self._close_log()

    def _process_block(self, idx, x, flag):
        e = self.e
        frames = len(x)
        glitch = bool(flag)

        gap = idx - self.expected_index
        if gap != 0:
            # blocks were dropped between engine and processor — resync the
            # demodulator phase so both channels stay coherent, mark glitch
            glitch = True
            self.rx_phase = (self.rx_phase + e.w0 * gap) % TWO_PI
        self.expected_index = idx + frames

        if float(np.max(np.abs(x))) > 0.985:
            glitch = True  # clipping: phase data is unusable

        n = self._n_cache
        if n is None or len(n) != frames:
            n = np.arange(frames, dtype=np.float64)
            self._n_cache = n

        ref = np.exp(-1j * (self.rx_phase + e.w0 * n))
        self.rx_phase = (self.rx_phase + e.w0 * frames) % TWO_PI

        zL = complex(np.mean(x[:, 0] * ref))
        zR = complex(np.mean(x[:, 1] * ref))
        t = (idx + frames * 0.5) / e.fs
        self._process_sample(t, zL, zR, glitch)

    # ---- per-measurement processing ----------------------------------------
    def _process_sample(self, t, zL, zR, glitch):
        live = self.live
        dt = self.e.block / self.e.fs

        # handle GUI requests inside the worker for clean state transitions
        if self.req_reset:
            self.req_reset = False
            self.stats.clear()
            self.stat_count = 0
            self.z_valid = False
            if self.slow is not None:
                self.drift = self.slow
            self.in_event = False
            self.ev_above = self.ev_below = 0

        ampL = 2.0 * abs(zL)
        ampR = 2.0 * abs(zR)
        a_alpha = min(1.0, dt / 2.0)
        if self.aL_ema is None:
            self.aL_ema, self.aR_ema = ampL, ampR
        else:
            self.aL_ema += (ampL - self.aL_ema) * a_alpha
            self.aR_ema += (ampR - self.aR_ema) * a_alpha

        signal_ok = (ampL > max(1e-4, 0.3 * self.aL_ema) and
                     ampR > max(1e-4, 0.3 * self.aR_ema))
        good = (not glitch) and signal_ok
        self.last_good = good

        # differential phase: angle of R relative to L. Common-mode clock
        # rotation, buffer slips and converter drift cancel here.
        d = zR * zL.conjugate()
        raw = math.atan2(d.imag, d.real)
        if self.prev_raw is None:
            self.prev_raw = raw
            self.unwrapped = raw
        step = raw - self.prev_raw
        if step > math.pi:
            step -= TWO_PI
        elif step < -math.pi:
            step += TWO_PI
        if good:
            self.unwrapped += step
        self.prev_raw = raw
        xval = self.unwrapped

        if self.slow is None:
            self.fast = xval
            self.slow = xval
            self.drift = xval

        # fast stream (fixed 0.2 s) feeds the pilot correlator
        if good:
            af = 1.0 - math.exp(-dt / 0.2)
            self.fast += (xval - self.fast) * af

        # pilot heartbeat: a known tiny phase wiggle injected on the probe
        # channel. Recovering it proves the entire chain is alive and at full
        # sensitivity; it is then subtracted so it never pollutes the data.
        pilot_now = 0.0
        if live.pilot_on and live.pilot_depth > 0.0:
            phi_p = TWO_PI * live.pilot_freq * t
            u = self.fast - self.drift
            a8 = 1.0 - math.exp(-dt / 8.0)
            self.pilot_c += (u * complex(math.cos(phi_p), -math.sin(phi_p))
                             - self.pilot_c) * a8
            amp_meas = 2.0 * abs(self.pilot_c)
            self.pilot_lock = max(0.0, min(
                120.0, 100.0 * amp_meas / max(live.pilot_depth, 1e-9)))
            pilot_now = 2.0 * (self.pilot_c *
                               complex(math.cos(phi_p),
                                       math.sin(phi_p))).real
        else:
            self.pilot_lock = 0.0

        cleaned = xval - pilot_now

        # display stream (user time constant) and drift estimator
        if good:
            a_slow = 1.0 - math.exp(-dt / max(live.tc, 0.05))
            self.slow += (cleaned - self.slow) * a_slow
            a_dr = 1.0 - math.exp(-dt / max(live.drift_tc, 5.0))
            self.drift += (cleaned - self.drift) * a_dr

        if self.req_zero:
            self.req_zero = False
            self.zero = self.slow
            self.drift = self.slow
            self.stats.clear()
            self.stat_count = 0
            self.z_valid = False

        disp = self.slow - self.zero
        score_val = (self.slow - self.drift) if live.drift_comp \
            else (self.slow - self.zero)

        # robust statistics (median / MAD) over recent good samples
        zscore = float("nan")
        if good:
            self.stats.append(score_val)
            self.stat_count += 1
            if self.stat_count % 10 == 0 and len(self.stats) >= 150:
                arr = np.fromiter(self.stats, dtype=np.float64)
                self.med = float(np.median(arr))
                self.mad = float(np.median(np.abs(arr - self.med)))
                self.z_valid = True
            if self.z_valid:
                sigma = 1.4826 * self.mad + 1e-12
                zscore = (score_val - self.med) / sigma
                zscore = max(-999.0, min(999.0, zscore))

        # event state machine
        self._event_fsm(t, disp, zscore, good)

        # clock skew between output and input device crystals: the ABSOLUTE
        # phase of the reference channel rotates at the beat frequency. This
        # rotation is common to both channels and cancels in `disp`; we show
        # it anyway because it is interesting diagnostics.
        angL = math.atan2(zL.imag, zL.real)
        if self.prev_angL is None:
            self.prev_angL = angL
            self.unw_angL = angL
        stepL = angL - self.prev_angL
        if stepL > math.pi:
            stepL -= TWO_PI
        elif stepL < -math.pi:
            stepL += TWO_PI
        if good:
            self.unw_angL += stepL
        self.prev_angL = angL
        self.skew_hist.append((t, self.unw_angL))
        if len(self.skew_hist) >= 50 and self.sample_count % 25 == 0:
            t0, p0 = self.skew_hist[0]
            t1, p1 = self.skew_hist[-1]
            if t1 > t0:
                f_off = (p1 - p0) / (t1 - t0) / TWO_PI
                self.clock_ppm = f_off / max(self.e.freq, 1.0) * 1e6

        dbL = db_full_scale(ampL)
        dbR = db_full_scale(ampR)
        out = (t,
               disp if good else float("nan"),
               zscore if good else float("nan"),
               dbL, dbR, good, self.pilot_lock)
        with self.lock:
            self.outbox.append(out)

        self._maybe_log(t, disp, zscore, dbL, dbR, good)
        self.sample_count += 1

    # ---- event detection -----------------------------------------------------
    def _event_fsm(self, t, disp, z, good):
        thr = self.live.threshold
        trig = good and not math.isnan(z) and abs(z) >= thr
        if not self.in_event:
            if trig:
                self.ev_above += 1
                if self.ev_above >= 3:
                    self.in_event = True
                    self.ev_below = 0
                    self.ev_start_t = t
                    self.ev_start_utc, _ = self.ntp.now_utc()
                    self.ev_peak_z = z
                    self.ev_peak_phase = disp
            else:
                self.ev_above = 0
        else:
            if trig or (good and not math.isnan(z) and abs(z) >= thr * 0.5):
                self.ev_below = 0
                if not math.isnan(z) and abs(z) > abs(self.ev_peak_z):
                    self.ev_peak_z = z
                    self.ev_peak_phase = disp
            else:
                self.ev_below += 1
                if self.ev_below >= 10:
                    self.in_event = False
                    self.ev_above = 0
                    self.events_total += 1
                    ev = {
                        "utc": utc_iso(self.ev_start_utc),
                        "t": self.ev_start_t,
                        "duration": max(0.0, t - self.ev_start_t),
                        "peak_z": self.ev_peak_z,
                        "peak_phase": self.ev_peak_phase,
                    }
                    with self.lock:
                        self.event_outbox.append(ev)

    # ---- CSV logging -----------------------------------------------------------
    def _maybe_log(self, t, disp, z, dbL, dbR, good):
        live = self.live
        if live.log_enabled and live.log_path:
            if self._log_file is None:
                try:
                    new = not os.path.exists(live.log_path) or \
                        os.path.getsize(live.log_path) == 0
                    self._log_file = open(live.log_path, "a", newline="",
                                          encoding="utf-8")
                    self._log_writer = csv.writer(self._log_file)
                    if new:
                        self._log_writer.writerow(
                            ["utc", "t_s", "dphase_mdeg", "dt_equiv_ns",
                             "z", "level_L_dBFS", "level_R_dBFS",
                             "quality"])
                except Exception:
                    self._log_file = None
                    self._log_writer = None
            if self._log_writer is not None:
                self._log_counter += 1
                if self._log_counter % max(1, live.log_decim) == 0:
                    utc, _ = self.ntp.now_utc()
                    dt_ns = disp / (TWO_PI * self.e.freq) * 1e9
                    try:
                        self._log_writer.writerow(
                            [utc_iso(utc), f"{t:.3f}",
                             f"{math.degrees(disp) * 1000.0:.6f}",
                             f"{dt_ns:.4f}",
                             "" if math.isnan(z) else f"{z:.2f}",
                             f"{dbL:.1f}", f"{dbR:.1f}",
                             "ok" if good else "masked"])
                        if self._log_counter % 200 == 0:
                            self._log_file.flush()
                    except Exception:
                        pass
        elif self._log_file is not None:
            self._close_log()

    def _close_log(self):
        if self._log_file is not None:
            try:
                self._log_file.flush()
                self._log_file.close()
            except Exception:
                pass
        self._log_file = None
        self._log_writer = None


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------

ACCENT = "#39d2c0"      # instrument teal
PHASE_COLOR = "#4dd2ff"
Z_COLOR = "#ffd166"
LEVEL_L = "#8b949e"
LEVEL_R = "#ff9e64"
ALARM = "#ff5470"
OK_GREEN = "#3fb950"
WARN_YELLOW = "#d29922"
BG = "#0d1117"
PANEL = "#161b22"
FG = "#c9d1d9"


def apply_dark(app):
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    pal.setColor(QtGui.QPalette.Window, QtGui.QColor(BG))
    pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor(FG))
    pal.setColor(QtGui.QPalette.Base, QtGui.QColor(PANEL))
    pal.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor("#1c2128"))
    pal.setColor(QtGui.QPalette.Text, QtGui.QColor(FG))
    pal.setColor(QtGui.QPalette.Button, QtGui.QColor("#21262d"))
    pal.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(FG))
    pal.setColor(QtGui.QPalette.Highlight, QtGui.QColor(ACCENT))
    pal.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor("#08312c"))
    pal.setColor(QtGui.QPalette.ToolTipBase, QtGui.QColor("#1c2128"))
    pal.setColor(QtGui.QPalette.ToolTipText, QtGui.QColor(FG))
    pal.setColor(QtGui.QPalette.PlaceholderText, QtGui.QColor("#6e7681"))
    app.setPalette(pal)
    app.setStyleSheet(
        "QGroupBox { border: 1px solid #30363d; border-radius: 6px;"
        " margin-top: 12px; padding-top: 4px; font-weight: bold; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 8px;"
        f" color: {ACCENT}; }}"
        "QToolTip { color: #c9d1d9; background: #1c2128;"
        " border: 1px solid #30363d; }"
    )


class MainWindow(QtWidgets.QMainWindow):
    MAX_POINTS = 60000

    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            f"{APP_NAME} {APP_VERSION} — sound-card differential phase "
            "interferometer")
        self.resize(1280, 840)

        self.live = Live()
        self.engine = Engine(self.live)
        self.proc = None
        self.ntp = NtpClient()
        self.ntp.start()

        # plot data buffers
        self.t_buf = []
        self.ph_buf = []
        self.z_buf = []
        self.dbL_buf = []
        self.dbR_buf = []
        self.event_lines = []
        self.prev_xruns = 0
        self.prev_drops = 0
        self.xrun_recent = 0

        self._build_ui()
        self._refresh_devices()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.timer.start(33)

    # ---- UI construction -------------------------------------------------
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        root.addLayout(self._build_topbar())

        mid = QtWidgets.QHBoxLayout()
        mid.setSpacing(8)
        mid.addWidget(self._build_side_panel(), 0)
        mid.addLayout(self._build_center(), 1)
        root.addLayout(mid, 1)

        root.addWidget(self._build_event_table(), 0)

    def _build_topbar(self):
        bar = QtWidgets.QHBoxLayout()

        bar.addWidget(QtWidgets.QLabel("Output:"))
        self.out_combo = QtWidgets.QComboBox()
        self.out_combo.setMinimumWidth(230)
        bar.addWidget(self.out_combo)

        bar.addWidget(QtWidgets.QLabel("Input:"))
        self.in_combo = QtWidgets.QComboBox()
        self.in_combo.setMinimumWidth(230)
        bar.addWidget(self.in_combo)

        self.refresh_btn = QtWidgets.QPushButton("\u21bb")
        self.refresh_btn.setToolTip("Rescan audio devices")
        self.refresh_btn.setFixedWidth(34)
        self.refresh_btn.clicked.connect(self._refresh_devices)
        bar.addWidget(self.refresh_btn)

        bar.addWidget(QtWidgets.QLabel("Rate:"))
        self.rate_combo = QtWidgets.QComboBox()
        for r in (44100, 48000, 96000, 192000):
            self.rate_combo.addItem(str(r), r)
        self.rate_combo.setCurrentIndex(1)
        bar.addWidget(self.rate_combo)

        bar.addWidget(QtWidgets.QLabel("Buffer:"))
        self.block_combo = QtWidgets.QComboBox()
        for b in (256, 512, 1024, 2048, 4096):
            self.block_combo.addItem(str(b), b)
        self.block_combo.setCurrentIndex(2)
        self.block_combo.setToolTip(
            "Samples per block. Larger = more glitch-proof, slower "
            "measurement rate. 1024 is a good default.")
        bar.addWidget(self.block_combo)

        self.excl_check = QtWidgets.QCheckBox("WASAPI exclusive")
        self.excl_check.setToolTip(
            "Bypass the Windows mixer/resampler for cleaner phase. "
            "Falls back to shared mode automatically if unavailable.")
        bar.addWidget(self.excl_check)

        bar.addStretch(1)

        self.help_btn = QtWidgets.QPushButton("Wiring / Help")
        self.help_btn.clicked.connect(self._show_help)
        bar.addWidget(self.help_btn)

        self.start_btn = QtWidgets.QPushButton("\u25b6  Start")
        self.start_btn.setCheckable(True)
        self.start_btn.setMinimumWidth(110)
        self.start_btn.setStyleSheet(
            f"QPushButton:checked {{ background: {ALARM}; }}")
        self.start_btn.clicked.connect(self._toggle_run)
        bar.addWidget(self.start_btn)
        return bar

    def _build_side_panel(self):
        panel = QtWidgets.QWidget()
        panel.setFixedWidth(300)
        v = QtWidgets.QVBoxLayout(panel)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        # Signal group
        g1 = QtWidgets.QGroupBox("Signal")
        f1 = QtWidgets.QFormLayout(g1)
        self.freq_spin = QtWidgets.QDoubleSpinBox()
        self.freq_spin.setRange(50.0, 20000.0)
        self.freq_spin.setDecimals(1)
        self.freq_spin.setValue(5000.0)
        self.freq_spin.setSuffix(" Hz")
        self.freq_spin.setToolTip(
            "Probe tone. Higher frequency = more phase shift per unit of "
            "inductance change. Avoid multiples of 50/60 Hz.")
        f1.addRow("Tone", self.freq_spin)
        self.level_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.level_slider.setRange(1, 100)
        self.level_slider.setValue(50)
        self.level_label = QtWidgets.QLabel("-6.0 dBFS")
        self.level_slider.valueChanged.connect(self._on_level)
        lv = QtWidgets.QHBoxLayout()
        lv.addWidget(self.level_slider)
        lv.addWidget(self.level_label)
        f1.addRow("Level", lv)
        v.addWidget(g1)

        # Lock-in group
        g2 = QtWidgets.QGroupBox("Lock-in")
        f2 = QtWidgets.QFormLayout(g2)
        self.tc_spin = QtWidgets.QDoubleSpinBox()
        self.tc_spin.setRange(0.1, 60.0)
        self.tc_spin.setValue(3.0)
        self.tc_spin.setSuffix(" s")
        self.tc_spin.setToolTip(
            "Averaging time. Longer = lower noise floor, slower response.")
        self.tc_spin.valueChanged.connect(
            lambda val: setattr(self.live, "tc", float(val)))
        f2.addRow("Time constant", self.tc_spin)
        self.drift_check = QtWidgets.QCheckBox("Drift compensation")
        self.drift_check.setChecked(True)
        self.drift_check.setToolTip(
            "Score anomalies against a slow-moving baseline so thermal "
            "drift does not trip the alarm. Disable to hunt for very slow "
            "signals.")
        self.drift_check.toggled.connect(
            lambda on: setattr(self.live, "drift_comp", bool(on)))
        f2.addRow(self.drift_check)
        self.drift_tc_spin = QtWidgets.QDoubleSpinBox()
        self.drift_tc_spin.setRange(20.0, 1000.0)
        self.drift_tc_spin.setValue(120.0)
        self.drift_tc_spin.setSuffix(" s")
        self.drift_tc_spin.valueChanged.connect(
            lambda val: setattr(self.live, "drift_tc", float(val)))
        f2.addRow("Drift TC", self.drift_tc_spin)
        v.addWidget(g2)

        # Pilot group
        g3 = QtWidgets.QGroupBox("Pilot self-test")
        f3 = QtWidgets.QFormLayout(g3)
        self.pilot_check = QtWidgets.QCheckBox("Heartbeat modulation")
        self.pilot_check.setChecked(True)
        self.pilot_check.setToolTip(
            "Injects a tiny known phase wiggle on the probe channel and "
            "verifies it comes back. Proves the chain is alive; it is "
            "subtracted from the data automatically.")
        self.pilot_check.toggled.connect(
            lambda on: setattr(self.live, "pilot_on", bool(on)))
        f3.addRow(self.pilot_check)
        self.pilot_depth_spin = QtWidgets.QDoubleSpinBox()
        self.pilot_depth_spin.setRange(1.0, 200.0)
        self.pilot_depth_spin.setValue(20.0)
        self.pilot_depth_spin.setSuffix(" mrad")
        self.pilot_depth_spin.valueChanged.connect(
            lambda val: setattr(self.live, "pilot_depth", float(val) / 1e3))
        f3.addRow("Depth", self.pilot_depth_spin)
        self.pilot_freq_spin = QtWidgets.QDoubleSpinBox()
        self.pilot_freq_spin.setRange(0.1, 2.0)
        self.pilot_freq_spin.setSingleStep(0.1)
        self.pilot_freq_spin.setValue(0.5)
        self.pilot_freq_spin.setSuffix(" Hz")
        f3.addRow("Pilot freq", self.pilot_freq_spin)
        v.addWidget(g3)

        # Detection group
        g4 = QtWidgets.QGroupBox("Detection")
        f4 = QtWidgets.QFormLayout(g4)
        self.thr_spin = QtWidgets.QDoubleSpinBox()
        self.thr_spin.setRange(2.0, 50.0)
        self.thr_spin.setValue(6.0)
        self.thr_spin.setSuffix(" \u03c3")
        self.thr_spin.valueChanged.connect(self._on_threshold)
        f4.addRow("Threshold", self.thr_spin)
        hb = QtWidgets.QHBoxLayout()
        self.zero_btn = QtWidgets.QPushButton("Zero")
        self.zero_btn.setToolTip(
            "Define the current phase as the new zero reference.")
        self.zero_btn.clicked.connect(self._on_zero)
        self.reset_btn = QtWidgets.QPushButton("Reset stats")
        self.reset_btn.setToolTip("Relearn the noise baseline from scratch.")
        self.reset_btn.clicked.connect(self._on_reset)
        hb.addWidget(self.zero_btn)
        hb.addWidget(self.reset_btn)
        f4.addRow(hb)
        v.addWidget(g4)

        # Logging group
        g5 = QtWidgets.QGroupBox("Logging")
        f5 = QtWidgets.QFormLayout(g5)
        self.log_check = QtWidgets.QCheckBox("Log data to CSV")
        self.log_check.toggled.connect(self._on_log_toggle)
        f5.addRow(self.log_check)
        self.log_path_btn = QtWidgets.QPushButton("Choose file\u2026")
        self.log_path_btn.clicked.connect(self._choose_log)
        self.log_path_label = QtWidgets.QLabel("(no file)")
        self.log_path_label.setWordWrap(True)
        self.log_path_label.setStyleSheet("color:#6e7681; font-size:10px;")
        f5.addRow(self.log_path_btn)
        f5.addRow(self.log_path_label)
        self.export_btn = QtWidgets.QPushButton("Export events\u2026")
        self.export_btn.clicked.connect(self._export_events)
        f5.addRow(self.export_btn)
        v.addWidget(g5)

        # View group
        g6 = QtWidgets.QGroupBox("View")
        f6 = QtWidgets.QFormLayout(g6)
        self.span_combo = QtWidgets.QComboBox()
        for label, secs in (("30 s", 30), ("2 min", 120), ("10 min", 600),
                            ("1 h", 3600), ("All", 0)):
            self.span_combo.addItem(label, secs)
        self.span_combo.setCurrentIndex(1)
        f6.addRow("Timespan", self.span_combo)
        v.addWidget(g6)

        v.addStretch(1)
        return panel

    def _build_center(self):
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(8)

        # readout strip
        strip = QtWidgets.QFrame()
        strip.setStyleSheet(
            f"QFrame {{ background: {PANEL}; border: 1px solid #30363d;"
            " border-radius: 6px; }")
        srow = QtWidgets.QHBoxLayout(strip)
        srow.setContentsMargins(12, 8, 12, 8)

        self.lamp = QtWidgets.QLabel()
        self.lamp.setFixedSize(18, 18)
        self._set_lamp("#484f58")
        srow.addWidget(self.lamp)

        self.banner = QtWidgets.QLabel("idle")
        bf = QtGui.QFont()
        bf.setPointSize(13)
        bf.setBold(True)
        self.banner.setFont(bf)
        srow.addWidget(self.banner)
        srow.addSpacing(20)

        mono = QtGui.QFont("Consolas")
        mono.setStyleHint(QtGui.QFont.Monospace)
        mono.setPointSize(12)

        def readout(title):
            box = QtWidgets.QVBoxLayout()
            tl = QtWidgets.QLabel(title)
            tl.setStyleSheet("color:#6e7681; font-size:10px;")
            vl = QtWidgets.QLabel("\u2014")
            vl.setFont(mono)
            box.addWidget(tl)
            box.addWidget(vl)
            srow.addLayout(box)
            srow.addSpacing(16)
            return vl

        self.ro_phase = readout("\u0394 PHASE")
        self.ro_time = readout("EQUIV. TIMING SHIFT")
        self.ro_z = readout("ANOMALY \u03c3")
        self.ro_pilot = readout("PILOT LOCK")
        self.ro_levels = readout("LEVELS L / R")
        self.ro_skew = readout("CLOCK SKEW")
        self.ro_health = readout("XRUNS / DROPS")
        self.ro_ntp = readout("NTP")
        srow.addStretch(1)
        col.addWidget(strip, 0)

        # plots
        pg.setConfigOption("background", BG)
        pg.setConfigOption("foreground", FG)
        pg.setConfigOptions(antialias=True)
        self.glw = pg.GraphicsLayoutWidget()
        col.addWidget(self.glw, 1)

        self.p_phase = self.glw.addPlot(row=0, col=0)
        self.p_phase.setLabel("left", "\u0394 phase (mdeg)")
        self.p_phase.showGrid(x=True, y=True, alpha=0.2)
        self.c_phase = self.p_phase.plot(
            pen=pg.mkPen(PHASE_COLOR, width=1.5), connect="finite")
        self.c_phase.setDownsampling(auto=True, method="peak")
        self.p_phase.setClipToView(True)
        self.p_phase.addLine(y=0, pen=pg.mkPen("#30363d", width=1))

        self.p_z = self.glw.addPlot(row=1, col=0)
        self.p_z.setLabel("left", "anomaly score (\u03c3)")
        self.p_z.showGrid(x=True, y=True, alpha=0.2)
        self.c_z = self.p_z.plot(
            pen=pg.mkPen(Z_COLOR, width=1.2), connect="finite")
        self.c_z.setDownsampling(auto=True, method="peak")
        self.p_z.setClipToView(True)
        thr_pen = pg.mkPen(ALARM, width=1, style=QtCore.Qt.DashLine)
        self.thr_hi = pg.InfiniteLine(pos=6.0, angle=0, pen=thr_pen)
        self.thr_lo = pg.InfiniteLine(pos=-6.0, angle=0, pen=thr_pen)
        self.p_z.addItem(self.thr_hi)
        self.p_z.addItem(self.thr_lo)
        self.p_z.setXLink(self.p_phase)

        self.p_amp = self.glw.addPlot(row=2, col=0)
        self.p_amp.setLabel("left", "level (dBFS)")
        self.p_amp.setLabel("bottom", "time (s)")
        self.p_amp.showGrid(x=True, y=True, alpha=0.2)
        self.c_ampL = self.p_amp.plot(
            pen=pg.mkPen(LEVEL_L, width=1), connect="finite",
            name="L reference")
        self.c_ampR = self.p_amp.plot(
            pen=pg.mkPen(LEVEL_R, width=1), connect="finite",
            name="R probe")
        self.c_ampL.setDownsampling(auto=True, method="peak")
        self.c_ampR.setDownsampling(auto=True, method="peak")
        self.p_amp.setClipToView(True)
        self.p_amp.setYRange(-60, 0)
        self.p_amp.setXLink(self.p_phase)
        legend = self.p_amp.addLegend(offset=(8, 8))
        legend.addItem(self.c_ampL, "L reference")
        legend.addItem(self.c_ampR, "R probe")

        self.glw.ci.layout.setRowStretchFactor(0, 5)
        self.glw.ci.layout.setRowStretchFactor(1, 3)
        self.glw.ci.layout.setRowStretchFactor(2, 2)
        return col

    def _build_event_table(self):
        g = QtWidgets.QGroupBox("Anomaly events  (timestamps are "
                                "NTP-disciplined UTC)")
        lay = QtWidgets.QVBoxLayout(g)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["UTC start", "t (s)", "duration (s)", "peak \u03c3",
             "peak \u0394\u03c6 (mdeg)"])
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QTableWidget.NoEditTriggers)
        self.table.setMaximumHeight(140)
        lay.addWidget(self.table)
        return g

    # ---- device handling -------------------------------------------------
    def _refresh_devices(self):
        self.in_combo.clear()
        self.out_combo.clear()
        try:
            devices = sd.query_devices()
            hostapis = sd.query_hostapis()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, APP_NAME,
                                          f"Could not query devices:\n{exc}")
            return
        try:
            default_in, default_out = sd.default.device
        except Exception:
            default_in, default_out = -1, -1
        for i, d in enumerate(devices):
            try:
                api = hostapis[d["hostapi"]]["name"]
            except Exception:
                api = "?"
            label = f"{d['name']}  [{api}]"
            if d.get("max_input_channels", 0) >= 2:
                self.in_combo.addItem(label, i)
                if i == default_in:
                    self.in_combo.setCurrentIndex(self.in_combo.count() - 1)
            if d.get("max_output_channels", 0) >= 2:
                self.out_combo.addItem(label, i)
                if i == default_out:
                    self.out_combo.setCurrentIndex(self.out_combo.count() - 1)
        if self.in_combo.count() == 0:
            self.in_combo.addItem("(no stereo input found — see Help)", -1)

    # ---- control slots ----------------------------------------------------
    def _on_level(self, val):
        amp = max(0.01, val / 100.0)
        self.live.amp = amp
        self.level_label.setText(f"{db_full_scale(amp):.1f} dBFS")

    def _on_threshold(self, val):
        self.live.threshold = float(val)
        self.thr_hi.setPos(val)
        self.thr_lo.setPos(-val)

    def _on_zero(self):
        if self.proc:
            self.proc.request_zero()

    def _on_reset(self):
        if self.proc:
            self.proc.request_reset()

    def _choose_log(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Log file", "phasescope_log.csv", "CSV (*.csv)")
        if path:
            self.live.log_path = path
            self.log_path_label.setText(path)

    def _on_log_toggle(self, on):
        if on and not self.live.log_path:
            self._choose_log()
            if not self.live.log_path:
                self.log_check.setChecked(False)
                return
        self.live.log_enabled = bool(on) and bool(self.live.log_path)

    def _export_events(self):
        if self.table.rowCount() == 0:
            QtWidgets.QMessageBox.information(self, APP_NAME,
                                              "No events to export yet.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export events", "phasescope_events.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["utc_start", "t_s", "duration_s", "peak_sigma",
                            "peak_dphase_mdeg"])
                for r in range(self.table.rowCount()):
                    w.writerow([self.table.item(r, c).text()
                                for c in range(5)])
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, APP_NAME,
                                          f"Export failed:\n{exc}")

    # ---- start / stop ------------------------------------------------------
    def _toggle_run(self, checked):
        if checked:
            self._start()
        else:
            self._stop()

    def _start(self):
        in_dev = self.in_combo.currentData()
        out_dev = self.out_combo.currentData()
        if in_dev is None or out_dev is None or in_dev == -1:
            QtWidgets.QMessageBox.warning(
                self, APP_NAME,
                "Select a stereo input and a stereo output device first.\n"
                "Laptop mic jacks are usually mono — a USB audio interface "
                "with a stereo line input is the easy fix (see Help).")
            self.start_btn.setChecked(False)
            return

        fs = self.rate_combo.currentData()
        block = self.block_combo.currentData()
        freq = self.freq_spin.value()
        self.live.pilot_freq = self.pilot_freq_spin.value()
        self.live.tc = self.tc_spin.value()
        self.live.threshold = self.thr_spin.value()

        try:
            self.engine.start(in_dev, out_dev, fs, block, freq,
                              self.excl_check.isChecked())
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self, APP_NAME,
                "Could not open the audio stream:\n\n"
                f"{exc}\n\n"
                "Things to try:\n"
                "\u2022 Pick input and output on the SAME host API "
                "(both [Windows WASAPI] entries work best)\n"
                "\u2022 In Windows Sound settings, set both devices to the "
                "same sample rate as chosen here\n"
                "\u2022 Try a larger buffer\n"
                "\u2022 Untick WASAPI exclusive")
            self.start_btn.setChecked(False)
            return

        # fresh processor + fresh plot buffers
        self.t_buf, self.ph_buf, self.z_buf = [], [], []
        self.dbL_buf, self.dbR_buf = [], []
        for ln in self.event_lines:
            self.p_z.removeItem(ln)
        self.event_lines = []
        self.prev_xruns = self.prev_drops = 0
        self.xrun_recent = 0

        self.proc = Processor(self.engine, self.live, self.ntp)
        self.proc.start()

        self.start_btn.setText("\u25a0  Stop")
        mode = "exclusive" if self.engine.exclusive_active else "shared"
        self.banner.setText(
            f"measuring \u2014 {freq:.0f} Hz tone, {fs} S/s, "
            f"{fs / block:.1f} meas/s, {mode} mode")
        for w in (self.in_combo, self.out_combo, self.rate_combo,
                  self.block_combo, self.freq_spin, self.excl_check,
                  self.refresh_btn, self.pilot_freq_spin):
            w.setEnabled(False)

    def _stop(self):
        if self.proc:
            self.proc.stop()
            self.proc.join(timeout=1.5)
            self.proc = None
        self.engine.stop()
        self.start_btn.setText("\u25b6  Start")
        self.start_btn.setChecked(False)
        self.banner.setText("idle")
        self._set_lamp("#484f58")
        for w in (self.in_combo, self.out_combo, self.rate_combo,
                  self.block_combo, self.freq_spin, self.excl_check,
                  self.refresh_btn, self.pilot_freq_spin):
            w.setEnabled(True)

    # ---- periodic GUI update -----------------------------------------------
    def _on_tick(self):
        proc = self.proc
        if proc is not None:
            with proc.lock:
                items = proc.outbox
                proc.outbox = []
                events = proc.event_outbox
                proc.event_outbox = []
            for (t, ph, z, dbL, dbR, good, pilot) in items:
                self.t_buf.append(t)
                self.ph_buf.append(math.degrees(ph) * 1000.0
                                   if not math.isnan(ph) else float("nan"))
                self.z_buf.append(z)
                self.dbL_buf.append(dbL)
                self.dbR_buf.append(dbR)
            if len(self.t_buf) > self.MAX_POINTS:
                cut = len(self.t_buf) - int(self.MAX_POINTS * 0.85)
                self.t_buf = self.t_buf[cut:]
                self.ph_buf = self.ph_buf[cut:]
                self.z_buf = self.z_buf[cut:]
                self.dbL_buf = self.dbL_buf[cut:]
                self.dbR_buf = self.dbR_buf[cut:]
            for ev in events:
                self._add_event(ev)
            if items:
                self._redraw(items[-1])
            self._update_status(proc)
        self._update_ntp_label()

    def _redraw(self, latest):
        t = np.asarray(self.t_buf, dtype=np.float64)
        self.c_phase.setData(t, np.asarray(self.ph_buf), connect="finite")
        self.c_z.setData(t, np.asarray(self.z_buf), connect="finite")
        self.c_ampL.setData(t, np.asarray(self.dbL_buf), connect="finite")
        self.c_ampR.setData(t, np.asarray(self.dbR_buf), connect="finite")

        span = self.span_combo.currentData()
        if len(t):
            if span:
                self.p_phase.setXRange(max(0.0, t[-1] - span), t[-1],
                                       padding=0.0)
            else:
                self.p_phase.enableAutoRange(axis="x")

        (tt, ph, z, dbL, dbR, good, pilot) = latest
        if not math.isnan(ph):
            self.ro_phase.setText(fmt_phase(ph))
            self.ro_time.setText(
                fmt_timeshift(ph / (TWO_PI * self.engine.freq)))
        if not math.isnan(z):
            self.ro_z.setText(f"{z:+.1f} \u03c3")
        elif not good:
            self.ro_z.setText("masked")
        self.ro_pilot.setText(f"{pilot:.0f} %" if self.live.pilot_on
                              else "off")
        self.ro_levels.setText(f"{dbL:.1f} / {dbR:.1f} dBFS")

    def _update_status(self, proc):
        e = self.engine
        new_x = e.xruns - self.prev_xruns
        new_d = e.q_drops - self.prev_drops
        self.prev_xruns, self.prev_drops = e.xruns, e.q_drops
        if new_x or new_d:
            self.xrun_recent = 90  # ~3 s of ticks
        elif self.xrun_recent > 0:
            self.xrun_recent -= 1
        self.ro_health.setText(f"{e.xruns} / {e.q_drops}")
        self.ro_skew.setText(f"{proc.clock_ppm:+.2f} ppm")

        in_event = proc.in_event
        good = proc.last_good
        pilot_ok = (not self.live.pilot_on) or proc.pilot_lock > 60.0 \
            or proc.sample_count < 600

        if in_event:
            self._set_lamp(ALARM)
            self.banner.setText(
                f"\u26a0 ANOMALY  peak {abs(proc.ev_peak_z):.1f} \u03c3")
            self.banner.setStyleSheet(f"color: {ALARM};")
        elif not good:
            self._set_lamp(WARN_YELLOW)
            self.banner.setText("data masked (glitch / signal loss) "
                                "\u2014 not counted as anomaly")
            self.banner.setStyleSheet(f"color: {WARN_YELLOW};")
        elif self.xrun_recent > 0:
            self._set_lamp(WARN_YELLOW)
            self.banner.setText("buffer hiccup absorbed \u2014 "
                                "differential measurement unaffected")
            self.banner.setStyleSheet(f"color: {WARN_YELLOW};")
        elif not pilot_ok:
            self._set_lamp(WARN_YELLOW)
            self.banner.setText("pilot heartbeat weak \u2014 check probe "
                                "wiring / input level")
            self.banner.setStyleSheet(f"color: {WARN_YELLOW};")
        else:
            self._set_lamp(OK_GREEN)
            if not proc.z_valid:
                self.banner.setText("learning noise baseline\u2026")
            else:
                self.banner.setText("quiet \u2014 watching")
            self.banner.setStyleSheet(f"color: {OK_GREEN};")

    def _update_ntp_label(self):
        off, rtt, last, err, server = self.ntp.status()
        if off is not None:
            age = time.time() - (last or 0)
            self.ro_ntp.setText(f"{off * 1e3:+.0f} ms ({age:.0f}s ago)")
        elif err:
            self.ro_ntp.setText("offline")
        else:
            self.ro_ntp.setText("syncing\u2026")

    def _add_event(self, ev):
        r = self.table.rowCount()
        self.table.insertRow(r)
        vals = [ev["utc"], f"{ev['t']:.1f}", f"{ev['duration']:.2f}",
                f"{ev['peak_z']:+.1f}",
                f"{math.degrees(ev['peak_phase']) * 1000.0:+.3f}"]
        for c, v in enumerate(vals):
            item = QtWidgets.QTableWidgetItem(v)
            self.table.setItem(r, c, item)
        self.table.scrollToBottom()
        line = pg.InfiniteLine(pos=ev["t"], angle=90,
                               pen=pg.mkPen(ALARM, width=1))
        self.p_z.addItem(line)
        self.event_lines.append(line)
        if len(self.event_lines) > 200:
            old = self.event_lines.pop(0)
            self.p_z.removeItem(old)

    def _set_lamp(self, color):
        self.lamp.setStyleSheet(
            f"background: {color}; border-radius: 9px;"
            " border: 1px solid #30363d;")

    def _show_help(self):
        text = (
            "<h3>Wiring</h3>"
            "<pre>"
            "LINE OUT  Tip  (L) \u2500\u2500\u2500\u2500\u2500\u2500\u2500"
            "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
            "\u2500\u2500\u2500\u2500  Tip  (L)  LINE IN   (reference)\n"
            "LINE OUT  Ring (R) \u2500\u2500\u2500[ probe coil ]\u2500"
            "\u2500\u2500  Ring (R)  LINE IN   (experiment)\n"
            "LINE OUT  Sleeve   \u2500\u2500\u2500\u2500\u2500\u2500\u2500"
            "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
            "\u2500\u2500\u2500\u2500  Sleeve    LINE IN   (ground)"
            "</pre>"
            "<p>Use 3.5&nbsp;mm TRS screw-terminal breakouts on both ends. "
            "The probe coil sits in series in the Right channel only.</p>"
            "<h3>Windows sound settings (important)</h3>"
            "<ol>"
            "<li>Sound Control Panel \u2192 both devices \u2192 Advanced: "
            "set the SAME format (24-bit, 48000 Hz).</li>"
            "<li>Disable ALL enhancements / effects on both devices.</li>"
            "<li>Recording device \u2192 Levels: turn microphone boost to "
            "0 dB; disable AGC / noise suppression if present.</li>"
            "<li>Use the line input, not the mic input, if you have one. "
            "Laptop mic jacks are usually mono \u2014 a cheap USB audio "
            "interface with stereo line-in solves this.</li>"
            "</ol>"
            "<h3>First light</h3>"
            "<ol>"
            "<li>Start. Both level traces should sit between \u221230 and "
            "\u22126 dBFS \u2014 adjust output level / input gain.</li>"
            "<li>Wait ~30 s for the baseline, press <b>Zero</b>.</li>"
            "<li>Tap the table or wave a magnet near the coil \u2014 the "
            "anomaly trace should spike instantly.</li>"
            "</ol>"
            "<p>Full setup, experiment ideas and control tests are in "
            "<b>README.md</b>.</p>")
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("PhaseScope — wiring & setup")
        box.setTextFormat(QtCore.Qt.RichText)
        box.setText(text)
        box.exec()

    def closeEvent(self, event):
        try:
            self._stop()
            self.ntp.stop()
        except Exception:
            pass
        event.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    apply_dark(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
