"""Detection metrics (definitions follow Russell, Chiang & Braatz 2000)."""
import numpy as np

DT_MIN = 3.0   # sampling interval, minutes


def runs_of(alarm, n):
    """Boolean array: True at t if alarm[t:t+n] are all True (start of an n-run)."""
    a = np.asarray(alarm, bool).astype(int)
    if len(a) < n:
        return np.zeros(len(a), bool)
    c = np.convolve(a, np.ones(n, int), "valid") == n
    return np.r_[c, np.zeros(n - 1, bool)]


def detection_rate(alarm, onset_idx, end_idx=None):
    a = np.asarray(alarm, bool)[onset_idx:end_idx]
    return float(a.mean()) if len(a) else np.nan


def detection_delay(alarm, onset_idx, n_consec=6):
    """Minutes from onset to the first sample of the first run of n_consec
    consecutive alarms after onset (NaN = not detected)."""
    r = runs_of(np.asarray(alarm, bool)[onset_idx:], n_consec)
    i = np.flatnonzero(r)
    return float(i[0] * DT_MIN) if len(i) else np.nan


def false_alarm_events(alarm, n_consec=6):
    """Number of distinct confirmed (n_consec) alarm events in fault-free data."""
    r = runs_of(alarm, n_consec)
    starts = np.flatnonzero(r & ~np.r_[False, r[:-1]])
    # merge runs that overlap (a long excursion is one event)
    ev, last = 0, -10 ** 9
    a = np.asarray(alarm, bool)
    for s in starts:
        if s > last:
            ev += 1
            e = s
            while e < len(a) and a[e]:
                e += 1
            last = e
    return ev
