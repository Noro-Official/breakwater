"""Information limits on closing a logical measurement under transient noise.

The analytic companion to Breakwater's hold-the-merge tools, implementing PACER V14 (Secs. IV-V) and the PACER
Recovery Theory:

- `tracks`: optimal risk of a parity of recovering report tracks (Theorem 1, V14 Eq. 5) and recovery profiles;
- `planner`: how many reports a measurement needs (exact, finite-bound bracket, Theorem 2 laws) and the
  empirical seam-fault dead time;
- `strip`: exact decoding with hidden seam data faults, the seam-blind decoder it beats, and posterior
  stopping (Theorem 7);
- `floor`: whether measurements form a track in a circuit, and decoder-independent floors with V14's
  confidence construction;
- `summaries`: how many record bits a controller must keep (V14 Sec. V);
- `certificates`: robustness balls around a separation (Theorem 5);
- `protection`: lower bounds on fabrication-time protection (Theorem 6).

These are statements about stated models. The proofs they implement have not been independently reviewed;
the tests check them numerically against brute force and against the numbers in the V14 manuscript.
"""

from . import certificates, floor, planner, protection, strip, summaries, tracks
from .planner import required_hold, seam_dead_time
from .tracks import RecoveryProfile, parity_risk, track_error

__all__ = [
    "RecoveryProfile",
    "certificates",
    "floor",
    "parity_risk",
    "planner",
    "protection",
    "required_hold",
    "seam_dead_time",
    "strip",
    "summaries",
    "track_error",
    "tracks",
]
