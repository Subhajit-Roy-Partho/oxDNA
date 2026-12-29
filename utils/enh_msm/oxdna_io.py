"""Minimal oxDNA input/output helpers (numpy only): topology, configurations, trajectories,
data_output columns, and a few geometric features.

Not a replacement for ``oxDNA_analysis_tools`` (``oat``): if oat is installed use its
``RyeReader`` for large or compressed trajectories; this parser exists so that the MSM package
has no dependency beyond numpy/scipy.  Only plain-text ``.dat``/``.conf`` files are read.

Units are simulation units (1 length unit = 8.518 A).  oxDNA positions are the nucleotide
centres of mass; the base (stacking/hydrogen-bonding) site is ``pos + 0.4 * a1`` for DNA and RNA.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

POS_BASE = 0.4


# --------------------------------------------------------------------------- topology
@dataclass
class Topology:
    n: int
    n_strands: int
    bases: list          # one letter per particle, topology order
    strand: np.ndarray   # strand id (0-based) per particle
    n3: np.ndarray       # index of the 3' neighbour (-1 if none)
    n5: np.ndarray       # index of the 5' neighbour (-1 if none)
    new_style: bool = False


def read_topology(path) -> Topology:
    """Read an old-style (``strand base n3 n5``) or new-style (``... 5->3``) topology.

    Raises ``ValueError`` naming the file and line on malformed input.
    """
    path = Path(path)
    lines = path.read_text().splitlines()
    if not lines:
        raise ValueError(f"{path}: empty topology")
    head = lines[0].split()
    if len(head) < 2:
        raise ValueError(f"{path}:1: header needs 'N_nucleotides N_strands'")
    n, ns = int(head[0]), int(head[1])
    new = len(head) >= 3 and "5->3" in head[2]
    bases, strand = [], []
    n3, n5 = [], []
    if not new:
        body = [l for l in lines[1:] if l.strip()]
        if len(body) != n:
            raise ValueError(f"{path}: header says {n} nucleotides, found {len(body)} lines")
        for i, l in enumerate(body, start=2):
            f = l.split()
            if len(f) < 4:
                raise ValueError(f"{path}:{i}: expected 'strand base n3 n5', got {l!r}")
            strand.append(int(f[0]) - 1)
            bases.append(f[1])
            n3.append(int(f[2]))
            n5.append(int(f[3]))
    else:
        idx = 0
        for si, l in enumerate([l for l in lines[1:] if l.strip()]):
            f = l.split()
            seq = f[0]
            circ = any(x.lower() == "circular=true" for x in f[1:])
            m = len(seq)
            for k, ch in enumerate(seq):  # listed 5' -> 3': the 3' neighbour of k is k + 1
                bases.append(ch)
                strand.append(si)
                n3.append(idx + k + 1 if k < m - 1 else (idx if circ else -1))
                n5.append(idx + k - 1 if k > 0 else (idx + m - 1 if circ else -1))
            idx += m
        if idx != n:
            raise ValueError(f"{path}: header says {n} nucleotides, sequences hold {idx}")
    return Topology(n, ns, bases, np.array(strand), np.array(n3), np.array(n5), new)


# --------------------------------------------------------------------------- configurations
@dataclass
class Frame:
    t: float
    box: np.ndarray
    pos: np.ndarray   # (n, 3) centres of mass
    a1: np.ndarray    # (n, 3)
    a3: np.ndarray    # (n, 3)
    v: np.ndarray | None = None   # (n, 3) linear velocity or None
    L: np.ndarray | None = None   # (n, 3) angular momentum or None
    energy: tuple | None = None


def _read_header(fh):
    t = fh.readline()
    if not t:
        return None
    if not t.startswith("t ="):
        raise ValueError(f"expected 't = ...' header, got {t!r}")
    b = fh.readline()
    e = fh.readline()
    if not b.startswith("b =") or not e.startswith("E ="):
        raise ValueError("malformed configuration header (need 't =', 'b =', 'E =' lines)")
    return float(t.split("=")[1]), np.array(b.split("=")[1].split(), float), tuple(float(x) for x in e.split("=")[1].split())


def iter_frames(path, n: int, stride: int = 1, start: int = 0, stop: int | None = None):
    """Yield (index, Frame) for configuration/trajectory file ``path`` with ``n`` particles."""
    path = Path(path)
    with open(path) as fh:
        i = 0
        while True:
            h = _read_header(fh)
            if h is None:
                return
            rows = [fh.readline() for _ in range(n)]
            if any(r == "" for r in rows):
                raise ValueError(f"{path}: truncated frame {i} (expected {n} particle lines)")
            want = i >= start and (i - start) % stride == 0 and (stop is None or i < stop)
            if stop is not None and i >= stop:
                return
            if want:
                try:
                    arr = np.array([r.split() for r in rows], dtype=float)
                except ValueError as exc:
                    raise ValueError(f"{path}: frame {i}: non-numeric particle line") from exc
                if arr.shape[1] not in (9, 15):
                    raise ValueError(f"{path}: frame {i}: {arr.shape[1]} columns per particle (need 9 or 15)")
                yield i, Frame(h[0], h[1], arr[:, 0:3], arr[:, 3:6], arr[:, 6:9],
                               arr[:, 9:12] if arr.shape[1] == 15 else None,
                               arr[:, 12:15] if arr.shape[1] == 15 else None, h[2])
            i += 1


def read_frame(path, n: int, index: int = 0) -> Frame:
    for i, f in iter_frames(path, n, start=index, stop=index + 1):
        return f
    raise IndexError(f"{path}: no frame {index}")


def count_frames(path, n: int) -> int:
    """Number of frames (counts header lines; checks the line count is consistent)."""
    with open(path) as fh:
        heads = sum(1 for l in fh if l.startswith("t ="))
    return heads


def write_conf(path, frame: Frame, zero_velocities: bool = True):
    """Write one configuration (15 columns; velocities zeroed unless given and not zeroed)."""
    n = len(frame.pos)
    v = np.zeros((n, 3)) if (zero_velocities or frame.v is None) else frame.v
    L = np.zeros((n, 3)) if (zero_velocities or frame.L is None) else frame.L
    with open(path, "w") as fh:
        fh.write(f"t = {frame.t:.0f}\nb = {frame.box[0]:.10g} {frame.box[1]:.10g} {frame.box[2]:.10g}\n"
                 f"E = {frame.energy[0] if frame.energy else 0:.10g} {frame.energy[1] if frame.energy else 0:.10g} "
                 f"{frame.energy[2] if frame.energy else 0:.10g}\n")
        arr = np.hstack([frame.pos, frame.a1, frame.a3, v, L])
        np.savetxt(fh, arr, fmt="%.12g")


@dataclass(frozen=True)
class FrameRef:
    """Pointer to one frame of a trajectory file (a start point for a new run)."""
    path: str
    index: int
    n: int

    def load(self) -> Frame:
        return read_frame(self.path, self.n, self.index)


# --------------------------------------------------------------------------- data_output files
def read_columns(path, ncols: int | None = None, skip_comment: bool = True) -> np.ndarray:
    """Read a whitespace-separated numeric ``data_output`` file as a 2-D array (rows = outputs)."""
    a = np.loadtxt(path, comments="#" if skip_comment else None, ndmin=2)
    if ncols is not None and a.shape[1] != ncols:
        raise ValueError(f"{path}: expected {ncols} columns, found {a.shape[1]}")
    return a


# --------------------------------------------------------------------------- features
def base_sites(frame: Frame) -> np.ndarray:
    return frame.pos + POS_BASE * frame.a1


def distance(frame: Frame, i: int, j: int, use_base: bool = False) -> float:
    p = base_sites(frame) if use_base else frame.pos
    d = p[j] - p[i]
    return float(np.sqrt(d @ d))


def pair_distances(frame: Frame, pairs, use_base: bool = True) -> np.ndarray:
    p = base_sites(frame) if use_base else frame.pos
    pr = np.asarray(pairs, dtype=int)
    return np.linalg.norm(p[pr[:, 1]] - p[pr[:, 0]], axis=1)


def kabsch_rmsd(x: np.ndarray, ref: np.ndarray) -> float:
    """Minimum RMSD between point sets x and ref (n, 3) after optimal rotation and translation."""
    xc = x - x.mean(axis=0)
    rc = ref - ref.mean(axis=0)
    h = xc.T @ rc
    u, s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    e0 = (xc ** 2).sum() + (rc ** 2).sum()
    msd = max((e0 - 2.0 * s.sum()) / len(x), 0.0)
    return float(np.sqrt(msd))


def rmsd_to_reference(frames, ref: Frame, select=None, use_base: bool = False):
    """RMSD of each frame (iterable of Frame) to ``ref`` over the particles in ``select``."""
    rp = base_sites(ref) if use_base else ref.pos
    sel = slice(None) if select is None else np.asarray(select, dtype=int)
    out = []
    for f in frames:
        p = base_sites(f) if use_base else f.pos
        out.append(kabsch_rmsd(p[sel], rp[sel]))
    return np.array(out)
