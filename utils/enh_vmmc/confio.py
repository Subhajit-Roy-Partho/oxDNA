"""Minimal oxDNA configuration/topology helpers (lane VMMCUMB)."""
import numpy as np


def read_conf(path):
    with open(path) as f:
        lines = f.read().splitlines()
    t = lines[0]
    box = np.array([float(x) for x in lines[1].split()[2:5]])
    E = lines[2]
    arr = np.array([[float(x) for x in l.split()] for l in lines[3:] if l.strip()])
    return dict(t=t, box=box, E=E, x=arr)


def write_conf(path, c):
    with open(path, "w") as f:
        f.write(c["t"] + "\n")
        f.write("b = %.10g %.10g %.10g\n" % tuple(c["box"]))
        f.write(c["E"] + "\n")
        for r in c["x"]:
            f.write(" ".join("%.10g" % v for v in r) + "\n")


def read_top(path):
    """old-format topology: first line 'N Nstrands', then 'strand base n3 n5' per nucleotide -> (strand, base, n3, n5)"""
    with open(path) as f:
        head = f.readline().split()
        rows = [l.split() for l in f if l.strip()]
    return int(head[0]), int(head[1]), [(int(r[0]), r[1], int(r[2]), int(r[3])) for r in rows]


def min_image(d, box):
    return d - box * np.round(d / box)


def min_com_distance(c, strand_of, sel_a, sel_b):
    """smallest centre-of-mass distance between nucleotides of two index sets (periodic)"""
    x = c["x"][:, :3]
    best = 1e9
    for i in sel_a:
        d = min_image(x[sel_b] - x[i], c["box"])
        best = min(best, float(np.sqrt((d * d).sum(1)).min()))
    return best


def iter_frames(path, N):
    """yield (frame_index, conf dict) from a text trajectory with N nucleotides per frame"""
    with open(path) as f:
        k = 0
        while True:
            head = [f.readline() for _ in range(3)]
            if not head[0]:
                return
            rows = [f.readline() for _ in range(N)]
            if len(rows) < N or not rows[-1]:
                return
            box = np.array([float(x) for x in head[1].split()[2:5]])
            x = np.array([[float(v) for v in r.split()] for r in rows])
            yield k, dict(t=head[0].rstrip("\n"), box=box, E=head[2].rstrip("\n"), x=x)
            k += 1
