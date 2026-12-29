"""Features of one finished short run of the DNA 18-nt hairpin (6-bp stem, 6-nt loop).

obs.dat columns (data_output_1 of the template): step, stem hydrogen-bond count (``hb_list``
with ``only_count``, pairs 0-17 ... 5-12, engine HB energy < -0.1), end-to-end distance between
nucleotides 0 and 17 (centres of mass), potential energy.  The step-0 row is the start
configuration and is dropped, so that row i of the features is frame i of trajectory.dat.
Features per frame: [stem_hb (0..6), end_to_end (sim. units), rmsd_to_native (sim. units)].
"""
from pathlib import Path

import numpy as np

import enh_msm as E
from enh_msm.adaptive import RunResult
from enh_msm.oxdna_io import FrameRef, iter_frames, kabsch_rmsd, read_columns

N_NUC = 18


def make_feature_fn(native_pos: np.ndarray):
    def feature_fn(run_dir, start):
        run_dir = Path(run_dir)
        obs = read_columns(run_dir / "obs.dat", 4)[1:]
        traj = run_dir / "trajectory.dat"
        rm = [kabsch_rmsd(f.pos, native_pos) for _, f in iter_frames(traj, N_NUC)]
        if len(rm) != len(obs):
            raise RuntimeError(f"{run_dir}: {len(rm)} trajectory frames but {len(obs)} observable rows")
        feats = np.column_stack([obs[:, 1], obs[:, 2], rm])
        refs = [FrameRef(str(traj), i, N_NUC) for i in range(len(rm))]
        return RunResult(feats, refs)
    return feature_fn
