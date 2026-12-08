"""The (out folder, seed) runs and the folds a reader reads: every seed found in the given out folders (a folder given
twice is read once), and the folds whose test tables exist for every run."""
import glob
import os


def runs_and_folds(*outs):
    runs = []
    for o in dict.fromkeys(outs):
        seeds = sorted({int(d.rsplit("_seed_", 1)[1]) for d in glob.glob(f"{o}/fold_*_seed_*")})
        runs += [(o, s) for s in seeds]

    def done(o, s):
        return {os.path.basename(d).split("_seed_")[0] for d in glob.glob(f"{o}/fold_*_seed_{s}")
                if os.path.exists(f"{d}/test_table.parquet") and os.path.exists(f"{d}/panel_frame_test.parquet")}
    folds = sorted(set.intersection(*[done(o, s) for o, s in runs])) if runs else []
    return runs, folds
