"""Round ENC0 (PREREGISTERED.md "Round ENC0"): the input encoding (PLE) under three input normalisations on fold 0,
three seeds each: train_std (the Y365 default), window_std and window_rms. Per arm (gru0.read: per-seed rank IC and E5
day mean; the seed ensemble's E5 day mean, SR / day, CI90) and, per normalisation, the ENC effect = SR / day (PLE) -
SR / day (no encoding).
Usage: enc0.py NAME=DIR [NAME=DIR ...]   (names: none_train, ple_train, none_wstd, ple_wstd, none_wrms, ple_wrms; each
DIR a folder of fold_000_seed_* folders). Amendment ENC0-SLOT: a name slot_<norm> is read too; its effect against
none_<norm> is printed beside PLE's, and the VERDICT line stays PLE's (the pre-registered rule).
"""
import sys

from gru0 import read

NORMS = ("train", "wstd", "wrms")


def main(pairs):
    ens = {}
    for name, d in (p.split("=", 1) for p in pairs):
        per, e = read(d)
        ens[name] = e
        print(f"== {name} {d}")
        print(per.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        print(f"seed sd e5_day {per.e5_day.std():.6f} | ensemble({e['n']}) e5 day {e['day']:.6f} SR/day {e['sr']:.4f} "
              f"CI90 [{e['ci'][0]:.6f}, {e['ci'][1]:.6f}]")
    print("== ENC effect per normalisation (SR / day, PLE - none)")
    helps = []
    for n in NORMS:
        a, b = ens.get(f"ple_{n}"), ens.get(f"none_{n}")
        if a is None or b is None:
            print(f"{n}: missing")
            continue
        d = a["sr"] - b["sr"]
        helps.append(d > 0)
        print(f"{n}: none {b['sr']:.4f}  ple {a['sr']:.4f}  effect {d:+.4f}")
    for n in NORMS:
        a, b = ens.get(f"slot_{n}"), ens.get(f"none_{n}")
        if a is not None and b is not None:
            p = ens.get(f"ple_{n}")
            vs = f"  slot - ple {a['sr'] - p['sr']:+.4f}" if p is not None else ""
            print(f"{n}: none {b['sr']:.4f}  slot {a['sr']:.4f}  SLOT effect {a['sr'] - b['sr']:+.4f}{vs}")
    print(f"VERDICT ENC helps under every normalisation read: {bool(helps) and all(helps)} ({sum(helps)}/{len(helps)})")


if __name__ == "__main__":
    main(sys.argv[1:])
