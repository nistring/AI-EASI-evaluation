"""Deterministic patient-level splits for the SNUBH whole-body sets -> configs/splits/<dataset>_<split>.txt.

One photo id (file stem) per line. Patient group = run of consecutive hospital numbers (2nd underscore token, H1_<hospital no.>_P10_L0 -> <hospital no.>).

  20_ext_whole: test     = every patient with a photo in data/'20 Ext. (SNUBH-adult)/selected (the WB test photos)
                holdout  = 4 further patient groups (random, seed 0; held-out lesion-segmentation test set)
                train    = the remaining patients
                selected = the selected/ WB test photos that also have pixel masks in whole/ (pixel metrics on the
                           test patients)
  21_ext_child: test     = all photos (test only)

The lists contain hospital numbers: configs/splits/ is gitignored and must stay local.

Run from the repository root: python scripts_rev/make_splits.py [--out DIR]
"""
import argparse
import os
import random

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "configs", "splits")
N_HOLDOUT = 4  # 17 patient groups after merging consecutive hospital numbers: 4 test, 4 holdout, 9 train
SEED = 0


def stems(d):
    return sorted(f.split(".")[0] for f in os.listdir(d) if not f.startswith("."))


def token(stem):
    return stem.split("_")[1]


_GROUP = {}


def build_groups(stem_lists):
    """Hospital-number tokens that are consecutive integers are merged into one patient group. The WB test metadata
    (피부질환_metadata_selected.xlsx, column ID) shows one patient under 2 consecutive numbers (two consecutive numbers), so
    merging runs of consecutive numbers is conservative: it may merge two patients, but never splits one across sets."""
    toks = sorted({int(token(s)) for stems_ in stem_lists for s in stems_})
    group, start = {}, None
    for i, t in enumerate(toks):
        if i == 0 or t != toks[i - 1] + 1:
            start = t
        group[str(t)] = f"G{start}"
    _GROUP.update(group)


def patient(stem):
    return _GROUP.get(token(stem), token(stem))


def write(name, photos):
    with open(os.path.join(OUT, f"{name}.txt"), "w") as f:
        f.write("\n".join(sorted(photos)) + "\n")
    print(f"{name}: {len(photos)} photos, {len(set(map(patient, photos)))} patients")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT, help="output directory (default: configs/splits)")
    OUT = ap.parse_args().out
    os.makedirs(OUT, exist_ok=True)

    adult = os.path.join(REPO, "data", "'20 Ext. (SNUBH-adult)")
    whole = stems(os.path.join(adult, "whole"))
    selected = stems(os.path.join(adult, "selected"))
    build_groups([whole, selected])
    test_patients = sorted(set(map(patient, selected)))
    rest = sorted(set(map(patient, whole)) - set(test_patients))
    holdout_patients = sorted(random.Random(SEED).sample(rest, N_HOLDOUT))
    write("20_ext_whole_test", [s for s in whole if patient(s) in test_patients])
    write("20_ext_whole_holdout", [s for s in whole if patient(s) in holdout_patients])
    write("20_ext_whole_train", [s for s in whole if patient(s) not in test_patients + holdout_patients])
    whole_set = set(whole)
    write("20_ext_whole_selected", [s for s in selected if s in whole_set])

    child = stems(os.path.join(REPO, "data", "'21 Ext. (SNUBH-child)", "images"))
    write("21_ext_child_test", child)
