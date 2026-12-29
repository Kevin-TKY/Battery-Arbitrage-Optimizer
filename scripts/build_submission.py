"""Assemble the evaluator-ready submission folder and zip from trained member files.

usage: python scripts/build_submission.py --members results/.../ckpt/full_seed0.pt.final ... --kind forecast --out submission
       [--combo-json <file>]  {"lossless"|"lossy": {"spec": <frozen bess.forecasting.blend spec>, "members": {"tf03": [paths], ...}}}
       the battery entries given there are scheduled by the combo (bess.deploy builds it with bess.forecasting.blend.build)
"""

import argparse
import json
import shutil
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = sorted(p.relative_to(ROOT / "bess") for p in (ROOT / "bess").rglob("*.py"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="*", default=[], help="members shared by both batteries")
    ap.add_argument("--members-lossless", nargs="*", default=[])
    ap.add_argument("--members-lossy", nargs="*", default=[])
    ap.add_argument(
        "--bias-shrink", type=float, default=0.0, help="online_bias_shrink (070 O2); 0 = off"
    )
    ap.add_argument(
        "--mean7-blend", type=float, default=0.0, help="mean7_blend weight (070 O3); 0 = off"
    )
    ap.add_argument("--kind", default="forecast")
    ap.add_argument("--out", default="submission")
    ap.add_argument("--time-limit", type=float, default=10.0)
    ap.add_argument("--horizon-used", type=int, default=1)
    ap.add_argument("--terminal-value", type=float, default=0.0)
    ap.add_argument("--zip", default="submission_ready.zip")
    ap.add_argument(
        "--combo-json", default=None, help="combo specs + logical member paths per battery"
    )
    ap.add_argument(
        "--online-manifest", type=Path, help="copy both online strategies from this manifest"
    )
    a = ap.parse_args()
    out = (ROOT / a.out).resolve()
    zpath = (ROOT / a.zip).resolve()
    if zpath.suffix.lower() != ".zip" or zpath.is_relative_to(out):
        ap.error("choose a .zip path outside the package directory")
    combo = json.loads(Path(a.combo_json).read_text()) if a.combo_json else {}
    for b in ("lossless", "lossy"):
        if b not in combo and not (a.members or getattr(a, f"members_{b}")):
            ap.error(f"{b}: give --members / --members-{b}, or a combo entry in --combo-json")
    if out.exists():
        if out == ROOT or ROOT.is_relative_to(out) or not out.is_dir():
            ap.error("choose a separate package directory")
        if any(out.iterdir()) and not all(
            (out / path).is_file()
            for path in (
                "saved_models/manifest.json",
                "schedule_lossy.py",
                "schedule_lossless.py",
                "bess/deploy.py",
            )
        ):
            ap.error(f"refusing to replace a non-package directory: {out}")
        shutil.rmtree(out)
    (out / "bess").mkdir(parents=True)
    (out / "saved_models").mkdir()
    for m in MODULES:
        (out / "bess" / m).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "bess" / m, out / "bess" / m)
    copied = {}

    def copy(m):
        if m not in copied:
            dst = f"saved_models/member_{len(copied):02d}.pt"
            shutil.copy(m, out / dst)
            copied[m] = dst
        return copied[m]

    man = {
        "kind": a.kind,
        "members": [copy(m) for m in a.members],
        "time_limit_s": a.time_limit,
        "horizon_used": a.horizon_used,
        "terminal_value": a.terminal_value,
        "online_bias_shrink": a.bias_shrink,
        "mean7_blend": a.mean7_blend,
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sources": {"shared": a.members, "lossless": a.members_lossless, "lossy": a.members_lossy},
    }
    for b, lst in (("lossless", a.members_lossless), ("lossy", a.members_lossy)):
        if lst:
            man[f"members_{b}"] = [copy(m) for m in lst]
    if combo:
        man["combo"] = {
            b: {
                "spec": ent["spec"],
                "members": {k: [copy(m) for m in v] for k, v in ent["members"].items()},
                "sources": ent["members"],
                "dev_name": ent.get("dev_name"),
            }
            for b, ent in combo.items()
        }
    if a.online_manifest:
        settings = json.loads(a.online_manifest.read_text())
        for battery in ("lossless", "lossy"):
            if combo[battery]["spec"] != settings["combo"][battery]["spec"]:
                ap.error(f"{battery}: blend differs from the online manifest")
            man[f"online_{battery}"] = settings[f"online_{battery}"]
    (out / "saved_models" / "manifest.json").write_text(json.dumps(man, indent=1))
    for fn in ("schedule_lossless.py", "schedule_lossy.py"):
        shutil.copy(ROOT / fn, out / fn)
    shutil.copy(ROOT / "requirements.txt", out / "requirements.txt")
    readme = ROOT / "docs/package.md"
    if not readme.is_file():
        readme = ROOT / "README.md"
    shutil.copy(readme, out / "README.md")
    (out / "data").mkdir(exist_ok=True)
    (out / "data" / "README.md").write_text(
        "Place the course training_data.csv and initial_history.csv here to retrain or replay. "
        "Inference does not need these files.\n"
    )
    zpath.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                z.write(f, f.relative_to(out))
    print("built", out, "->", zpath, f"{zpath.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
