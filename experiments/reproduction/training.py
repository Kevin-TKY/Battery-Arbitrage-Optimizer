"""Train seed ensembles and assemble the full-year submission."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from bess.evaluation.runner import Runner
from bess.paths import MANIFEST, RESULTS, ROOT

from .recipes import SEEDS, read, write


def train(configs, names, days, tag, seeds, args, out):
    """Only reuse complete fits on request. Never resume an incomplete RNG stream."""
    folders = {}
    for name in sorted(names):
        cfg = dict(configs[name])
        if args.smoke:
            cfg["epochs"] = 1
        runner = Runner(str(out.relative_to(RESULTS) / tag), cfg, seeds, args.device, mode="full")
        folders[name] = runner.dir
        checkpoints = runner.dir / "ckpt"
        checkpoints.mkdir(exist_ok=True)
        for seed in seeds:
            final = checkpoints / f"{tag}_seed{seed}.pt.final"
            if args.reuse and final.is_file():
                continue
            print(
                f"{tag}: {name}, seed {seed}, {cfg['epochs']} epochs, {len(days)} days", flush=True
            )
            with tempfile.TemporaryDirectory(dir=checkpoints) as tmp:
                ckpt = Path(tmp) / "fit.pt"
                _, info = runner.fit(days, seed, ckpt, tag)
                write(runner.dir / f"seed{seed}.json", info)
                Path(str(ckpt) + ".final").replace(final)
    return folders


def package(market, configs, aliases, specs, args, out):
    names = {n for members in aliases.values() for n in members.values()}
    folders = train(configs, names, np.arange(market.n_days), "full", SEEDS, args, out)
    build = {}
    for b, entry in specs.items():
        members = {
            a: [
                (folders[n].relative_to(ROOT) / "ckpt" / f"full_seed{s}.pt.final").as_posix()
                for s in SEEDS
            ]
            for a, n in aliases[b].items()
        }
        build[b] = {**entry, "members": members}
    write(out / "combo.json", build)
    subprocess.run(
        [
            sys.executable,
            "scripts/build_submission.py",
            "--combo-json",
            out / "combo.json",
            "--online-manifest",
            MANIFEST,
            "--out",
            out / "submission",
            "--zip",
            out / "submission.zip",
        ],
        cwd=ROOT,
        check=True,
    )
    saved = out / "submission/saved_models"
    merged = read(saved / "manifest.json")
    for b in specs:
        if merged["combo"][b]["members"] != read(MANIFEST)["combo"][b]["members"]:
            raise ValueError("Generated checkpoint order does not match the deployed manifest")
    if not args.smoke:
        if any(MANIFEST.parent.glob("member_*.pt")):
            print(
                "Existing root weights left intact. Use the rebuilt submission/ for the new models."
            )
        else:
            for path in sorted(saved.glob("member_*.pt")):
                shutil.copyfile(path, MANIFEST.parent / path.name)
