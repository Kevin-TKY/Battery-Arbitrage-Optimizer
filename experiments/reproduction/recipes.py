"""Validate the release and resolve the two hold-out shortlists."""

import hashlib
import json
from pathlib import Path

from bess.evaluation.runner import cfg_hash
from bess.paths import MANIFEST, ROOT

DATA = {
    "initial_history.csv": "015dbe706730c296060b3c27c56d2334785b0c97934f27f4d4fe1c388dd02c4f",
    "training_data.csv": "de8067291c28737db2b3867155d0e8c973d5202423ac64e1d8e4299260fb1092",
}
SEEDS = (0, 1, 2)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def recipes():
    """Resolve aliases via the archived config hashes, not guesses or glob order."""
    for file, digest in DATA.items():
        if hashlib.sha256((ROOT / "data" / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"data/{file} does not match the released course file")
    configs = {
        c["name"]: c
        for path in sorted((ROOT / "configs").glob("final_members*.json"))
        for c in read(path)
    }
    names = {f"{n}_{cfg_hash(c)}": n for n, c in configs.items()}
    specs = read(ROOT / "records/final_combo2.json")
    manifest = read(MANIFEST)
    aliases = {}
    for b, entry in specs.items():
        saved = manifest["combo"][b]
        if entry["spec"] != saved["spec"] or entry["members"] != saved["sources"]:
            raise ValueError(f"{b}: inconsistent frozen blend or checkpoint paths")
        aliases[b] = {}
        for alias, paths in entry["members"].items():
            folder = Path(paths[0]).parents[1]
            if paths != [f"{folder.as_posix()}/ckpt/full_seed{s}.pt.final" for s in SEEDS]:
                raise ValueError(f"{b}/{alias}: unexpected seed files")
            aliases[b][alias] = names[folder.name]
    return configs, aliases, specs


def shortlist(configs):
    """Recover the six entrants per battery from phases 90a, 90r1 and 91."""
    configs = dict(configs)
    configs["rank_l3.0"] = dict(
        configs["tf_03"], name="rank_l3.0", loss="mse+rank", rank_lambda=3.0, rank_margin=0.1
    )
    configs["moe4k2_dfl"] = dict(
        configs["tl_spo_a0"], name="moe4k2_dfl", ff="moe", n_experts=4, top_k=2, moe_aux=0.01
    )
    for name in ("rank_l3.0", "moe4k2_dfl"):
        configs[name].pop("src", None)
    members = read(ROOT / "records/90h_combo/table.json")["members"]
    entrants = read(ROOT / "records/91_holdout2/entrants.json")["entrants"]
    # The two previous blends are recorded in 90a_generalization.py (A2).
    tf = {"type": "member", "name": "tf03"}
    previous = {
        "lossless": {
            "type": "weighted",
            "parts": [tf, {"type": "member", "name": "tlspo"}],
            "weights": [0.25, 0.75],
        },
        "lossy": {
            "type": "weighted",
            "parts": [{"type": "anchor", "kind": "daytype"}, tf],
            "weights": [0.5, 0.5],
        },
    }
    recipes, aliases = {}, {}
    for b, entries in entrants.items():
        existing = {f"incumbent:combo_best_single_{b}": previous[b], "ref:s1_tf_03": tf}
        recipes[b] = {
            e["name"]: e["spec"] if e["kind"] == "combo" else existing[e["name"]] for e in entries
        }
        used = {
            p["name"]
            for spec in recipes[b].values()
            for p in spec.get("parts", [spec])
            if p["type"] == "member"
        }
        aliases[b] = {a: members[a][b].split("/")[1] for a in used}
    return configs, recipes, aliases
