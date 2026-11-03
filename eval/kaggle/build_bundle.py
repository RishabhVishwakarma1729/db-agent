"""
Pack the agent code, database and gold questions into ONE opaque .dat file for an offline Kaggle kernel.

Why one .dat? Kaggle auto-extracts uploaded zips and that step silently fails for many files, so the zip
is renamed to .dat (stored as one file) and unzipped by the kernel itself. The kernels have no internet,
so the Python wheels the agent needs also travel in the bundle (see --wheels). The language-model weights
are NOT bundled: they are attached from Kaggle's own Models library (model_sources in kernel-metadata.json).

Usage (from the repository root):
    python eval/kaggle/build_bundle.py --out ../kaggle_stage_dbagent --owner <your-kaggle-username> --wheels ../kaggle_stage_dbagent/wheels

It writes dataset/ (the bundle + dataset-metadata.json) and kernel_smoke/ + kernel_full/ under --out.
Then:  kaggle datasets create -p <out>/dataset      and      kaggle kernels push -p <out>/kernel_smoke
"""
from __future__ import annotations  # allows modern type hints on older Pythons

import argparse  # command-line options
import json  # write the metadata files
import re  # patch the MODE line
import zipfile  # build the bundle
from pathlib import Path  # easy file paths

ROOT = Path(__file__).resolve().parent.parent.parent  # the project's root folder (three levels up from this file)
DATASET_SLUG = "dbagent-bundle"  # the dataset's name on Kaggle
BUNDLE_NAME = "dbagent-bundle.dat"  # the single file inside it

# Kaggle Models handle: owner/model/framework/variation/version
MODELS = {
    "smoke": ["qwen-lm/qwen2.5/transformers/0.5b-instruct/1"],
    "full": ["qwen-lm/qwen2.5/transformers/3b-instruct/1", "qwen-lm/qwen2.5/transformers/7b-instruct/1"],
}


def main() -> None:  # build the bundle and both kernel folders
    ap = argparse.ArgumentParser()  # read the command-line options
    ap.add_argument("--out", required=True, help="staging folder (keep it outside the repo)")  # where to write everything
    ap.add_argument("--owner", required=True, help="your Kaggle username")  # your Kaggle username
    ap.add_argument("--wheels", type=Path, help="folder of .whl files to install offline in the kernel")  # optional offline wheel files
    args = ap.parse_args()  # parse what was typed

    out = Path(args.out)  # the staging folder
    (out / "dataset").mkdir(parents=True, exist_ok=True)  # make sure the dataset folder exists
    bundle = out / "dataset" / BUNDLE_NAME  # the path of the bundle file

    files = [p for p in (ROOT / "src").glob("*.py")]  # all of the agent's source files
    files += [ROOT / "eval" / "evaluate.py", ROOT / "eval" / "gold_queries.json", ROOT / "eval" / "kaggle" / "hf_server.py",  # plus the evaluation script, gold questions, model server and database
              ROOT / "db" / "ecommerce.db"]
    n = 0  # count the files added
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:  # create the zip
        for f in files:  # add each file
            if not f.exists():  # a missing file would make a broken bundle
                raise SystemExit(f"missing: {f}")  # stop and name it
            zf.write(f, f.relative_to(ROOT).as_posix())  # store it under its path inside the project
            n += 1  # count it
        for w in (args.wheels.glob("*.whl") if args.wheels else []):  # add the offline wheel files too
            zf.write(w, f"wheels/{w.name}")  # store them in a wheels folder
            n += 1  # count them
    print(f"{n} files -> {bundle} ({bundle.stat().st_size / 1e6:.1f} MB)")  # report the size

    (out / "dataset" / "dataset-metadata.json").write_text(json.dumps(  # tell Kaggle the dataset's name and licence
        {"id": f"{args.owner}/{DATASET_SLUG}", "title": DATASET_SLUG, "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")

    for mode in ("smoke", "full"):  # make one kernel folder per mode
        folder = out / f"kernel_{mode}"  # kernel_smoke or kernel_full
        folder.mkdir(exist_ok=True)  # create it
        src = (ROOT / "eval" / "kaggle" / "kernel.py").read_text(encoding="utf-8")  # the kernel script template
        # Replace the real assignment line only (the text "MODE = None" also appears in the file's description).
        patched, count = re.subn(r"(?m)^MODE = None[ \t]*(#.*)?$", f'MODE = "{mode}"', src, count=1)
        if count != 1:  # the placeholder line was not found exactly once
            raise SystemExit("could not find the line 'MODE = None' in kernel.py")  # stop rather than build a kernel that cannot run
        (folder / "kernel.py").write_text(patched, encoding="utf-8")  # save the patched script
        (folder / "kernel-metadata.json").write_text(json.dumps({  # tell Kaggle how to run it: GPU on, internet off, which dataset and models
            "id": f"{args.owner}/dbagent-local-llm-{mode}", "title": f"dbagent-local-llm-{mode}", "code_file": "kernel.py",
            "language": "python", "kernel_type": "script", "is_private": "true",
            "enable_gpu": "true", "enable_internet": "false",
            "dataset_sources": [f"{args.owner}/{DATASET_SLUG}"],
            "model_sources": MODELS[mode]}, indent=2), encoding="utf-8")
    print("wrote dataset-metadata.json, kernel_smoke/, kernel_full/ under", out)  # summarise what was written


if __name__ == "__main__":  # run only when executed directly
    main()  # do the work
