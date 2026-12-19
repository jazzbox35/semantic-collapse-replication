"""Run the four metrics on one or more independent Iterbots transcripts."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import pandas as pd

from metrics import compute_embedding_diversity_vendi as vendi
from metrics import compute_lexical_diversity as lexical
from metrics import compute_within_run_semantic_similarity as within
from metrics import openrouter_client as router


def vocabulary(path, out):
    x, total = lexical.get_curve(path, "cumulative")
    frame = pd.DataFrame({"window": x, "unique_total": total,
                          "new_words": lexical.to_diff(total)})
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "vocabulary.csv", index=False)
    ax = frame.plot.bar(x="window", rot=0, title=path.name)
    ax.set_xlabel("Window (10 rounds each, last may be shorter)")
    ax.figure.savefig(out / "vocabulary.png", bbox_inches="tight")
    plt.close(ax.figure)


def vendi_report(path, out, rounds, api):
    count = rounds // vendi.WINDOW_SIZE_ROUNDS
    if not count:
        return "needs 10 rounds"
    spec = vendi.RunSpec("Iterbots", path.stem, path.name)
    frame = vendi.parse_transcript(path, spec, expected_rounds=rounds)
    frame = frame[frame.window_id <= count]
    sizes = frame.groupby("window_id").size()
    eligible = sizes[sizes >= vendi.RAREFACTION_M].index
    if not len(eligible):
        return "needs 30 utterances in a full 10-round window"
    if len(eligible) < count:
        print("Skipping sparse Vendi windows:", sizes.index.difference(eligible).tolist())
    frame = frame[frame.window_id.isin(eligible)].reset_index(drop=True)
    frame["embedding_row"] = frame.index
    out.mkdir(parents=True, exist_ok=True)
    if not api and not all(p.exists() for p in vendi.cache_paths(out, spec)):
        return "set OPENROUTER_API_KEY to generate embeddings"
    metadata, vectors = vendi.load_or_create_embeddings(spec, frame, out, api, router.API_KEY_ENV)
    scores = vendi.compute_all_intervals([(spec, metadata, vectors)], windows=eligible)
    scores.to_csv(out / "vendi_by_run_interval.csv", index=False)


def similarity(script, out, *args):
    subprocess.run([sys.executable, Path(__file__).parent / "metrics" / script,
                    "--output-dir", out, *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "With OPENROUTER_API_KEY set, embedding reports send text to OpenRouter "
        "and may incur charges. Pass multiple independent files for cross-run similarity."))
    parser.add_argument("transcripts", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/results"))
    args = parser.parse_args()
    paths = args.transcripts
    if len({p.stem for p in paths}) != len(paths):
        parser.error("Give each transcript a distinct filename.")
    for path in paths:
        if not path.is_file() or path.stem in (".", ".."):
            parser.error(f"Invalid transcript: {path}")
    api = bool(os.getenv(router.API_KEY_ENV, "").strip())
    failed = False

    def run(label, task, *params):
        nonlocal failed
        try:
            reason = task(*params)
            print(label, f"skipped ({reason})" if reason else "done", flush=True)
        except Exception as exc:
            failed = True
            print(label, "failed:", exc, file=sys.stderr)

    for path in paths:
        out = args.output_dir / path.stem
        print(f"{path} -> {out}", flush=True)
        rounds = within.parse_rounds(path.read_text(encoding="utf-8"))
        if not any(text.strip() for _, text in rounds):
            parser.error(f"No messages found in {path}")
        run("Lexical", vocabulary, path, out / "lexical")
        if len(rounds) <= within.WINDOW_SIZE:
            print("Within-run skipped (needs more than 10 rounds)")
        elif not api:
            print("Within-run skipped (set OPENROUTER_API_KEY)")
        else:
            run("Within-run", similarity, "compute_within_run_semantic_similarity.py",
                out / "within_run", "--input-path", path)
        run("Vendi", vendi_report, path, out / "vendi", len(rounds), api)
    if len(paths) < 2:
        print("Cross-run skipped (needs two independent transcripts)")
    elif not api:
        print("Cross-run skipped (set OPENROUTER_API_KEY)")
    else:
        run("Cross-run", similarity, "compute_cross_run_semantic_similarity.py",
            args.output_dir / "cross_run", "--input-files", *paths)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
