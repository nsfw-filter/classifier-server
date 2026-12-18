"""Score the model on your own images, on your own machine.

Put images in two folders and run:
    MODEL_PATH=./model.onnx python evaluate.py explicit/ safe/

Prints how many explicit images it catches and how many safe images it blocks, at the default
threshold and at the thresholds that block 1% and 0.1% of your safe images. Nothing leaves the machine.
--csv scores.csv writes every image's score so you can pick your own threshold.
"""
import argparse, csv, os, sys

from server import THRESHOLD, classify

EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}


def score_dir(d):
    out = []
    # os.walk drops unreadable directories silently; say so, as for unreadable files
    for root, _, files in os.walk(d, onerror=lambda e: print(f"skipped {e.filename}: {e}", file=sys.stderr)):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() not in EXT:
                continue
            p = os.path.join(root, f)
            try:
                out.append((p, classify(open(p, "rb").read())))
            except Exception as e:  # one unreadable file shouldn't end the run
                print(f"skipped {p}: {e}", file=sys.stderr)
    return out


def pct(k, n):
    return f"{k}/{n} ({100 * k / n:.1f}%)" if n else "n/a"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("explicit")
    ap.add_argument("safe")
    ap.add_argument("--csv")
    a = ap.parse_args()
    ex, sf = score_dir(a.explicit), score_dir(a.safe)
    if not ex or not sf:
        sys.exit("both folders need at least one image")
    zs = sorted((z for _, z in sf), reverse=True)
    rows = [("default", THRESHOLD)]
    for rate in (0.01, 0.001):
        k = int(len(zs) * rate)  # block at most k safe images: threshold just above the (k+1)-th highest safe score
        if k < len(zs):
            rows.append((f"{rate:.1%} of safe blocked", zs[k] + 1e-6))
    print(f"{len(ex)} explicit, {len(sf)} safe images\n")
    print(f"{'threshold':<24}{'z':>20}  {'explicit caught':<22}safe blocked")
    for name, t in rows:
        print(f"{name:<24}{t!r:>20}  {pct(sum(z >= t for _, z in ex), len(ex)):<22}{pct(sum(z >= t for _, z in sf), len(sf))}")
    if len(sf) < 1000:
        print("\nWith fewer than 1,000 safe images the 0.1% row is a rough estimate.")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "folder", "z"])
            w.writerows([(p, "explicit", z) for p, z in ex] + [(p, "safe", z) for p, z in sf])
        print(f"\nScores written to {a.csv}")


if __name__ == "__main__":
    main()
