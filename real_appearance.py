"""How far the real continuations drift from their first frame, as a baseline for the drift of the generated videos.

The real camera moves too, so the CLIP similarity of a generated video's last frame to its reference frame (0.86 for
Veo 3.1 Fast, 0.84 for MiniMax H3; appearance_analysis.py) means little on its own. This samples each real
continuation (results/real_*/clips.csv: the real 8 s after each reference frame, cut by paired_real_clips.py) exactly
with the same CLIP model as appearance_analysis.py (ViT-B/32, LAION-2B), at its first and its last frame, and compares the similarity of the last frame to the first between each generated video and its real continuation
(Wilcoxon signed-rank test on the pairs).

Writes results/appearance/real_frames.csv (one row per real clip for its first and last frame, seconds 0 and 8 as in
results/appearance/frames.csv) and
_output/appearance_real.csv (one row per set). Without the clips in data/real_*/ (or with --from-results) the summary
is rebuilt from results/appearance/real_frames.csv.

    python real_appearance.py
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import cv2

import numpy as np
import polars as pl
from scipy import stats

import appearance_analysis as aa
import common

SETS = {"real_minimax": "minimax_h3", "real_veo3": "veo3"}  # real continuation set: generated set it continues
RESULTS = os.path.join(common.root_dir, "results", "appearance", "real_frames.csv")


def first_last(path: str) -> list:
    """RGB first and last frame (the last frame as in appearance_analysis.sample_frames: frame count - 1)."""
    capture = cv2.VideoCapture(path)
    n = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for index in (0, n - 1):
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None)
    capture.release()
    return frames


def embed_real() -> pl.DataFrame:
    """CLIP embedding of the first and last frame of each real continuation (only these two are compared)."""
    import open_clip
    import torch
    from PIL import Image

    model, _, preprocess = open_clip.create_model_and_transforms(aa.CLIP_MODEL, pretrained=aa.CLIP_WEIGHTS)
    model.eval()
    rows = []
    for real in SETS:
        clips = (pl.read_csv(os.path.join(common.root_dir, "results", real, "clips.csv"))
                 .filter(pl.col("status") == "ok"))
        clips = clips.filter(pl.col("real").map_elements(lambda f: os.path.exists(os.path.join(common.root_dir, f)),
                                                         return_dtype=pl.Boolean))
        paths = [os.path.join(common.root_dir, f) for f in clips["real"]]
        with ThreadPoolExecutor(6) as pool:
            frames = list(pool.map(first_last, paths))
        for row, (first, last) in zip(clips.iter_rows(named=True), frames):
            if first is None or last is None:
                continue
            with torch.no_grad():
                f = model.encode_image(torch.stack([preprocess(Image.fromarray(first)), preprocess(Image.fromarray(last))]))
                f = (f / f.norm(dim=-1, keepdim=True)).numpy()
            for second, k in ((0, 0), (8, 1)):
                rows.append({"set": real, "city": row["city"], "file": row["real"], "generated": row["generated"],
                             "second": second, "similarity_to_first": float(f[k] @ f[0])})
    frames = pl.DataFrame(rows)
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    frames.write_csv(RESULTS)
    return frames


def summarise(real: pl.DataFrame) -> pl.DataFrame:
    generated = (pl.read_csv(os.path.join(common.root_dir, "results", "appearance", "frames.csv"))
                 .filter(pl.col("second") == 8).select("file", pl.col("similarity_to_first").alias("generated_last")))
    rows = []
    for name, model in SETS.items():
        last = (real.filter((pl.col("set") == name) & (pl.col("second") == 8))
                .select("generated", pl.col("similarity_to_first").alias("real_last")))
        pairs = last.join(generated, left_on="generated", right_on="file", how="inner")
        test = stats.wilcoxon(pairs["generated_last"], pairs["real_last"])
        rows.append({"set": name, "generated": model, "clips": last.height, "real_similarity_last": last["real_last"].mean(),
                     "real_below_0.7": (last["real_last"] < 0.7).mean(), "pairs": pairs.height,
                     "generated_similarity_last_pairs": pairs["generated_last"].mean(),
                     "median_difference_generated_minus_real": float(np.median(pairs["generated_last"] - pairs["real_last"])),
                     "wilcoxon_W": float(test.statistic), "p": float(test.pvalue)})
    return pl.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-results", action="store_true", help=f"rebuild the summary from {RESULTS}")
    args = parser.parse_args()
    clips_here = any(os.path.isdir(os.path.join(common.root_dir, "data", s)) for s in SETS)
    real = pl.read_csv(RESULTS) if args.from_results or not clips_here else embed_real()
    summary = summarise(real)
    summary.write_csv(os.path.join(common.get_output_dir(), "appearance_real.csv"))
    with pl.Config(tbl_cols=-1, tbl_width_chars=200):
        print(summary)


if __name__ == "__main__":
    main()
