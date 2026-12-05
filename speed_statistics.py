"""Statistical tests and figures on the crossing speed of the generated clips, for the paper.

Reads the same tracked sets as generated_speeds.py (Veo 3.1 Fast, MiniMax H3 and the real continuations of the MiniMax
reference frames) and CROWD's per-city table, and writes to <output>:

- generated_statistics.csv  one row per test: what was compared, the estimate with its 95% interval, the test
                            statistic and p-value (with --scaled also the real continuations scaled to MiniMax H3's
                            864x480 against the original ones and against MiniMax H3)
                            and, with crowd/city_footage.csv (city_footage.py), whether cities with more YouTube
                            footage, people, economic output or an English-speaking country were generated closer to
                            CROWD's speed, also against guessing one speed for every city (the real continuations
                            too, as a control for the few clips per city), and the spread of CROWD's own city medians;
                            city rank correlations with a permutation p; the shape of each set's
                            speed distribution (spread, share of fast crossings), how MiniMax H3's clip speed follows
                            that of its real continuation, and, with results/appearance/frames.csv, whether clips that
                            kept the look of their city also kept the speed and the crossing; with --veo-real the
                            Veo 3.1 Fast clips against the real continuations of their reference frames (crossings
                            kept, paired speed), and their speed gap against MiniMax H3's on the same cities
- generated_reliability.csv per set: split-half reliability of the city medians, and the clips per city that a
                            reliability of 0.8 would need

and the figures ecdf_speed_sets (speed of every crossing per set) and hist_speed_paired_difference (MiniMax H3 and,
with --veo-real, Veo 3.1 Fast minus the real continuation, per clip); with --readme also to readme/, with --pdf-dir also as PDF.

Crossings within a clip, and clips within a city, are not independent, so intervals come from bootstraps that resample
whole clips (set medians), clip pairs (paired differences) or cities (city-level statistics), and tests are run on
clip or city medians rather than on single crossings.

    uv run python speed_statistics.py --readme
"""

import argparse
import os

import numpy as np
import plotly.graph_objects as go
import polars as pl
from scipy import stats

import common
import readme_figures
from generated_speeds import CROWD, MIN_TRACKS, SETS, SPEED, folder_cities, read_run
from utils.plotting.crossings import Crossings, io

REPS = 5000
SEED = 2026
TARGET_RELIABILITY = 0.8
FAST = 1.6  # m/s: a brisk walk or faster, the upper tail of crossing speed
ENGLISH = ("United States", "Canada", "United Kingdom", "Australia", "New Zealand", "Ireland")
INITIATION = "hesitation_s"  # crossing initiation time, only for pedestrians seen standing before they cross


def bootstrap(groups: list, statistic, reps: int = REPS) -> tuple:
    """95% percentile interval of statistic(list of groups) over resamples of whole groups."""
    rng = np.random.default_rng(SEED)
    values = [statistic([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(reps)]
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


def pooled_median(groups: list) -> float:
    return float(np.median(np.concatenate(groups)))


def row(analysis: str, set_: str, reference: str, n: int, estimate: float, ci: tuple = (None, None),
        statistic: str = "", value: float = None, p: float = None) -> dict:
    return {"analysis": analysis, "set": set_, "reference": reference, "n": n, "estimate": estimate,
            "ci_low": ci[0], "ci_high": ci[1], "statistic": statistic, "value": value, "p": p}


def clip_table(videos: pl.DataFrame, crossings: pl.DataFrame) -> pl.DataFrame:
    """Per set and clip: crossings, m/s speeds and their median, and initiation times."""
    return (videos.join(crossings.group_by("set", "video").agg(
        pl.len().alias("crossings"), pl.col(SPEED).drop_nulls().alias("speeds"),
        pl.col(INITIATION).drop_nulls().alias("initiations")), on=["set", "video"], how="left")
        .with_columns(pl.col("crossings").fill_null(0), pl.col("speeds", "initiations").fill_null([]))
        .with_columns(pl.col("speeds").list.median().alias("median_speed"))
        .sort("set", "city", "video"))  # a fixed order, so the seeded bootstraps give the same intervals every run


def usability_tests(clips: pl.DataFrame) -> list:
    rows = []
    pairs = (clips.filter(pl.col("set") == "minimax_h3").select("video", "crossings")
             .join(clips.filter(pl.col("set") == "real_minimax").select("video", pl.col("crossings").alias("real")),
                   on="video"))
    generated_only = pairs.filter((pl.col("crossings") > 0) & (pl.col("real") == 0)).height
    real_only = pairs.filter((pl.col("crossings") == 0) & (pl.col("real") > 0)).height
    test = stats.binomtest(generated_only, generated_only + real_only)  # exact McNemar test
    rows.append(row("clips with a crossing: MiniMax H3 minus real continuation (exact McNemar)", "minimax_h3",
                    "real_minimax", pairs.height, (generated_only - real_only) / pairs.height,
                    statistic="discordant pairs generated-only/real-only", value=generated_only / max(real_only, 1),
                    p=test.pvalue))
    rho = stats.spearmanr(pairs["crossings"], pairs["real"])
    rows.append(row("crossings per clip, MiniMax H3 against real continuation (Spearman)", "minimax_h3",
                    "real_minimax", pairs.height, rho.statistic, statistic="rho", value=rho.statistic,
                    p=rho.pvalue))
    veo_cities = clips.filter(pl.col("set") == "veo3")["city"].unique()
    shared = clips.filter(pl.col("city").is_in(veo_cities.implode()))
    counts = {s: (shared.filter((pl.col("set") == s) & (pl.col("crossings") > 0)).height,
                  shared.filter(pl.col("set") == s).height) for s in ("veo3", "minimax_h3")}
    (a, n), (b, m) = counts["veo3"], counts["minimax_h3"]
    odds, p = stats.fisher_exact([[a, n - a], [b, m - b]])
    rows.append(row("clips with a crossing: Veo 3.1 Fast minus MiniMax H3 on the Veo cities (Fisher)", "veo3",
                    "minimax_h3", n + m, a / n - b / m, statistic="odds ratio", value=odds, p=p))
    return rows


def paired_speed(with_speed: pl.DataFrame, a: str, b: str, label: str) -> list:
    """Clip median speed of set a against set b on the same clips: Wilcoxon signed-rank test and Spearman."""
    pairs = (with_speed.filter(pl.col("set") == a).select("video", "median_speed")
             .join(with_speed.filter(pl.col("set") == b).select("video", pl.col("median_speed").alias("other")),
                   on="video"))
    if pairs.height < 5:
        return []
    difference = (pairs["median_speed"] - pairs["other"]).to_numpy()
    test = stats.wilcoxon(difference)
    rho = stats.spearmanr(pairs["median_speed"], pairs["other"])
    return [row(f"clip median speed: {label} (Wilcoxon signed-rank)", a, b, len(difference),
                float(np.median(difference)), bootstrap([np.array([d]) for d in difference], pooled_median), "W",
                test.statistic, test.pvalue),
            row(f"clip median speed: {label} (Spearman)", a, b, pairs.height, rho.statistic, statistic="rho",
                value=rho.statistic, p=rho.pvalue)]


def speed_tests(clips: pl.DataFrame, crowd: pl.DataFrame) -> list:
    rows = []
    with_speed = clips.filter(pl.col("speeds").list.len() > 0)
    for s in SETS:
        groups = [np.array(v) for v in with_speed.filter(pl.col("set") == s)["speeds"].to_list()]
        if groups:
            rows.append(row("median crossing speed (m/s), clip bootstrap", s, "", sum(map(len, groups)),
                            pooled_median(groups), bootstrap(groups, pooled_median)))

    rows += paired_speed(with_speed, "minimax_h3", "real_minimax", "MiniMax H3 minus real continuation")

    veo_cities = with_speed.filter(pl.col("set") == "veo3")["city"].unique().implode()
    shared = with_speed.filter(pl.col("city").is_in(veo_cities))
    veo, minimax = (shared.filter(pl.col("set") == s)["median_speed"].to_numpy() for s in ("veo3", "minimax_h3"))
    test = stats.mannwhitneyu(veo, minimax)
    rows.append(row("clip median speed: Veo 3.1 Fast minus MiniMax H3 on the Veo cities (Mann-Whitney)", "veo3",
                    "minimax_h3", len(veo) + len(minimax), float(np.median(veo) - np.median(minimax)),
                    statistic="U", value=test.statistic, p=test.pvalue))

    # City level: each set's city medians against CROWD's and against the real continuations'.
    cities = (with_speed.group_by("set", "city").agg(pl.col("speeds").explode())
              .filter(pl.col("speeds").list.len() >= MIN_TRACKS)
              .with_columns(pl.col("speeds").list.median().alias("median")))
    references = {"crowd": crowd.filter(pl.col("n") >= MIN_TRACKS).select(pl.col("locality").alias("city"),
                                                                          pl.col("median").alias("ref")),
                  "real_minimax": cities.filter(pl.col("set") == "real_minimax")
                  .select("city", pl.col("median").alias("ref"))}
    for s in SETS:
        for reference, ref in references.items():
            if s == reference:
                continue
            pair = cities.filter(pl.col("set") == s).select("city", "median").join(ref, on="city").sort("city")
            if pair.height < 5:
                continue
            x, y = pair["ref"].to_numpy(), pair["median"].to_numpy()
            points = [np.array([[a, b]]) for a, b in zip(x, y)]
            rho = stats.spearmanr(x, y)
            permutation = stats.permutation_test((y,), lambda v: stats.spearmanr(v, x).statistic,
                                                 permutation_type="pairings", n_resamples=9999, random_state=SEED)
            rows.append(row("city medians, rank correlation (Spearman, city bootstrap, permutation p)", s, reference,
                            pair.height, rho.statistic,
                            bootstrap(points, lambda g: stats.spearmanr(*np.concatenate(g).T).statistic),
                            "rho", rho.statistic, permutation.pvalue))
            test = stats.wilcoxon(y - x)
            rows.append(row("city medians, difference in m/s (Wilcoxon signed-rank, city bootstrap)", s, reference,
                            pair.height, float(np.median(y - x)),
                            bootstrap(points, lambda g: float(np.median(np.diff(np.concatenate(g), axis=1)))),
                            "W", test.statistic, test.pvalue))

            def spread(g):
                both = np.concatenate(g)
                return stats.iqr(both[:, 1]) / stats.iqr(both[:, 0])
            rows.append(row("city medians, interquartile range relative to the reference (city bootstrap)", s,
                            reference, pair.height, spread(points), bootstrap(points, spread)))

    crowd_here = references["crowd"].join(cities.select("city").unique(), on="city")["ref"].to_numpy()
    rows.append(row(f"CROWD city medians over the generated cities: interquartile range (range "
                    f"{crowd_here.min():.2f}-{crowd_here.max():.2f}, SD {crowd_here.std(ddof=1):.3f})", "crowd", "",
                    len(crowd_here), float(stats.iqr(crowd_here))))

    # Does the city explain speed within a set at all? Kruskal-Wallis across cities on clip medians.
    for s in SETS:
        mine = with_speed.filter(pl.col("set") == s)
        keep = mine.group_by("city").len().filter(pl.col("len") >= 3)["city"].implode()
        groups = [g["median_speed"].to_numpy()
                  for _, g in mine.filter(pl.col("city").is_in(keep)).group_by("city", maintain_order=True)]
        if len(groups) < 3:
            continue
        test = stats.kruskal(*groups)
        n, k = sum(map(len, groups)), len(groups)
        rows.append(row("clip median speed across cities (Kruskal-Wallis, eta squared H)", s, "", n,
                        (test.statistic - k + 1) / (n - k), statistic=f"H ({k} cities)", value=test.statistic,
                        p=test.pvalue))
    return rows


def footage_tests(clips: pl.DataFrame, crowd: pl.DataFrame, footage: pl.DataFrame) -> list:
    """Are cities better represented online (a proxy for training data) generated closer to CROWD's speed?"""
    rows = []
    ref = (crowd.filter(pl.col("n") >= MIN_TRACKS).join(footage, on=["locality", "country"], how="left")
           .rename({"locality": "city", "median": "crowd"}))
    cities = (clips.filter(pl.col("speeds").list.len() > 0).group_by("set", "city")
              .agg(pl.col("speeds").explode(), pl.len().alias("clips_with_speed"))
              .filter(pl.col("speeds").list.len() >= MIN_TRACKS)
              .with_columns(pl.col("speeds").list.median().alias("median")))
    # real_minimax as a control: with about ten 8-s clips per city, how close do real scenes come to CROWD?
    for s in ("minimax_h3", "veo3", "real_minimax"):
        mine = cities.filter(pl.col("set") == s).join(ref, on="city").sort("city")
        if mine.height < 5:
            continue
        error = (mine["median"] - mine["crowd"]).abs().to_numpy()
        # the same error if the model had generated one speed, its median over cities, for every city
        guess = (mine["crowd"] - mine["median"].median()).abs().to_numpy()
        for proxy in ("footage_h", "videos", "population", "gmp_billion_usd", "clips_with_speed"):
            x = mine[proxy].cast(pl.Float64).to_numpy()
            ok = ~np.isnan(x)
            rho = stats.spearmanr(x[ok], error[ok])
            rows.append(row(f"city |median - CROWD| against {proxy} (Spearman)", s, "crowd", int(ok.sum()),
                            rho.statistic, statistic="rho", value=rho.statistic, p=rho.pvalue))
            if proxy == "footage_h":
                rho = stats.spearmanr(x[ok], (error - guess)[ok])
                rows.append(row("city |median - CROWD| minus that of one speed for all cities, against footage_h "
                                "(Spearman)", s, "crowd", int(ok.sum()), rho.statistic, statistic="rho",
                                value=rho.statistic, p=rho.pvalue))
        english = mine["country"].is_in(ENGLISH).to_numpy()
        if english.sum() >= 3 and (~english).sum() >= 3:
            test = stats.mannwhitneyu(error[english], error[~english])
            rows.append(row(f"city |median - CROWD|: English-speaking ({english.sum()}) minus other cities "
                            "(Mann-Whitney)", s, "crowd", len(error),
                            float(np.median(error[english]) - np.median(error[~english])), statistic="U",
                            value=test.statistic, p=test.pvalue))
        test = stats.wilcoxon(error - guess)
        rows.append(row(f"city |median - CROWD| (median {np.median(error):.3f}) minus that of one speed for all "
                        f"cities (median {np.median(guess):.3f}) (Wilcoxon signed-rank)", s, "crowd", len(error),
                        float(np.median(error - guess)), statistic="W", value=test.statistic, p=test.pvalue))
    return rows


def wilson(k: int, n: int) -> tuple:
    """95% Wilson interval of a proportion."""
    z, p = 1.96, k / n
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def veo_pair_tests(clips: pl.DataFrame, real: pl.DataFrame) -> list:
    """Veo 3.1 Fast against the real continuations of its reference frames (real_veo3; Tanvir recovered the source of
    124 of its frames), as MiniMax H3 against real_minimax: crossings kept, paired speed, and whether Veo's speed gap
    to its real scenes differs from MiniMax H3's to its own."""
    rows = []
    both = pl.concat([clips, real], how="diagonal_relaxed")
    pairs = (both.filter(pl.col("set") == "veo3").select("video", "crossings")
             .join(both.filter(pl.col("set") == "real_veo3").select("video", pl.col("crossings").alias("real")),
                   on="video"))
    with_crossing = int((pairs["real"] > 0).sum())
    rows.append(row("clips with a crossing: real continuations of the Veo frames (Wilson)", "real_veo3", "",
                    pairs.height, with_crossing / pairs.height, wilson(with_crossing, pairs.height)))
    generated = int((pairs["crossings"] > 0).sum())
    rows.append(row("clips with a crossing: Veo 3.1 Fast clips with a real continuation (Wilson)", "veo3", "",
                    pairs.height, generated / pairs.height, wilson(generated, pairs.height)))
    generated_only = pairs.filter((pl.col("crossings") > 0) & (pl.col("real") == 0)).height
    real_only = pairs.filter((pl.col("crossings") == 0) & (pl.col("real") > 0)).height
    rows.append(row(f"clips with a crossing: Veo 3.1 Fast minus real continuation (exact McNemar; real clips with a "
                    f"crossing {with_crossing}, lost by Veo {real_only}, added {generated_only})", "veo3", "real_veo3",
                    pairs.height, (generated_only - real_only) / pairs.height,
                    statistic="discordant pairs generated-only/real-only", value=generated_only / max(real_only, 1),
                    p=stats.binomtest(generated_only, generated_only + real_only).pvalue
                    if generated_only + real_only else None))
    with_speed = both.filter(pl.col("speeds").list.len() > 0)
    groups = [np.array(v) for v in with_speed.filter(pl.col("set") == "real_veo3")["speeds"].to_list()]
    if groups:
        rows.append(row("median crossing speed (m/s), clip bootstrap", "real_veo3", "", sum(map(len, groups)),
                        pooled_median(groups), bootstrap(groups, pooled_median)))
    rows += paired_speed(with_speed, "veo3", "real_veo3", "Veo 3.1 Fast minus real continuation")
    # Both gaps on the same cities: the cities of the Veo pairs (RQ4 compares the models on shared cities only)
    gaps, pair_cities = {}, None
    for model, reference in (("veo3", "real_veo3"), ("minimax_h3", "real_minimax")):
        pair = (with_speed.filter(pl.col("set") == model).select("video", "city", "median_speed")
                .join(with_speed.filter(pl.col("set") == reference).select("video", pl.col("median_speed")
                                                                           .alias("real")), on="video"))
        if pair_cities is None:
            pair_cities = pair["city"].unique().implode()
        else:
            pair = pair.filter(pl.col("city").is_in(pair_cities))
        gaps[model] = (pair["median_speed"] - pair["real"]).to_numpy()
    if len(gaps["veo3"]) >= 5:
        test = stats.mannwhitneyu(gaps["veo3"], gaps["minimax_h3"])
        rows.append(row(f"clip speed minus its real continuation: Veo 3.1 Fast ({len(gaps['veo3'])}, median "
                        f"{np.median(gaps['veo3']):+.3f}) minus MiniMax H3 ({len(gaps['minimax_h3'])}, median "
                        f"{np.median(gaps['minimax_h3']):+.3f}), on the cities of the Veo pairs (Mann-Whitney)", "veo3", "minimax_h3",
                        len(gaps["veo3"]) + len(gaps["minimax_h3"]),
                        float(np.median(gaps["veo3"]) - np.median(gaps["minimax_h3"])), statistic="U",
                        value=test.statistic, p=test.pvalue))
    # Hand-picked Veo scenes against MiniMax H3's automatically found ones, both real, on the Veo cities
    veo_cities = with_speed.filter(pl.col("set") == "real_veo3")["city"].unique().implode()
    a, b = (with_speed.filter((pl.col("set") == s) & pl.col("city").is_in(veo_cities))["median_speed"].to_numpy()
            for s in ("real_veo3", "real_minimax"))
    if len(a) >= 5 and len(b) >= 5:
        test = stats.mannwhitneyu(a, b)
        rows.append(row(f"clip median speed of the real continuations: Veo frames ({len(a)}, median {np.median(a):.3f}) "
                        f"minus MiniMax H3 frames ({len(b)}, median {np.median(b):.3f}) on the Veo cities "
                        f"(Mann-Whitney)", "real_veo3", "real_minimax", len(a) + len(b),
                        float(np.median(a) - np.median(b)), statistic="U", value=test.statistic, p=test.pvalue))
    return rows


def initiation_tests(clips: pl.DataFrame) -> list:
    """Crossing initiation time: how often it can be measured, and its median, per set and per MiniMax/real pair."""
    rows = []
    for s in SETS:
        mine = clips.filter(pl.col("set") == s)
        groups = [np.array(v) for v in mine["initiations"].to_list() if len(v)]
        if groups:
            rows.append(row("crossing initiation time (s), clip bootstrap", s, "", sum(map(len, groups)),
                            pooled_median(groups), bootstrap(groups, pooled_median),
                            "clips with an initiation time", len(groups)))
    pairs = (clips.filter(pl.col("set") == "minimax_h3").select("video", pl.col("initiations").list.len().alias("g"))
             .join(clips.filter(pl.col("set") == "real_minimax")
                   .select("video", pl.col("initiations").list.len().alias("r")), on="video"))
    generated_only = pairs.filter((pl.col("g") > 0) & (pl.col("r") == 0)).height
    real_only = pairs.filter((pl.col("g") == 0) & (pl.col("r") > 0)).height
    if generated_only + real_only:
        rows.append(row("clips with an initiation time: MiniMax H3 minus real continuation (exact McNemar)",
                        "minimax_h3", "real_minimax", pairs.height, (generated_only - real_only) / pairs.height,
                        statistic="discordant pairs generated-only/real-only",
                        value=generated_only / max(real_only, 1),
                        p=stats.binomtest(generated_only, generated_only + real_only).pvalue))
    return rows


def shape_tests(clips: pl.DataFrame) -> list:
    """Spread and fast tail of each set's crossing speeds, and how MiniMax H3's speed follows its real continuation."""
    rows = []
    with_speed = clips.filter(pl.col("speeds").list.len() > 0).sort("set", "city", "video")
    for s in SETS:
        groups = [np.array(v) for v in with_speed.filter(pl.col("set") == s)["speeds"].to_list()]
        if not groups:
            continue
        n = sum(map(len, groups))
        for name, statistic in (
                ("interquartile range of crossing speed (m/s)", lambda g: float(stats.iqr(np.concatenate(g)))),
                (f"share of crossings faster than {FAST} m/s", lambda g: float(np.mean(np.concatenate(g) > FAST))),
                ("share of crossings slower than 1.0 m/s", lambda g: float(np.mean(np.concatenate(g) < 1.0)))):
            rows.append(row(f"{name}, clip bootstrap", s, "", n, statistic(groups), bootstrap(groups, statistic)))
    pairs = (with_speed.filter(pl.col("set") == "minimax_h3").select("video", pl.col("median_speed").alias("generated"))
             .join(with_speed.filter(pl.col("set") == "real_minimax").select("video", pl.col("median_speed")
                                                                              .alias("real")), on="video"))
    if pairs.height >= 10:
        points = [np.array([[r, g]]) for r, g in zip(pairs["real"], pairs["generated"])]
        fit = stats.linregress(pairs["real"], pairs["generated"])
        rows.append(row("clip median speed: MiniMax H3 against its real continuation, slope (least squares, pair "
                        "bootstrap; 1 = follows the real speed, 0 = ignores it)", "minimax_h3", "real_minimax",
                        pairs.height, fit.slope, bootstrap(points, lambda g: stats.linregress(*np.concatenate(g).T).slope),
                        "slope", fit.slope, fit.pvalue))
        third = pairs.with_columns(pl.col("real").rank("ordinal").alias("rank"))
        for k, name in enumerate(("slowest", "middle", "fastest")):
            part = third.filter((pl.col("rank") > k * pairs.height / 3) & (pl.col("rank") <= (k + 1) * pairs.height / 3))
            difference = (part["generated"] - part["real"]).to_numpy()
            rows.append(row(f"clip median speed: MiniMax H3 minus real continuation, {name} third of real speeds "
                            f"(real median {part['real'].median():.2f}, MiniMax H3 median {part['generated'].median():.2f})",
                            "minimax_h3", "real_minimax", part.height, float(np.median(difference)),
                            bootstrap([np.array([d]) for d in difference], pooled_median)))
    return rows


def appearance_tests(clips: pl.DataFrame, frames: pl.DataFrame) -> list:
    """Did MiniMax H3 clips that kept the look of their city (CLIP, last frame) also keep the speed and the crossing?"""
    last = (frames.filter(pl.col("model") == "minimax_h3")
            .with_columns(pl.col("file").str.split("/").list.last().str.replace(r"\.[^.]+$", "").alias("video"))
            .sort("second").group_by("video")
            .agg(pl.col("city_rank").last().alias("rank"), pl.col("similarity_to_first").last().alias("similarity")))
    mine = clips.filter(pl.col("set") == "minimax_h3").select("video", "crossings", "median_speed")
    real = clips.filter(pl.col("set") == "real_minimax").select("video", pl.col("crossings").alias("real_crossings"),
                                                                pl.col("median_speed").alias("real_speed"))
    both = mine.join(real, on="video").join(last, on="video")
    rows = []
    paired = both.drop_nulls(["median_speed", "real_speed"]).with_columns(
        (pl.col("median_speed") - pl.col("real_speed")).abs().alias("error"))
    kept, lost = (paired.filter(pl.col("rank") <= 5)["error"], paired.filter(pl.col("rank") > 5)["error"])
    if kept.len() >= 5 and lost.len() >= 5:
        test = stats.mannwhitneyu(kept, lost)
        rows.append(row(f"clip |MiniMax H3 - real continuation| speed: city in CLIP's top five in the last frame "
                        f"({kept.len()}, median {kept.median():.3f}) minus not ({lost.len()}, median "
                        f"{lost.median():.3f}) (Mann-Whitney)", "minimax_h3", "real_minimax", paired.height,
                        float(kept.median() - lost.median()), statistic="U", value=test.statistic, p=test.pvalue))
    scenes = both.filter(pl.col("real_crossings") > 0)
    kept, lost = (scenes.filter(pl.col("crossings") > 0)["similarity"], scenes.filter(pl.col("crossings") == 0)["similarity"])
    if kept.len() >= 5 and lost.len() >= 5:
        test = stats.mannwhitneyu(kept, lost)
        rows.append(row(f"CLIP similarity of the last frame to the first: MiniMax H3 clips that kept the crossing of "
                        f"their real continuation ({kept.len()}, median {kept.median():.3f}) minus those that lost it "
                        f"({lost.len()}, median {lost.median():.3f}) (Mann-Whitney)", "minimax_h3", "real_minimax",
                        scenes.height, float(kept.median() - lost.median()), statistic="U", value=test.statistic,
                        p=test.pvalue))
    return rows


def reliability(clips: pl.DataFrame, reps: int = 2000) -> pl.DataFrame:
    """Split-half reliability of the city medians: split each city's clips at random into halves, take the median
    speed of each half, correlate the halves across cities and step the correlation up to the full number of clips
    (Spearman-Brown)."""
    rng = np.random.default_rng(SEED)
    rows = []
    for s in SETS:
        cities = [[np.array(v) for v in g["speeds"].to_list()]
                  for _, g in clips.filter((pl.col("set") == s) & (pl.col("speeds").list.len() > 0))
                  .group_by("city", maintain_order=True)]
        cities = [c for c in cities if len(c) >= 4]
        if len(cities) < 5:
            continue
        values = []
        for _ in range(reps):
            halves = []
            for c in cities:
                order = rng.permutation(len(c))
                halves.append((np.median(np.concatenate([c[i] for i in order[:len(c) // 2]])),
                               np.median(np.concatenate([c[i] for i in order[len(c) // 2:]]))))
            r = stats.spearmanr(*np.array(halves).T).statistic
            values.append(2 * r / (1 + r) if r > -1 else np.nan)
        full = float(np.nanmean(values))
        clips_per_city = float(np.mean([len(c) for c in cities]))
        needed = (clips_per_city * TARGET_RELIABILITY * (1 - full) / (full * (1 - TARGET_RELIABILITY))
                  if full > 0 else None)
        rows.append({"set": s, "cities": len(cities), "clips_per_city": clips_per_city, "reliability": full,
                     "reliability_low": float(np.nanpercentile(values, 2.5)),
                     "reliability_high": float(np.nanpercentile(values, 97.5)),
                     "ceiling_of_correlation": float(np.sqrt(full)) if full > 0 else 0.0,
                     f"clips_per_city_for_{TARGET_RELIABILITY}": needed})
    return pl.DataFrame(rows)


def ecdf_figure(clips: pl.DataFrame, crowd: pl.DataFrame) -> go.Figure:
    fig = go.Figure()
    for s, (legend, colour) in SETS.items():
        speeds = np.sort(np.concatenate([np.array(v) for v in clips.filter(pl.col("set") == s)["speeds"].to_list()]))
        if len(speeds) == 0:
            continue
        fig.add_trace(go.Scatter(x=speeds, y=np.arange(1, len(speeds) + 1) / len(speeds), mode="lines",
                                 name=f"{legend} ({len(speeds):,} crossings)", line=dict(color=colour, width=2),
                                 hovertemplate=f"{legend}<br>%{{x:.2f}} m/s: %{{y:.0%}}<extra></extra>"))
    # CROWD's table holds more cities than were generated: the line is the median over the generated cities only.
    generated = clips["city"].unique().implode()
    reference = crowd.filter((pl.col("n") >= MIN_TRACKS) & pl.col("locality").is_in(generated))["median"].median()
    fig.add_vline(x=reference, line=dict(color=CROWD[1], width=2, dash="dash"))
    fig.add_annotation(x=reference, y=0.02, text=f"CROWD: median of city medians ({reference:.2f})", showarrow=False,
                       xanchor="left", xshift=4, font=dict(color=CROWD[1]))
    fig.update_layout(xaxis_title="Crossing speed (m/s)", yaxis_title="Share of crossings at or below",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0))
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    Crossings._layout(fig).update_layout(margin=dict(l=20, r=20, t=40, b=60))
    io.save_plotly_figure(fig, "ecdf_speed_sets", width=700, height=500)
    return fig


def paired_figure(clips: pl.DataFrame, veo_real: pl.DataFrame = None) -> go.Figure:
    """Clip median speed minus that of the real continuation of the same reference frame: MiniMax H3 and, with the
    real continuations of the Veo frames, Veo 3.1 Fast (as shares of each model's pairs, as their numbers differ)."""
    both = clips if veo_real is None else pl.concat([clips, veo_real], how="diagonal_relaxed")
    with_speed = both.filter(pl.col("speeds").list.len() > 0)
    models = [("minimax_h3", "real_minimax")] + ([("veo3", "real_veo3")] if veo_real is not None else [])
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color="#9b9a96", width=1, dash="dot"))
    for model, reference in models:
        pairs = (with_speed.filter(pl.col("set") == model).select("video", "median_speed")
                 .join(with_speed.filter(pl.col("set") == reference)
                       .select("video", pl.col("median_speed").alias("real")), on="video"))
        difference = (pairs["median_speed"] - pairs["real"]).to_numpy()
        legend, colour = SETS[model]
        median = float(np.median(difference))
        fig.add_trace(go.Histogram(x=difference, xbins=dict(start=-1.0, end=1.0, size=0.1), histnorm="percent",
                                   marker=dict(color=colour, line=dict(color="white", width=1)), opacity=0.75,
                                   name=f"{legend}: {len(difference)} pairs, median {median:+.2f} m/s (dashed)",
                                   hovertemplate=f"{legend}<br>%{{x}} m/s: %{{y:.0f}}% of pairs<extra></extra>"))
        fig.add_vline(x=median, line=dict(color=colour, width=2, dash="dash"))
    fig.update_layout(xaxis_title="Clip median speed, generated minus real (m/s)", yaxis_title="Share of clip pairs (%)",
                      barmode="overlay", bargap=0, showlegend=True)
    Crossings._layout(fig).update_layout(margin=dict(l=20, r=20, t=20, b=20),
                                         legend=dict(orientation="v", x=0, y=-0.18, yanchor="top"))
    io.save_plotly_figure(fig, "hist_speed_paired_difference", width=700, height=500)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=[f"{s}=results/{s}" for s in SETS],
                        help="SET=OUTPUT_FOLDER of analysis.py, SET one of " + ", ".join(SETS))
    parser.add_argument("--crowd", default=os.path.join(common.root_dir, "crowd", "crowd_crossing_speed_by_city.csv"))
    parser.add_argument("--generated", default=os.path.join(common.root_dir, "videos", "generated_videos.csv"))
    parser.add_argument("--footage", default=os.path.join(common.root_dir, "crowd", "city_footage.csv"),
                        help="CROWD's footage per city (city_footage.py)")
    parser.add_argument("--appearance", default=os.path.join(common.root_dir, "results", "appearance", "frames.csv"),
                        help="CLIP scores per frame (appearance_analysis.py)")
    parser.add_argument("--scaled", help="output folder of the real continuations scaled to 864x480 (robustness check: "
                                         "is the speed difference a matter of resolution?)")
    parser.add_argument("--veo-real", help="output folder of the real continuations of the Veo 3.1 Fast reference "
                                           "frames (real_veo3)")
    parser.add_argument("--pdf-dir", help="also write the figures as PDF to this folder (e.g. the paper's figures)")
    parser.add_argument("--readme", action="store_true", help="also export the figures to readme/")
    args = parser.parse_args()

    cities = folder_cities(args.generated)
    runs = [read_run(*run.split("=", 1), cities) for run in args.runs]
    clips = clip_table(pl.concat([v for v, _ in runs]), pl.concat([c for _, c in runs], how="diagonal_relaxed"))
    crowd = (pl.read_csv(args.crowd, infer_schema_length=None)
             .select("locality", "country", pl.col("median_crossing_speed_mps").cast(pl.Float64).alias("median"),
                     pl.col("reliable_metric_speed_tracks").cast(pl.Int64).alias("n")))

    output = common.get_output_dir()
    rows = usability_tests(clips) + speed_tests(clips, crowd) + initiation_tests(clips)
    if os.path.isfile(args.footage):
        rows += footage_tests(clips, crowd, pl.read_csv(args.footage))
    rows += shape_tests(clips)
    if os.path.isfile(args.appearance):
        rows += appearance_tests(clips, pl.read_csv(args.appearance))
    if args.scaled:
        scaled = read_run("real_minimax_480", args.scaled, cities)
        both = pl.concat([clip_table(*scaled), clips], how="diagonal_relaxed").filter(pl.col("speeds").list.len() > 0)
        rows += paired_speed(both, "real_minimax_480", "real_minimax", "real continuation at 864x480 minus at 1280x720")
        rows += paired_speed(both, "minimax_h3", "real_minimax_480", "MiniMax H3 minus real continuation at 864x480")
    veo_real = clip_table(*read_run("real_veo3", args.veo_real, cities)) if args.veo_real else None
    if veo_real is not None:
        rows += veo_pair_tests(clips, veo_real)
    tests = pl.DataFrame(rows, strict=False)
    tests.write_csv(os.path.join(output, "generated_statistics.csv"))
    split = reliability(clips)
    split.write_csv(os.path.join(output, "generated_reliability.csv"))
    with pl.Config(tbl_rows=60, tbl_cols=20, fmt_str_lengths=90, tbl_width_chars=250):
        common.logger.info(f"Tests:\n{tests}")
        common.logger.info(f"Split-half reliability of the city medians:\n{split}")

    figures = {"ecdf_speed_sets": ecdf_figure(clips, crowd), "hist_speed_paired_difference": paired_figure(clips, veo_real)}
    for name, fig in figures.items():
        if args.pdf_dir:
            fig.write_image(os.path.join(args.pdf_dir, name + ".pdf"), width=700, height=500)
        if args.readme:
            readme_figures.save(fig, name, width=700, height=500)


if __name__ == "__main__":
    main()
