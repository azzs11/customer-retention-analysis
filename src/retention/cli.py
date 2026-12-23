"""Command-line entry point: ``uv run retention --help``."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from retention import __version__, paths
from retention.config import DEFAULT_CONFIG_PATH, ConfigError, load_config, load_data_config

app = typer.Typer(
    name="retention",
    help="Leakage-audited customer-retention study.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def config(
    path: Annotated[
        Path, typer.Option("--path", "-p", help="Config file to validate and print.")
    ] = DEFAULT_CONFIG_PATH,
) -> None:
    """Validate a study config file and print the resolved values."""
    try:
        cfg = load_config(path)
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"horizon_days = {cfg.horizon_days}")
    typer.echo(f"seed         = {cfg.seed}")


@app.command()
def fetch(
    from_file: Annotated[
        Path | None,
        typer.Option("--from-file", help="Use a manually downloaded zip instead of the network."),
    ] = None,
) -> None:
    """Download Online Retail II, verify its checksum and write raw Parquet."""
    from retention.data.fetch import ChecksumError
    from retention.data.fetch import fetch as run_fetch

    try:
        digest = run_fetch(load_data_config(), paths.RAW_ZIP, paths.RAW_PARQUET, from_file)
    except (ChecksumError, ConfigError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"verified sha256 {digest}")
    typer.echo(f"wrote {paths.RAW_PARQUET}")


@app.command()
def clean() -> None:
    """Clean raw Parquet into the transaction table and write a cleaning report."""
    import polars as pl

    from retention.audit.autopsy import provenance
    from retention.data.clean import clean as run_clean

    if not paths.RAW_PARQUET.exists():
        typer.echo(f"error: {paths.RAW_PARQUET} not found; run `retention fetch` first", err=True)
        raise typer.Exit(code=1)
    data_cfg = load_data_config()
    table, report = run_clean(pl.read_parquet(paths.RAW_PARQUET), data_cfg)
    paths.CLEAN_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(paths.CLEAN_PARQUET)
    payload = {
        **report.to_dict(),
        "provenance": provenance(load_config().seed, data_cfg.sha256),
    }
    paths.CLEAN_REPORT.parent.mkdir(parents=True, exist_ok=True)
    paths.CLEAN_REPORT.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for s in report.steps:
        typer.echo(f"{s['step']:<24} -{s['removed']:>8,}  -> {s['rows_after']:>9,}")
    typer.echo(f"cancellations: {report.cancellations}")
    typer.echo(f"wrote {paths.CLEAN_PARQUET} ({report.rows_out:,} rows)")
    typer.echo(f"wrote {paths.CLEAN_REPORT}")


@app.command()
def features(
    cutoff: Annotated[
        datetime, typer.Option("--cutoff", formats=["%Y-%m-%d"], help="Exclusive cutoff date.")
    ],
) -> None:
    """Build point-in-time features as of CUTOFF."""
    import polars as pl

    from retention.features.build import build

    if not paths.CLEAN_PARQUET.exists():
        typer.echo(f"error: {paths.CLEAN_PARQUET} not found; run `retention clean` first", err=True)
        raise typer.Exit(code=1)
    table = build(pl.read_parquet(paths.CLEAN_PARQUET), cutoff)
    out = paths.FEATURES_DIR / f"features_{cutoff:%Y-%m-%d}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out)
    typer.echo(f"wrote {out} ({table.height:,} customers, {table.width - 1} features)")


@app.command()
def audit() -> None:
    """Run Case 001: audit the original and honest pipelines, write results/autopsy.json."""
    import polars as pl

    from retention.audit.autopsy import run_autopsy
    from retention.config import load_audit_config

    for needed, cmd in ((paths.RAW_PARQUET, "fetch"), (paths.CLEAN_PARQUET, "clean")):
        if not needed.exists():
            typer.echo(f"error: {needed} not found; run `retention {cmd}` first", err=True)
            raise typer.Exit(code=1)
    data_cfg = load_data_config()
    result = run_autopsy(
        pl.read_parquet(paths.RAW_PARQUET),
        pl.read_parquet(paths.CLEAN_PARQUET),
        load_config(),
        load_audit_config(),
        data_cfg.sha256,
    )
    typer.echo(result.legacy.to_text())
    typer.echo("")
    typer.echo(result.honest.to_text())
    payload = {
        **result.scores,
        "audit": {"legacy": result.legacy.to_dict(), "honest": result.honest.to_dict()},
    }
    paths.AUTOPSY_JSON.parent.mkdir(parents=True, exist_ok=True)
    paths.AUTOPSY_JSON.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    typer.echo(f"\nwrote {paths.AUTOPSY_JSON}")
    if not result.honest.passed:
        typer.echo("error: the honest pipeline failed the audit", err=True)
        raise typer.Exit(code=2)


@app.command()
def bench() -> None:
    """Run RetentionBench across all cutoffs and write results/bench.json."""
    import polars as pl

    from retention.config import load_audit_config, load_bench_config
    from retention.eval.bench import BenchStoppedError, run_bench

    if not paths.CLEAN_PARQUET.exists():
        typer.echo(f"error: {paths.CLEAN_PARQUET} not found; run `retention clean` first", err=True)
        raise typer.Exit(code=1)
    try:
        result = run_bench(
            pl.read_parquet(paths.CLEAN_PARQUET),
            load_config(),
            load_bench_config(),
            load_audit_config(),
            load_data_config().sha256,
        )
    except BenchStoppedError as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    for fold in result["folds"]:
        typer.echo(
            f"\n{fold['cutoff']}  customers={fold['customers']:,}  churn={fold['churn_rate']:.1%}"
        )
        for name, s in fold["scores"].items():
            typer.echo(
                f"  {name:<14} capture@10={s['capture@10']:.3f} capture@20={s['capture@20']:.3f} "
                f"auc={s['roc_auc']:.3f} brier={s['brier']:.3f} ece={s['ece']:.3f}"
            )
    typer.echo(f"\n{result['summary']['verdict']['statement']}")
    paths.BENCH_JSON.parent.mkdir(parents=True, exist_ok=True)
    paths.BENCH_JSON.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    typer.echo(f"wrote {paths.BENCH_JSON}")


@app.command()
def segments() -> None:
    """Segment customers (log-RFM, stable k) and write results/segments.json."""
    import polars as pl

    from retention.audit.autopsy import provenance
    from retention.config import load_segment_config
    from retention.segments import segment

    if not paths.CLEAN_PARQUET.exists():
        typer.echo(f"error: {paths.CLEAN_PARQUET} not found; run `retention clean` first", err=True)
        raise typer.Exit(code=1)
    study = load_config()
    result = segment(
        pl.read_parquet(paths.CLEAN_PARQUET), load_segment_config(), study.horizon_days, study.seed
    )
    result["provenance"] = provenance(study.seed, load_data_config().sha256)
    for row in result["selection"]:
        typer.echo(
            f"k={row['k']}  silhouette={row['silhouette']:.3f}  ARI={row['ari_mean']:.3f} "
            f"(min {row['ari_min']:.3f})  smallest={row['smallest_segment']}"
        )
    typer.echo(f"\nchosen k={result['k']} (stable={result['stable']})")
    for s in result["segments"]:
        typer.echo(
            f"  {s['name']:<32} n={s['customers']:>5}  R={s['median_recency_days']:>5.0f}d "
            f"F={s['median_frequency']:>4.0f}  M=£{s['median_net_revenue']:>8,.0f}  "
            f"revenue={s['revenue_share']:.1%}  churn next 90d={s['churn_rate_next_90d']:.1%}"
        )
    o = result["original_method"]
    typer.echo(
        f"\noriginal method: ARI={o['ari_mean']:.3f} (min {o['ari_min']:.3f}),"
        f" sizes {o['segment_sizes']}"
    )
    paths.SEGMENTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    paths.SEGMENTS_JSON.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    typer.echo(f"wrote {paths.SEGMENTS_JSON}")


@app.command()
def decide() -> None:
    """Evaluate the contact policy, save the model, and score + explain the live customer base."""
    import polars as pl

    from retention.config import load_bench_config, load_decision_config
    from retention.decide.engine import run_decision

    if not paths.CLEAN_PARQUET.exists():
        typer.echo(f"error: {paths.CLEAN_PARQUET} not found; run `retention clean` first", err=True)
        raise typer.Exit(code=1)
    study, bench_cfg, cfg = load_config(), load_bench_config(), load_decision_config()
    results, live = run_decision(
        pl.read_parquet(paths.CLEAN_PARQUET),
        cfg,
        bench_cfg.train_start,
        bench_cfg.train_step_days,
        study.horizon_days,
        study.seed,
        load_data_config().sha256,
        paths.MODEL_DIR,
    )
    ev = results["evaluation"]
    typer.echo(f"evaluation at {ev['cutoff']}: {ev['model_metrics']}")
    typer.echo(
        f"{'budget':>6} {'save':>5} {'plan n':>7} {'plan £':>10} {'top-k £':>10}"
        f" {'top-k active £':>15}"
    )
    for r in ev["grid"]:
        typer.echo(
            f"{r['budget']:>6.0%} {r['save_rate']:>5.0%} {r['plan_contacts']:>7} "
            f"{r['plan_net_value']:>10,.0f} {r['top_k_net_value']:>10,.0f} "
            f"{r['top_k_active_net_value']:>15,.0f}"
        )
    wins = ev["plan_beats_top_k"]
    typer.echo(
        f"plan >= both naive policies in {wins['wins_or_ties']}/{wins['cells']} cells;"
        f" losses: {wins['losses']}"
    )
    paths.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    live.write_parquet(paths.LIVE_SCORES)
    paths.DECISION_JSON.parent.mkdir(parents=True, exist_ok=True)
    paths.DECISION_JSON.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    typer.echo(f"live: {live.height:,} customers scored -> {paths.LIVE_SCORES}")
    typer.echo(f"wrote {paths.DECISION_JSON} and model files in {paths.MODEL_DIR}")


@app.command()
def leakbench() -> None:
    """Plant leaks of known type and strength; measure what the Auditor catches."""
    import polars as pl

    from retention.bench.leakage.run import run_leakage_bench, to_markdown
    from retention.config import load_audit_config, load_bench_config, load_leakage_config

    if not paths.CLEAN_PARQUET.exists():
        typer.echo(f"error: {paths.CLEAN_PARQUET} not found; run `retention clean` first", err=True)
        raise typer.Exit(code=1)
    result = run_leakage_bench(
        pl.read_parquet(paths.CLEAN_PARQUET),
        load_config(),
        load_audit_config(),
        load_bench_config().too_good_auc,
        load_leakage_config(),
        load_data_config().sha256,
        progress=typer.echo,
    )
    paths.LEAKAGE_BENCH_JSON.parent.mkdir(parents=True, exist_ok=True)
    paths.LEAKAGE_BENCH_JSON.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    paths.LEAKAGE_BENCH_MD.write_text(to_markdown(result), encoding="utf-8")
    typer.echo(f"wrote {paths.LEAKAGE_BENCH_JSON} and {paths.LEAKAGE_BENCH_MD}")


@app.command()
def compare(
    published: Annotated[Path, typer.Argument(help="Folder with the published results.")],
    rerun: Annotated[Path, typer.Argument(help="Folder with the results of a rerun.")],
    exact: Annotated[
        bool, typer.Option("--exact", help="Allow no difference at all (same machine).")
    ] = False,
) -> None:
    """Compare a rerun with published results; fail if any number moved beyond the tolerance."""
    from retention.config import load_tolerance
    from retention.reproduce import Tolerance, compare_folders

    tolerance = Tolerance(relative=0.0, absolute=0.0) if exact else load_tolerance()
    try:
        report = compare_folders(published, rerun, tolerance)
    except FileNotFoundError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    for name, differences in report.items():
        typer.echo(f"{name:<24} {f'{len(differences)} differ' if differences else 'reproduced'}")
        for d in differences:
            typer.echo(f"  {d.path}: published {d.published!r}, rerun {d.rerun!r}")
    if any(report.values()):
        raise typer.Exit(code=2)
