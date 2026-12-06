"""
``uspatial`` 명령줄 도구

노트북을 열지 않고도 CSV 하나로 진단 → 추정 → 표 출력까지 수행한다.

    python -m uspatial examples
    python -m uspatial diagnose --data tracts.csv --y log_price --x inc,dist_cbd \\
        --coords lon,lat --knn 6
    python -m uspatial estimate --data tracts.csv --y log_price --x inc,dist_cbd \\
        --coords lon,lat --knn 6 --method SEM --format markdown

좌표는 ``--coords``로 지정한 두 열(경도/위도 또는 투영 X/Y)에서 읽는다. 거리 기반
가중행렬은 좌표 단위를 그대로 쓰므로, 경위도(EPSG:4326)를 쓰면 이웃 수(k)만
의미가 있고 거리 밴드는 도(degree) 단위가 된다 — 이때는 ``--knn``을 권한다.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

import pandas as pd

from uspatial.diagnostics import local_moran, morans_i
from uspatial.models import METHODS, SpatialModel, impacts_decomposition, select_model
from uspatial.reporting import (
    coefficient_table,
    latex_table,
    markdown_table,
    model_comparison_table,
)
from uspatial.weights import build_weights, weights_summary


def _load_points(path: str, coords: Sequence[str]):
    """CSV → (DataFrame, GeoDataFrame|None)."""
    frame = pd.read_csv(path)
    if not coords:
        return frame, None
    if len(coords) != 2:
        raise SystemExit("--coords takes exactly two column names, e.g. lon,lat")
    import geopandas as gpd
    from shapely.geometry import Point

    missing = [c for c in coords if c not in frame.columns]
    if missing:
        raise SystemExit(f"coordinate columns not found: {missing}")
    geometry = [Point(xy) for xy in zip(frame[coords[0]], frame[coords[1]], strict=True)]
    return frame, gpd.GeoDataFrame(frame, geometry=geometry)


def _weights(frame: pd.DataFrame, points, knn: int, method: str):
    source = points if points is not None else frame
    if points is None and method in ("queen", "rook", "knn", "distance", "kernel"):
        raise SystemExit(
            "spatial weights need coordinates: pass --coords lon,lat (points) "
            "or a GeoDataFrame input"
        )
    n = len(source)
    if method == "knn" and knn >= n:
        raise SystemExit(
            f"--knn {knn} is not possible with {n} observations; "
            f"choose k <= {max(n - 1, 1)}"
        )
    return build_weights(source, method=method, k=knn)


def _print_weights(weights) -> None:
    summary = weights_summary(weights)
    print(
        "Weights: n={n} mean_neighbors={mean_neighbors:.2f} "
        "islands={islands:.1%} symmetric={symmetric}".format(
            islands=summary["pct_islands"], **summary
        )
    )


def cmd_examples(_: argparse.Namespace) -> int:
    from uspatial.data import DATASET_INFO

    print("Built-in PySAL example datasets (uspatial.data.load_example):")
    for name, info in DATASET_INFO.items():
        print(f"  {name:<10} {info['description']}")
        print(f"  {'':<10} key variables: {', '.join(info['key_vars'])}")
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    frame, points = _load_points(args.data, args.coords or [])
    weights = _weights(frame, points, args.knn, args.weights)
    _print_weights(weights)

    y = frame[args.y].to_numpy(dtype=float)
    moran = morans_i(y, weights, permutations=args.permutations, seed=args.seed)
    print(f"Moran's I ({args.y}): {moran.interpret()}")

    if args.lisa:
        lisa = local_moran(y, weights, permutations=args.permutations, seed=args.seed)
        print(lisa.summary())
        if args.output:
            frame.assign(lisa_cluster=lisa.cluster_labels, lisa_p=lisa.p_values).to_csv(
                args.output, index=False
            )
            print(f"LISA columns written to {args.output}")

    selection = select_model(frame, args.y, args.x, weights, alpha=args.alpha)
    print()
    print("LM diagnostics:")
    print(selection.diagnostics.to_frame().to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"  {selection.diagnostics.rule}")
    print(f"  Recommended model: {selection.recommendation}")
    return 0


def cmd_estimate(args: argparse.Namespace) -> int:
    frame, points = _load_points(args.data, args.coords or [])
    weights = _weights(frame, points, args.knn, args.weights)
    _print_weights(weights)

    model = SpatialModel(
        df=frame, y=args.y, X=args.x, w=weights, method=args.method
    )
    result = model.fit()
    print()
    print(result.summary())

    if args.method in ("SLM", "SDM") and args.impacts is not None:
        impacts = impacts_decomposition(result, draws=args.impacts, seed=args.seed)
        print()
        print("Direct / indirect / total effects:")
        print(impacts.to_string(float_format=lambda v: f"{v:.4f}"))

    if args.format != "text":
        table = coefficient_table(result)
        if args.format == "markdown":
            print()
            print(markdown_table(table, caption=f"{args.method}: {args.y}"))
        else:
            print()
            print(
                latex_table(
                    table,
                    caption=f"{args.method}: {args.y}",
                    label=f"tab:{args.method.lower()}",
                    notes=[
                        "Note: *** p<0.001, ** p<0.01, * p<0.05, . p<0.1.",
                    ],
                )
            )
    if args.output:
        frame.assign(fitted=result.fitted_values, resid=result.residuals).to_csv(
            args.output, index=False
        )
        print(f"Fitted values and residuals written to {args.output}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    frame, points = _load_points(args.data, args.coords or [])
    weights = _weights(frame, points, args.knn, args.weights)
    _print_weights(weights)

    results = [
        SpatialModel(df=frame, y=args.y, X=args.x, w=weights, method=method).fit()
        for method in args.methods
    ]
    table = model_comparison_table(results)
    print()
    if args.format == "latex":
        print(latex_table(table, caption=f"Model comparison: {args.y}", index_name="Model"))
    elif args.format == "markdown":
        print(markdown_table(table, caption=f"Model comparison: {args.y}", index_name="Model"))
    else:
        print(table.to_string())
    if args.json:
        print(
            json.dumps(
                {
                    result.method: {
                        "aic": result.aic,
                        "bic": result.bic,
                        "r2": result.r2,
                        "pseudo_r2": result.pseudo_r2,
                        "rho": result.rho,
                        "lambda": result.lambda_,
                    }
                    for result in results
                },
                ensure_ascii=False,
                indent=2,
                default=float,
            )
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uspatial", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version="uspatial 0.2.0")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_data_options(target: argparse.ArgumentParser) -> None:
        target.add_argument("--data", required=True, help="CSV with one row per spatial unit")
        target.add_argument("--y", required=True, help="dependent variable column")
        target.add_argument("--x", required=True, help="comma-separated regressor columns")
        target.add_argument("--coords", default=None, help="comma-separated lon,lat columns")
        target.add_argument(
            "--weights",
            default="knn",
            choices=["queen", "rook", "knn", "distance", "kernel"],
            help="spatial weights method (default: knn)",
        )
        target.add_argument("--knn", type=int, default=6, help="neighbours for knn weights")
        target.add_argument("--seed", type=int, default=0)
        target.add_argument("--output", default=None, help="optional CSV to write results to")

    examples = sub.add_parser("examples", help="list built-in example datasets")
    examples.set_defaults(func=cmd_examples)

    diagnose = sub.add_parser("diagnose", help="Moran's I, LISA, LM diagnostics")
    add_data_options(diagnose)
    diagnose.add_argument("--permutations", type=int, default=999)
    diagnose.add_argument("--alpha", type=float, default=0.05)
    diagnose.add_argument("--lisa", action="store_true", help="also compute local Moran")
    diagnose.set_defaults(func=cmd_diagnose)

    estimate = sub.add_parser("estimate", help="estimate one spatial model")
    add_data_options(estimate)
    estimate.add_argument("--method", default="OLS", choices=list(METHODS))
    estimate.add_argument(
        "--impacts",
        type=int,
        default=None,
        help="draw N simulations for impact standard errors (SLM/SDM)",
    )
    estimate.add_argument("--format", default="text", choices=["text", "markdown", "latex"])
    estimate.set_defaults(func=cmd_estimate)

    compare = sub.add_parser("compare", help="estimate several models and compare fit")
    add_data_options(compare)
    compare.add_argument(
        "--methods",
        default="OLS,SLM,SEM",
        help="comma-separated models to estimate (default: OLS,SLM,SEM)",
    )
    compare.add_argument("--format", default="text", choices=["text", "markdown", "latex"])
    compare.add_argument("--json", action="store_true", help="also print fit statistics as JSON")
    compare.set_defaults(func=cmd_compare)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "x", None):
        args.x = [name.strip() for name in args.x.split(",") if name.strip()]
    if getattr(args, "coords", None):
        args.coords = [name.strip() for name in args.coords.split(",") if name.strip()]
    if getattr(args, "methods", None):
        args.methods = [name.strip() for name in args.methods.split(",") if name.strip()]
        unknown = [m for m in args.methods if m not in METHODS]
        if unknown:
            raise SystemExit(f"unknown method(s): {unknown}; choose from {METHODS}")
    try:
        return args.func(args)
    except (ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
