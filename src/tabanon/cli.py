from __future__ import annotations

import argparse
import json
import sys

import pandas as pd


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tabanon", description="Share a table, measure what it gives away.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch the UCI Adult file and verify its checksum")
    r = sub.add_parser("run", help="build releases and measure them (MST needs the 'synth' extra)")
    r.add_argument("--release", action="append", help="one release name; repeat for several (default: all)")
    r.add_argument("--force", action="store_true", help="recompute even if a result file exists")
    sub.add_parser("report", help="aggregate results/releases/*.json into metrics.json and summary.csv")
    sub.add_parser("plot", help="draw assets/anonymization_overview.png")
    c = sub.add_parser("check", help="re-identification risk report for a CSV")
    c.add_argument("csv")
    c.add_argument("--qi", required=True, help="comma-separated quasi-identifier columns")
    c.add_argument("--k", type=int, default=5)
    c.add_argument("--json", action="store_true")
    c.add_argument("--no-header", action="store_true", help="the CSV has no header row; columns are named 0, 1, ...")
    args = p.parse_args(argv)

    if args.cmd == "download":
        from .data import fetch

        print(fetch())
    elif args.cmd == "run":
        from . import bench

        for name in args.release or bench.releases():
            rec = bench.run_one(name, force=args.force)
            print(name, json.dumps({"utility_auc": rec["utility"]["auc"], "attack_auc": rec["membership_attack"]["auc"]}))
    elif args.cmd == "report":
        from . import bench

        for row in bench.summarise()["rows"]:
            print(json.dumps(row))
    elif args.cmd == "plot":
        from .plotting import plot

        print(plot())
    elif args.cmd == "check":
        from .check import format_report, risk_report

        df = pd.read_csv(args.csv, header=None if args.no_header else "infer", skipinitialspace=True)
        df.columns = [str(c) for c in df.columns]
        rep = risk_report(df, [q.strip() for q in args.qi.split(",")], k=args.k)
        print(json.dumps(rep, indent=2) if args.json else format_report(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
