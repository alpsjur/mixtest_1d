#!/usr/bin/env python3
"""Master driver for floating-foundation post-processing and figures.

Individual scripts live in analysis/floating/ and can be run standalone in <2 s
(either reading sweeps/*/summary_metrics.csv or only the few NetCDF runs they plot).

Usage:
    python analysis/floating_foundation_analysis.py [--pilot] [--uniform] [--shear] [--all]
    python analysis/floating_foundation_analysis.py --uniform --plots-only
"""
import argparse
import os
import sys

THIS_DIR = os.path.dirname(__file__)
FLOATING_DIR = os.path.join(THIS_DIR, "floating")
for p in (THIS_DIR, FLOATING_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from extract_metrics import extract_pilot_metrics, extract_uniform_metrics, extract_shear_metrics
from plot_pilot_collapse import plot_pilot_collapse
from plot_uniform_regimes import plot_uniform_regimes
from plot_uniform_efficiency import plot_uniform_efficiency
from plot_metric_reversal import plot_metric_reversal
from plot_vertical_mechanism import plot_vertical_mechanism
from plot_kink_mld import plot_kink_mld
from plot_shear import plot_shear


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Run Sweep 0 (pilot str_a)")
    parser.add_argument("--uniform", action="store_true", help="Run Sweep 1 (uniform flow)")
    parser.add_argument("--shear", action="store_true", help="Run Sweep 2 (sheared flow)")
    parser.add_argument("--all", action="store_true", help="Run all completed sweeps")
    parser.add_argument("--plots-only", action="store_true", help="Skip NetCDF metric extraction and regenerate plots from CSVs")
    args = parser.parse_args()

    run_all = args.all or not (args.pilot or args.uniform or args.shear)
    if args.pilot or run_all:
        if not args.plots_only:
            extract_pilot_metrics()
        plot_pilot_collapse()
    if args.uniform or run_all:
        if not args.plots_only:
            extract_uniform_metrics()
        plot_uniform_regimes()
        plot_uniform_efficiency()
        plot_metric_reversal()
        plot_vertical_mechanism()
        plot_kink_mld()
    if args.shear or run_all:
        if not args.plots_only:
            extract_shear_metrics()
        plot_shear()


if __name__ == "__main__":
    main()
