#!/usr/bin/env python
"""Export TensorBoard scalar logs to JSON and plot training curves.

Usage examples:
  python export_tb.py --logdir results/MPE/simple_spread/maddpg/run1/logs --out out.json --plot plots.png
  python export_tb.py --logdir runs/experiment --tags "agent0/individual_rewards,agent1/individual_rewards" --plot-dir plots/

This script uses TensorBoard's EventAccumulator to read event files.
"""
import os
import argparse
import json
import glob

try:
    from tensorboard.backend.event_processing import event_accumulator
except Exception as e:
    raise RuntimeError(
        "tensorboard is required to run this script (pip install tensorboard). "
        f"Import error: {e}"
    )

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def collect_scalars_from_logdir(logdir, tags=None):
    # find event files under logdir (recursively)
    files = []
    for root, _, _ in os.walk(logdir):
        files.extend(glob.glob(os.path.join(root, "events.*")))
    if len(files) == 0:
        raise FileNotFoundError(f"No TensorBoard event files found under {logdir}")

    ea = event_accumulator.EventAccumulator(logdir)
    # load all tags (this will scan files inside logdir)
    ea.Reload()

    all_scalars = {}
    available_tags = ea.Tags().get("scalars", [])
    if tags is None:
        tags = available_tags
    else:
        tags = [t for t in tags if t in available_tags]

    for tag in tags:
        events = ea.Scalars(tag)
        # convert to simple list
        all_scalars[tag] = [
            {"step": e.step, "wall_time": e.wall_time, "value": e.value} for e in events
        ]

    return all_scalars


def save_json(data, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def plot_scalars(scalars_dict, out_path_or_dir, show_legend=True):
    # out_path_or_dir can be a file (single image) or a directory
    if os.path.isdir(out_path_or_dir) or out_path_or_dir.endswith(os.sep):
        out_dir = out_path_or_dir
        os.makedirs(out_dir, exist_ok=True)
        # plot each tag into separate file
        for tag, series in scalars_dict.items():
            steps = [p["step"] for p in series]
            vals = [p["value"] for p in series]
            plt.figure()
            plt.plot(steps, vals)
            plt.xlabel("step")
            plt.ylabel(tag)
            if show_legend:
                plt.title(tag)
            fn = os.path.join(out_dir, f"{sanitize_filename(tag)}.png")
            plt.savefig(fn)
            plt.close()
    else:
        # single figure with all tags
        plt.figure(figsize=(10, 6))
        for tag, series in scalars_dict.items():
            steps = [p["step"] for p in series]
            vals = [p["value"] for p in series]
            plt.plot(steps, vals, label=tag)
        plt.xlabel("step")
        plt.ylabel("value")
        if show_legend:
            plt.legend()
        plt.tight_layout()
        plt.savefig(out_path_or_dir)
        plt.close()


def sanitize_filename(s: str) -> str:
    return s.replace("/", "_").replace(" ", "_")


def main():
    parser = argparse.ArgumentParser(description="Export TensorBoard scalars to JSON and plot")
    parser.add_argument("--logdir", required=True, help="TensorBoard log directory (contains events.* files)")
    parser.add_argument("--out", required=False, help="Output JSON file path (if omitted, write to tb_scalars.json in logdir)")
    parser.add_argument("--tags", required=False, help="Comma-separated scalar tags to export (default: all)")
    parser.add_argument("--plot", required=False, help="Path to save plot image or directory for per-tag PNGs")
    args = parser.parse_args()

    tags = None
    if args.tags:
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]

    scalars = collect_scalars_from_logdir(args.logdir, tags=tags)

    out_json = args.out or os.path.join(args.logdir, "tb_scalars.json")
    save_json(scalars, out_json)
    print(f"Wrote JSON -> {out_json}")

    if args.plot:
        plot_scalars(scalars, args.plot)
        print(f"Saved plots -> {args.plot}")


if __name__ == "__main__":
    main()
