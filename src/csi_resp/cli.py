"""Command-line interface: python -m csi_resp <command>"""

import argparse

from . import config as c


def main():
    parser = argparse.ArgumentParser(prog="csi_resp", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def with_data(name, text):
        p = sub.add_parser(name, help=text)
        p.add_argument("--data-dir", default=str(c.RAW_DIR), help="folder of raw recordings")

    with_data("build", "extract window features from raw recordings")
    with_data("evaluate", "run the evaluation and write results/metrics.json")
    sub.add_parser("train", help="fit the final model on all recordings")
    with_data("figures", "draw the README figures")
    with_data("all", "build, evaluate, train, figures")

    p = sub.add_parser("replay", help="run the real-time monitor on a saved recording")
    p.add_argument("path", nargs="?", default=str(c.SAMPLE_FILE))
    p.add_argument("--speed", type=float, default=0.0, help="1 = real time, 0 = no delay")

    p = sub.add_parser("live", help="run the monitor on an ESP32 receiver")
    p.add_argument("--port", required=True)
    p.add_argument("--baud", type=int, default=115200)

    p = sub.add_parser("record", help="capture a labelled recording from an ESP32 receiver")
    p.add_argument("--port", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seconds", type=float, required=True)
    p.add_argument("--baud", type=int, default=115200)

    args = parser.parse_args()
    # Imports stay local so `--help` and replay start quickly.
    if args.command in ("build", "all"):
        from .dataset import build_tables
        build_tables(args.data_dir)
    if args.command in ("evaluate", "all"):
        from .evaluate import run
        run(args.data_dir)
    if args.command in ("train", "all"):
        from .train import run
        run()
    if args.command in ("figures", "all"):
        from .figures import run
        run(args.data_dir)
    if args.command == "replay":
        from .realtime import replay
        replay(args.path, speed=args.speed)
    if args.command == "live":
        from .realtime import live
        live(args.port, args.baud)
    if args.command == "record":
        from .realtime import record
        record(args.port, args.out, args.seconds, args.baud)
