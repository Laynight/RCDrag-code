"""Original RCDrag research UI with geometric or split-rectangle point editing."""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parent
ROOT = EXAMPLE_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXAMPLE_DIR))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=os.getenv("RCDRAG_DATASET_ROOT"))
    parser.add_argument("--models-dir", default=os.getenv("RCDRAG_MODELS_DIR", str(ROOT / "models")))
    parser.add_argument("--output-dir", default=os.getenv("RCDRAG_OUTPUT_DIR", str(ROOT / "outputs" / "point_drag")))
    parser.add_argument("--device", default=os.getenv("RCDRAG_DEVICE", "auto"))
    parser.add_argument("--no-cpu-offload", action="store_true")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--demo", choices=["lion", "light", "boy"], help="Browse this bundled sample directory.")
    parser.add_argument("--model-id", help="Initial Kontext model source; still editable in the original UI.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.model_id:
        os.environ["RCDRAG_KONTEXT_MODEL"] = args.model_id
    from rcdrag.app import create_demo
    dataset_root = args.dataset_root or (str(ROOT / "demo" / args.demo) if args.demo else None)
    demo = create_demo(mode="research", dataset_root=dataset_root, models_root=args.models_dir,
                       output_root=args.output_dir, device=args.device, cpu_offload=not args.no_cpu_offload)
    kwargs = dict(server_name=args.server_name, server_port=args.server_port, share=args.share)
    head = getattr(demo, "_rcdrag_head", None)
    if head is not None:
        kwargs["head"] = head
    demo.queue().launch(**kwargs)


if __name__ == "__main__":
    main()
