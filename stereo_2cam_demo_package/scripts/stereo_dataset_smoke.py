"""
Run the stereo research pipeline on pairs captured by dual_ip_camera_tkinter.py.

Examples:
    python scripts/stereo_dataset_smoke.py --summary
    python scripts/stereo_dataset_smoke.py --latest --dry-run
    python scripts/stereo_dataset_smoke.py --latest --backend sgbm --with-face
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA = ROOT / "tmp" / "dual_ip_camera_dataset" / "metadata.jsonl"
DEFAULT_OUT = ROOT / "logs" / "stereo_trials" / "tkinter_dataset_smoke"
PIPELINE = ROOT / "research" / "stereo_matching" / "31_deep_stereo_pipeline.py"
CENTER_CROP_FRACTIONS = (0.18, 0.06, 0.82, 0.96)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return ROOT / path


def load_rows(metadata_path: Path) -> list[dict[str, Any]]:
    if not metadata_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(metadata_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            print(f"skip invalid json line {line_no}: {exc}", file=sys.stderr)
            continue
        row["_line_no"] = line_no
        rows.append(row)
    return rows


def print_summary(rows: list[dict[str, Any]]) -> None:
    print(f"pairs: {len(rows)}")
    by_label = Counter(row.get("label", "unknown") for row in rows)
    by_dt = Counter("dt_ok" if row.get("dt_ok") else "dt_bad" for row in rows)
    print(f"labels: {dict(sorted(by_label.items()))}")
    print(f"dt: {dict(sorted(by_dt.items()))}")
    if rows:
        latest = rows[-1]
        print(
            "latest: "
            f"id={latest.get('id')} label={latest.get('label')} "
            f"dt_ms={latest.get('dt_ms')} dt_ok={latest.get('dt_ok')}"
        )


def selected_rows(args: argparse.Namespace, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = list(rows)
    if args.label:
        selected = [row for row in selected if row.get("label") == args.label]
    if not args.include_bad_dt:
        selected = [row for row in selected if row.get("dt_ok") is True]
    selected = [
        row for row in selected
        if resolve_path(row.get("left", "")).exists() and resolve_path(row.get("right", "")).exists()
    ]
    if args.latest:
        selected = list(reversed(selected))
    return selected[: max(1, args.limit)]


def baseline_mm(args: argparse.Namespace, row: dict[str, Any]) -> float:
    if args.baseline_mm is not None:
        return args.baseline_mm
    try:
        return float(row.get("baseline_mm") or 100.0)
    except (TypeError, ValueError):
        return 100.0


def center_crop_roi_from_row(row: dict[str, Any]) -> str | None:
    try:
        shape = row.get("left_shape") or []
        h = int(shape[0])
        w = int(shape[1])
    except (TypeError, ValueError, IndexError):
        return None
    if h <= 0 or w <= 0:
        return None
    fx0, fy0, fx1, fy1 = CENTER_CROP_FRACTIONS
    x0 = max(0, min(w - 1, int(w * fx0)))
    y0 = max(0, min(h - 1, int(h * fy0)))
    x1 = max(x0 + 1, min(w, int(w * fx1)))
    y1 = max(y0 + 1, min(h, int(h * fy1)))
    return f"{x0},{y0},{x1},{y1}"


def command_for_row(args: argparse.Namespace, row: dict[str, Any]) -> tuple[list[str], Path]:
    sample_id = row.get("id", f"line_{row.get('_line_no', 'unknown')}")
    label = row.get("label", "unknown")
    backend_dir = args.backend
    if args.backend == "sgbm":
        if args.with_face:
            backend_dir = "sgbm_face_roi"
        elif args.center_crop:
            backend_dir = "sgbm_center_crop"
        elif args.roi:
            backend_dir = "sgbm_roi"
    out_dir = resolve_path(args.out) / label / str(sample_id) / backend_dir
    cmd = [
        sys.executable,
        str(PIPELINE),
        "--left",
        str(resolve_path(row["left"])),
        "--right",
        str(resolve_path(row["right"])),
        "--backend",
        args.backend,
        "--baseline-mm",
        str(baseline_mm(args, row)),
        "--out",
        str(out_dir),
    ]
    if args.with_face:
        cmd.extend(["--face-roi", "--face-mask"])
    if args.rectify_landmarks:
        cmd.append("--rectify-landmarks")
    roi = args.roi
    if args.center_crop:
        roi = center_crop_roi_from_row(row)
        if roi is None:
            raise SystemExit("Cannot derive --center-crop ROI because metadata has no valid left_shape")
    if roi and not args.with_face:
        cmd.extend(["--roi", roi])
    work_scale = args.work_scale
    if work_scale is None and args.sgbm_width is not None:
        try:
            left_width = float((row.get("left_shape") or [0, 0, 0])[1])
            if left_width > 0:
                work_scale = max(0.01, float(args.sgbm_width) / left_width)
        except (TypeError, ValueError, IndexError):
            work_scale = None
    if work_scale is not None:
        cmd.extend(["--work-scale", str(work_scale)])
    if args.backend == "sgbm":
        cmd.extend(["--max-disp", str(args.max_disp), "--block-size", str(args.block_size)])
    else:
        if not args.model:
            raise SystemExit("--backend onnx requires --model")
        cmd.extend([
            "--model",
            str(resolve_path(args.model)),
            "--model-width",
            str(args.model_width),
            "--model-height",
            str(args.model_height),
            "--onnx-layout",
            args.onnx_layout,
            "--input-scale",
            args.input_scale,
            "--disparity-postprocess",
            args.disparity_postprocess,
        ])
    return cmd, out_dir


def run_rows(args: argparse.Namespace, rows: list[dict[str, Any]]) -> int:
    if not rows:
        print("No matching rows. Capture pairs in Tkinter first or use --include-bad-dt.", file=sys.stderr)
        return 2

    exit_code = 0
    for row in rows:
        cmd, out_dir = command_for_row(args, row)
        print(f"\ncase id={row.get('id')} label={row.get('label')} dt_ms={row.get('dt_ms')}")
        print(" ".join(f'"{part}"' if " " in part else part for part in cmd))
        if args.dry_run:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), text=True)
        if proc.returncode != 0:
            exit_code = proc.returncode
            print(f"failed: {row.get('id')} returncode={proc.returncode}", file=sys.stderr)
            if args.stop_on_fail:
                break
            continue
        report = out_dir / "report.json"
        preview = out_dir / "preview.png"
        print(f"saved report: {report}")
        print(f"saved preview: {preview}")
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description="Run stereo smoke tests on Tkinter-captured pairs")
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--label", default=None)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--latest", dest="latest", action="store_true", default=True)
    parser.add_argument("--oldest", dest="latest", action="store_false")
    parser.add_argument("--include-bad-dt", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-fail", action="store_true")

    parser.add_argument("--backend", choices=["sgbm", "onnx"], default="sgbm")
    parser.add_argument("--with-face", action="store_true")
    parser.add_argument("--center-crop", action="store_true", help="derive --roi from saved image center crop")
    parser.add_argument("--roi", default=None, help="manual x0,y0,x1,y1 ROI passed to the stereo pipeline")
    parser.add_argument("--rectify-landmarks", action="store_true", help="pass --rectify-landmarks to the stereo pipeline")
    parser.add_argument("--work-scale", type=float, default=None)
    parser.add_argument("--baseline-mm", type=float, default=None)
    parser.add_argument("--max-disp", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--sgbm-width", type=int, default=None, help="derive --work-scale from saved left image width")

    parser.add_argument("--model", default=None)
    parser.add_argument("--model-width", type=int, default=320)
    parser.add_argument("--model-height", type=int, default=240)
    parser.add_argument("--onnx-layout", default="two-input")
    parser.add_argument("--input-scale", default="unit")
    parser.add_argument("--disparity-postprocess", default="none")
    args = parser.parse_args()

    metadata_path = resolve_path(args.metadata)
    rows = load_rows(metadata_path)
    if args.summary:
        print(f"metadata: {metadata_path}")
        print_summary(rows)
        return 0
    selected = selected_rows(args, rows)
    return run_rows(args, selected)


if __name__ == "__main__":
    raise SystemExit(main())

