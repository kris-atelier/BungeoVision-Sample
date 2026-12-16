"""Synthetic-only RGB change analysis. No image ingestion or dependencies."""
import argparse
import json
from pathlib import Path
from statistics import median

SIZE = 24
Box = tuple[int, int, int, int]
RGB = tuple[int, int, int]
Frame = list[RGB]
EVENT_BOUNDS = (8, 8, 16, 16)
ROI = (8, 8, 16, 16)
CONTROL_ROWS = (0, 4, 20, 24)
MIN_CONTROLS_PER_HALF = 16
CASES = ("identical", "global", "local", "combined", "clipped", "occluded", "bad-control")


def inside(x: int, y: int, box: Box) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= x < x1 and y0 <= y < y1


def fixture(name: str) -> tuple[Frame, Frame, set[int]]:
    """Generate two registered grids and explicitly known invalid pixels."""
    before, after, invalid = [], [], set()
    for y in range(SIZE):
        for x in range(SIZE):
            local = inside(x, y, EVENT_BOUNDS)
            patch = ((x // 4 + y // 4) % 2) * 32
            rgb = (72 + patch, 112 + patch, 144 + patch)
            shift = (12, 12, 12) if name in ("global", "combined") else (0, 0, 0)
            if local and name in ("local", "combined"):
                shift = (shift[0] + 20, shift[1], shift[2] - 16)
            if not local and name == "bad-control" and x < SIZE // 2:
                shift = (24, 0, 0)
            candidate = tuple(v + d for v, d in zip(rgb, shift))
            if local and name == "clipped":
                candidate = (255, 255, 255)
            if local and name == "occluded" and x == EVENT_BOUNDS[0]:
                invalid.add(len(before))
                candidate = (32, 32, 32)
            before.append(rgb)
            after.append(candidate)
    return before, after, invalid


def metrics(frame: Frame) -> dict:
    count = len(frame)
    return {
        "mean_rgb": [round(sum(channel) / count, 3) for channel in zip(*frame)],
        "mean_brightness": round(sum(map(sum, frame)) / (3 * count), 3),
        "dark_pixels": sum(sum(pixel) / 3 <= 32 for pixel in frame),
        "bright_pixels": sum(sum(pixel) / 3 >= 224 for pixel in frame),
        "endpoint_pixels": sum(0 in pixel or 255 in pixel for pixel in frame),
    }


def compare(name: str, roi: Box = ROI) -> tuple[dict, Frame, Frame]:
    if name not in CASES:
        raise ValueError(f"unknown fixture: {name}")
    if len(roi) != 4 or any(type(value) is not int for value in roi):
        raise ValueError("ROI requires four integer coordinates")
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= SIZE and 0 <= y0 < y1 <= SIZE):
        raise ValueError(f"ROI must be nonempty and within {SIZE} × {SIZE}")
    before, after, invalid = fixture(name)
    target = [i for i in range(SIZE**2) if inside(i % SIZE, i // SIZE, roi)]
    top_start, top_end, bottom_start, bottom_end = CONTROL_ROWS
    eligible = set(range(top_start * SIZE, top_end * SIZE))
    eligible.update(range(bottom_start * SIZE, bottom_end * SIZE))
    control = sorted(eligible.difference(target))
    left_count = sum(i % SIZE < SIZE // 2 for i in control)
    right_count = len(control) - left_count
    report = {
        "schema_version": "1.0",
        "fixture": name,
        "coordinate_system": "zero-based top-left; ROI x0,y0 inclusive, x1,y1 exclusive",
        "frame_dimensions_px": [SIZE, SIZE],
        "roi": list(roi),
        "units": {"rgb_and_brightness": "8-bit encoded intensity", "counts": "pixels"},
        "conditions": (
            "registered synthetic grids; additive RGB shift; fixed control strips outside ROI"
        ),
        "control_row_bands": [[top_start, top_end], [bottom_start, bottom_end]],
        "before": metrics(before),
        "after": metrics(after),
        "control_count": len(control),
        "control_half_counts": {"left": left_count, "right": right_count},
        "roi_count": len(target),
        "known_invalid_count": len(invalid),
        "status": "indeterminate",
        "uncertainty": [],
        "inference": None,
    }
    if invalid:
        report["uncertainty"].append("known_fixture_occlusion")
    if report["before"]["endpoint_pixels"] or report["after"]["endpoint_pixels"]:
        report["uncertainty"].append("channel_endpoint")
    if min(left_count, right_count) < MIN_CONTROLS_PER_HALF:
        report["uncertainty"].append("insufficient_control_coverage")
    if not report["uncertainty"]:
        differences = [tuple(b - a for a, b in zip(first, second))
                       for first, second in zip(before, after)]
        shift = [median(channel) for channel in zip(*(differences[i] for i in control))]
        residual = [max(abs(d - s) for d, s in zip(delta, shift)) for delta in differences]
        if max(residual[i] for i in control) > 2:
            report["uncertainty"].append("nonuniform_control")
        else:
            changed = [i for i in target if residual[i] > 3]
            report.update(status="ok", inference={
                "estimated_global_rgb_offset": shift,
                "control_max_abs_residual": max(residual[i] for i in control),
                "roi_changed_pixels": len(changed),
                "roi_changed_bounds": [
                    min(i % SIZE for i in changed), min(i // SIZE for i in changed),
                    max(i % SIZE for i in changed) + 1, max(i // SIZE for i in changed) + 1,
                ] if changed else None,
            })
    return report, before, after


def render_svg(before: Frame, after: Frame, roi: Box) -> str:
    """Render both raw grids with a matching ROI outline."""
    chunks = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 182" '
              'role="img" aria-label="Reference and candidate synthetic grids">']
    chunks.append('<rect width="320" height="182" fill="#172033"/>')
    for offset, label, frame in [(8, "Reference", before), (168, "Candidate", after)]:
        chunks.append(f'<text x="{offset}" y="16" fill="white">{label}</text>')
        for index, (red, green, blue) in enumerate(frame):
            x = offset + index % SIZE * 6
            y = 26 + index // SIZE * 6
            color = f"#{red:02x}{green:02x}{blue:02x}"
            chunks.append(f'<rect x="{x}" y="{y}" width="6" height="6" fill="{color}"/>')
        x0, y0, x1, y1 = roi
        chunks.append(f'<rect x="{offset + x0 * 6}" y="{26 + y0 * 6}" '
                      f'width="{(x1-x0)*6}" height="{(y1-y0)*6}" '
                      'fill="none" stroke="white" stroke-dasharray="3 2"/>')
    return "\n".join([*chunks, "</svg>", ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", choices=CASES)
    parser.add_argument("--roi", type=int, nargs=4, default=ROI)
    parser.add_argument("--svg", action="store_true", help="write a new comparison.svg")
    args = parser.parse_args()
    try:
        roi = tuple(args.roi)
        report, before, after = compare(args.fixture, roi)
        if args.svg:
            with Path("comparison.svg").open("x", encoding="utf-8") as output:
                output.write(render_svg(before, after, roi))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
