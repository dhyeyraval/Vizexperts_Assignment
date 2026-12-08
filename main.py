from pathlib import Path
import json
import argparse
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DEFAULT_OUT = ROOT / "outputs"

HOG_PRESENT_THRESHOLD = 0.85
SHAPE_PRESENT_THRESHOLD = 0.50
MIN_MASK_COMPONENT_AREA_FRACTION = 0.0001
MIN_ABSENCE_AREA_FRACTION = 0.002
BORDER_UNCERTAINTY_FRACTION = 0.03

# Load an image as a three-channel BGR array, handling grayscale and transparency.
def read_bgr(path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        alpha = im[:, :, 3:4].astype(np.float32) / 255.0
        return (im[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)
    return im[:, :, :3]


# Read the mask channel containing the component stencil labels.
def read_label_plane(path):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.ndim == 2:
        return mask
    channel_scores = []
    for c in range(mask.shape[2]):
        vals = np.unique(mask[:, :, c])
        channel_scores.append((int(np.count_nonzero(vals)),
                               int(np.count_nonzero(mask[:, :, c])), c))
    return mask[:, :, max(channel_scores)[2]]

# Return the largest connected region in a binary mask, with its area and bounding box.
def largest_component(binary):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), 8
    )
    if n <= 1:
        return np.zeros_like(binary, dtype=np.uint8), 0, None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[idx]
    return ((labels == idx).astype(np.uint8), int(area),
            (int(x), int(y), int(x + w), int(y + h)))

# Compute a normalized-size HOG feature vector for an image crop.
def hog_descriptor(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    hog = cv2.HOGDescriptor((128, 128), (32, 32), (16, 16), (16, 16), 9)
    return hog.compute(gray).reshape(-1).astype(np.float32)


# Measure cosine similarity between two feature vectors.
def cosine_similarity(a, b):
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / den) if den > 1e-8 else 0.0


# Find the closest contour-shape match to the reference mask within a photo region.
def best_shape_distance(reference_mask, real_image, real_box, margin=0.30):
    x1, y1, x2, y2 = real_box
    h, w = real_image.shape[:2]
    bw = max(2, x2 - x1)
    bh = max(2, y2 - y1)
    mx = max(8, int(bw * margin))
    my = max(8, int(bh * margin))
    xa = max(0, x1 - mx)
    ya = max(0, y1 - my)
    xb = min(w, x2 + mx)
    yb = min(h, y2 + my)
    patch = real_image[ya:yb, xa:xb]
    if patch.size == 0:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 30, 100)
    edges = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    ref_contours, _ = cv2.findContours(
        reference_mask.astype(np.uint8), cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    if not ref_contours:
        return None
    ref = max(ref_contours, key=cv2.contourArea)
    ref_area = max(1.0, cv2.contourArea(ref))
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 0.04 * ref_area or area > 4.0 * ref_area:
            continue
        candidates.append(float(cv2.matchShapes(
            ref, contour, cv2.CONTOURS_MATCH_I1, 0
        )))
    return round(min(candidates), 4) if candidates else None


# Inspect one physical image against its CAD image and save its annotated report.
def inspect_one(case, image_name, output_dir):
    folder = DATA / case
    cad = read_bgr(folder / "FG_00.png")
    real = read_bgr(folder / image_name)
    labels = read_label_plane(folder / "Mask_00_00.bmp")
    mapping = json.loads((folder / "0000.json").read_text(encoding="utf-8"))
    parts = next(iter(mapping.values()))

    if cad.shape[:2] != real.shape[:2]:
        raise ValueError(
            f"{case}/{image_name}: CAD dimensions {cad.shape[1]}x{cad.shape[0]} "
            f"do not match physical-image dimensions {real.shape[1]}x{real.shape[0]}. "
            "This version requires identical dimensions and pixel alignment."
        )
    if labels.shape[:2] != cad.shape[:2]:
        raise ValueError(
            f"{case}: mask dimensions {labels.shape[1]}x{labels.shape[0]} "
            f"do not match CAD dimensions {cad.shape[1]}x{cad.shape[0]}."
        )

    ys, xs = np.where(labels > 0)
    if not len(xs):
        raise ValueError(f"{case}: no labelled pixels in mask")
    cad_box = (int(xs.min()), int(ys.min()),
               int(xs.max()) + 1, int(ys.max()) + 1)
    cad_object_area = max(
        1, (cad_box[2] - cad_box[0]) * (cad_box[3] - cad_box[1])
    )

    physical_box = cad_box
    annotated = real.copy()
    cv2.rectangle(annotated, physical_box[:2], physical_box[2:],
                  (255, 180, 0), 4)

    rows = []
    for item in parts:
        value = int(item["StencilValue"])
        raw = (labels == value).astype(np.uint8)
        clean, area, cad_component_box = largest_component(raw)
        base = {
            "name": item["Name"],
            "stencil_value": value,
            "mask_pixel_count": int(raw.sum()),
            "largest_connected_region_pixels": area,
            "cad_component_bbox": cad_component_box
        }
        if (area < MIN_MASK_COMPONENT_AREA_FRACTION * cad_object_area
                or cad_component_box is None):
            rows.append({
                **base,
                "status": "UNLOCALIZED",
                "reason": "Mask has no sufficiently large connected component; "
                          "not enough spatial evidence to inspect."
            })
            continue

        physical_component_box = cad_component_box

        x1, y1, x2, y2 = cad_component_box
        bw, bh = x2 - x1, y2 - y1
        padx, pady = max(5, int(0.20 * bw)), max(5, int(0.20 * bh))
        cx1, cy1 = max(0, x1 - padx), max(0, y1 - pady)
        cx2 = min(cad.shape[1], x2 + padx)
        cy2 = min(cad.shape[0], y2 + pady)
        cad_crop = cad[cy1:cy2, cx1:cx2]

        rx1, ry1, rx2, ry2 = cx1, cy1, cx2, cy2
        real_crop = real[ry1:ry2, rx1:rx2]

        if cad_crop.size == 0 or real_crop.size == 0:
            rows.append({
                **base,
                "projected_bbox": physical_component_box,
                "status": "UNCERTAIN",
                "reason": "Component crop is empty in the CAD or physical image."
            })
            continue

        hog_score = cosine_similarity(
            hog_descriptor(cad_crop), hog_descriptor(real_crop)
        )
        shape_score = best_shape_distance(
            clean, real, physical_component_box
        )

        area_fraction = area / cad_object_area
        bx1, by1, bx2, by2 = cad_box
        near_border = (
            cad_component_box[0] <= bx1 + BORDER_UNCERTAINTY_FRACTION * (bx2 - bx1)
            or cad_component_box[2] >= bx2 - BORDER_UNCERTAINTY_FRACTION * (bx2 - bx1)
            or cad_component_box[1] <= by1 + BORDER_UNCERTAINTY_FRACTION * (by2 - by1)
            or cad_component_box[3] >= by2 - BORDER_UNCERTAINTY_FRACTION * (by2 - by1)
        )
        shape_support = (shape_score is not None
                         and shape_score <= SHAPE_PRESENT_THRESHOLD)
        appearance_support = hog_score >= HOG_PRESENT_THRESHOLD

        if appearance_support or shape_support:
            status = "PRESENT"
        elif (area_fraction >= MIN_ABSENCE_AREA_FRACTION and not near_border
              and hog_score < HOG_PRESENT_THRESHOLD
              and (shape_score is None
                   or shape_score > SHAPE_PRESENT_THRESHOLD)):
            status = "ABSENT"
        else:
            status = "UNCERTAIN"

        row = {
            **base,
            "projected_bbox": physical_component_box,
            "hog_similarity": round(hog_score, 4),
            "best_shape_distance": shape_score,
            "cad_area_fraction": round(area_fraction, 5),
            "near_assembly_border": bool(near_border),
            "status": status,
            "decision_basis": "generic HOG appearance + contour shape; absence "
                              "requires sufficient mask area and non-border "
                              "visibility; provisional thresholds"
        }
        rows.append(row)
        color = {
            "PRESENT": (40, 190, 60),
            "ABSENT": (40, 40, 230),
            "UNCERTAIN": (0, 190, 255)
        }[status]
        cv2.rectangle(annotated, physical_component_box[:2],
                      physical_component_box[2:], color, 3)
        caption = f"{value} {status}"
        cv2.putText(
            annotated, caption,
            (physical_component_box[0], max(18, physical_component_box[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    tag = Path(image_name).stem
    cv2.imwrite(str(output_dir / f"{case}_{tag}.png"), annotated)
    summary = {
        status: sum(row.get("status") == status for row in rows)
        for status in ["PRESENT", "ABSENT", "UNCERTAIN", "UNLOCALIZED"]
    }
    report = {
        "case": case,
        "physical_image": image_name,
        "cad_bbox": cad_box,
        "physical_bbox": physical_box,
        "transform": None,
        "alignment": "none; identical CAD and physical pixel coordinates assumed",
        "summary": summary,
        "thresholds": {
            "hog_present": HOG_PRESENT_THRESHOLD,
            "shape_present_max_distance": SHAPE_PRESENT_THRESHOLD,
            "minimum_component_area_fraction": MIN_MASK_COMPONENT_AREA_FRACTION,
            "minimum_area_fraction_for_absence": MIN_ABSENCE_AREA_FRACTION,
            "border_uncertainty_fraction": BORDER_UNCERTAINTY_FRACTION
        },
        "warning": "Prototype decisions only. This version assumes exact pixel "
                   "alignment between CAD and physical images. Validate this "
                   "assumption and thresholds on additional labelled assemblies.",
        "components": rows
    }
    (output_dir / f"{case}_{tag}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


# Parse command-line options and run inspection for the selected images.
def main():
    ap = argparse.ArgumentParser(
        description="component inspection."
    )
    ap.add_argument("--case", default="all")
    ap.add_argument("--image", default=None)
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    out = Path(args.output)
    jobs = []
    cases = sorted(path.name for path in DATA.iterdir() if path.is_dir())
    if args.case != "all":
        if args.case not in cases:
            raise ValueError(
                f"Unknown case {args.case!r}. Available cases: "
                f"{', '.join(cases) if cases else '(none)'}"
            )
        cases = [args.case]
    elif not cases:
        raise ValueError(f"No case folders found in {DATA}")

    for case in cases:
        folder = DATA / case
        if args.image:
            images = [args.image]
        else:
            images = sorted(
                path.name for path in folder.glob("BG_*.png") if path.is_file()
            )
            if not images:
                raise ValueError(
                    f"{case}: no physical images found matching 'BG_*.png' "
                    f"in {folder}"
                )
        for image_name in images:
            jobs.append(inspect_one(case, image_name, out))

    out.mkdir(parents=True, exist_ok=True)
    (out / "output_summary.json").write_text(
        json.dumps(jobs, indent=2), encoding="utf-8"
    )
    for report in jobs:
        print(f"{report['case']} / {report['physical_image']}: "
              f"{report['summary']}")


if __name__ == "__main__":
    main()
