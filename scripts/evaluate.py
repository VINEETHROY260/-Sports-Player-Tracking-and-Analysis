"""Evaluate tracking results (MOTA, IDF1, HOTA) against MOTChallenge ground truth."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker.matcher import compute_iou_matrix

logger = logging.getLogger("evaluate")


def load_mot_file(path: Path) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Load MOTChallenge TXT into `{frame_idx: (ids (N,), boxes_xyxy (N, 4))}`."""
    if not path.exists():
        raise FileNotFoundError(f"MOT file not found: {path}")

    cols = ["frame", "id", "x", "y", "w", "h", "conf", "c1", "c2", "c3"]
    df = pd.read_csv(path, header=None, names=cols[:10])
    if df.empty:
        return {}

    frames: Dict[int, Tuple[List[int], List[List[float]]]] = defaultdict(
        lambda: ([], [])
    )
    for row in df.itertuples(index=False):
        frame_id = int(row.frame)
        obj_id = int(row.id)
        x1 = float(row.x)
        y1 = float(row.y)
        x2 = x1 + max(0.0, float(row.w))
        y2 = y1 + max(0.0, float(row.h))
        frames[frame_id][0].append(obj_id)
        frames[frame_id][1].append([x1, y1, x2, y2])

    return {
        f: (np.asarray(ids, dtype=np.int64), np.asarray(boxes, dtype=np.float32))
        for f, (ids, boxes) in frames.items()
    }


def compute_hota_metrics(
    gt_frames: Dict[int, Tuple[np.ndarray, np.ndarray]],
    pred_frames: Dict[int, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, float]:
    """Compute HOTA, DetA, and AssA averaged over IoU thresholds 0.05..0.95."""
    all_frames = sorted(set(gt_frames.keys()) | set(pred_frames.keys()))
    if not all_frames:
        return {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0}

    gt_id_counts: Dict[int, int] = defaultdict(int)
    pr_id_counts: Dict[int, int] = defaultdict(int)
    frame_ious: Dict[int, np.ndarray] = {}

    for f in all_frames:
        gt_ids, gt_boxes = gt_frames.get(
            f, (np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float32))
        )
        pr_ids, pr_boxes = pred_frames.get(
            f, (np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float32))
        )
        for gid in gt_ids:
            gt_id_counts[int(gid)] += 1
        for pid in pr_ids:
            pr_id_counts[int(pid)] += 1
        frame_ious[f] = compute_iou_matrix(gt_boxes, pr_boxes)

    alphas = np.linspace(0.05, 0.95, 19)
    hota_vals: List[float] = []
    deta_vals: List[float] = []
    assa_vals: List[float] = []

    for alpha in alphas:
        tp = 0
        fp = 0
        fn = 0
        pair_tpa: Dict[Tuple[int, int], int] = defaultdict(int)
        matched_pairs: List[Tuple[int, int]] = []

        for f in all_frames:
            gt_ids, _ = gt_frames.get(
                f, (np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float32))
            )
            pr_ids, _ = pred_frames.get(
                f, (np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float32))
            )
            iou = frame_ious[f]
            n_gt, n_pr = len(gt_ids), len(pr_ids)

            if n_gt == 0:
                fp += n_pr
                continue
            if n_pr == 0:
                fn += n_gt
                continue

            cost = np.where(iou >= alpha, 1.0 - iou, 1e5)
            r_ind, c_ind = linear_sum_assignment(cost)
            frame_tp = 0
            for r, c in zip(r_ind, c_ind):
                if iou[r, c] >= alpha:
                    gid = int(gt_ids[r])
                    pid = int(pr_ids[c])
                    pair_tpa[(gid, pid)] += 1
                    matched_pairs.append((gid, pid))
                    frame_tp += 1

            tp += frame_tp
            fn += n_gt - frame_tp
            fp += n_pr - frame_tp

        det_a = tp / float(tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        if tp > 0:
            ass_scores = []
            for gid, pid in matched_pairs:
                tpa = pair_tpa[(gid, pid)]
                fna = gt_id_counts[gid] - tpa
                fpa = pr_id_counts[pid] - tpa
                ass_scores.append(tpa / float(tpa + fna + fpa))
            ass_a = float(np.mean(ass_scores))
        else:
            ass_a = 0.0

        hota_vals.append(float(np.sqrt(det_a * ass_a)))
        deta_vals.append(det_a)
        assa_vals.append(ass_a)

    return {
        "HOTA": round(100.0 * float(np.mean(hota_vals)), 3),
        "DetA": round(100.0 * float(np.mean(deta_vals)), 3),
        "AssA": round(100.0 * float(np.mean(assa_vals)), 3),
    }


def evaluate_mot(
    gt_path: Path, pred_path: Path, iou_thresh: float = 0.5
) -> Dict[str, float]:
    """Compute MOTA, MOTP, IDF1, IDSW, and HOTA metrics."""
    try:
        import motmetrics as mm
    except ImportError as exc:
        raise ImportError(
            "motmetrics is required for MOTA/IDF1 evaluation. Install: pip install motmetrics"
        ) from exc

    gt_frames = load_mot_file(gt_path)
    pred_frames = load_mot_file(pred_path)
    all_frames = sorted(set(gt_frames.keys()) | set(pred_frames.keys()))

    acc = mm.MOTAccumulator(auto_id=True)
    for f in all_frames:
        gt_ids, gt_boxes = gt_frames.get(
            f, (np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float32))
        )
        pr_ids, pr_boxes = pred_frames.get(
            f, (np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float32))
        )

        if len(gt_boxes) > 0 and len(pr_boxes) > 0:
            iou = compute_iou_matrix(gt_boxes, pr_boxes)
            dist = np.where(iou >= iou_thresh, 1.0 - iou, np.nan)
        else:
            dist = np.empty((len(gt_boxes), len(pr_boxes)), dtype=np.float32)

        acc.update(gt_ids.tolist(), pr_ids.tolist(), dist)

    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=[
            "num_frames",
            "mota",
            "motp",
            "idf1",
            "idp",
            "idr",
            "num_switches",
            "num_false_positives",
            "num_misses",
            "mostly_tracked",
            "mostly_lost",
        ],
        name="eval",
    )
    row = summary.iloc[0]
    metrics = {
        "MOTA": round(100.0 * float(row["mota"]), 3),
        "MOTP": round(100.0 * float(1.0 - row["motp"]) if np.isfinite(row["motp"]) else 0.0, 3),
        "IDF1": round(100.0 * float(row["idf1"]), 3),
        "IDP": round(100.0 * float(row["idp"]), 3),
        "IDR": round(100.0 * float(row["idr"]), 3),
        "IDSW": int(row["num_switches"]),
        "FP": int(row["num_false_positives"]),
        "FN": int(row["num_misses"]),
        "MT": int(row["mostly_tracked"]),
        "ML": int(row["mostly_lost"]),
    }
    metrics.update(compute_hota_metrics(gt_frames, pred_frames))
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MOTChallenge tracking output.")
    parser.add_argument("--gt", type=str, required=True, help="Ground truth MOT txt file.")
    parser.add_argument("--pred", type=str, required=True, help="Predicted MOT txt file.")
    parser.add_argument("--iou-thresh", type=float, default=0.5, help="MOTA IoU threshold.")
    parser.add_argument("--save-json", type=str, default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    results = evaluate_mot(Path(args.gt), Path(args.pred), iou_thresh=args.iou_thresh)

    logger.info("Evaluation Results:\n%s", json.dumps(results, indent=2))
    if args.save_json:
        out_p = Path(args.save_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
