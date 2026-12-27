#!/usr/bin/env python3
"""Zero-shot Qwen3-VL-8B evaluation on the 530 multi-moment QVHighlights queries."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import evaluate_dataset
from src.splits import (
    load_jsonl,
    load_qvhighlights_annotations,
    save_json,
    save_jsonl,
)

PROMPT_TEMPLATE = (
    "Watch this {duration:.0f}-second video and list ALL temporal segments "
    "where the following event happens: \"{query}\".\n"
    "The event may occur multiple times. Return only a JSON array of [start_sec, end_sec] "
    "pairs in seconds, e.g. [[12.0, 26.0], [74.0, 88.0]]."
)

_MMSS_RE = re.compile(
    r"(\d{1,2}):(\d{2}(?:\.\d+)?)\s*(?:-|to|~)\s*(\d{1,2}):(\d{2}(?:\.\d+)?)"
)
_SEC_RE = re.compile(
    r"[\[\(]?\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)?\s*(?:,|-|to|~)\s*"
    r"(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)?\s*[\]\)]?"
)


def parse_predicted_moments(
    raw_text: str, video_duration: float = 150.0
) -> list[tuple[float, float]]:
    """Parse [start, end] intervals from JSON arrays, MM:SS ranges, or second spans."""
    text = raw_text.strip()
    if not text:
        return []

    spans: list[tuple[float, float]] = []
    json_match = re.search(r"\[\s*\[.*?\]\s*\]", text, flags=re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        s = max(0.0, min(float(item[0]), video_duration))
                        e = max(0.0, min(float(item[1]), video_duration))
                        if e > s:
                            spans.append((s, e))
                if spans:
                    return spans
        except (ValueError, TypeError):
            pass

    for m in _MMSS_RE.finditer(text):
        s = max(0.0, min(int(m.group(1)) * 60.0 + float(m.group(2)), video_duration))
        e = max(0.0, min(int(m.group(3)) * 60.0 + float(m.group(4)), video_duration))
        if e > s:
            spans.append((s, e))
    if spans:
        return spans

    for m in _SEC_RE.finditer(text):
        s = max(0.0, min(float(m.group(1)), video_duration))
        e = max(0.0, min(float(m.group(2)), video_duration))
        if e > s:
            spans.append((s, e))
    return spans


def run_zero_shot_inference(
    annotations_path: Path,
    video_dir: Path,
    model_name: str,
    output_preds_path: Path,
    min_gt_moments: int = 2,
    max_new_tokens: int = 256,
) -> list[dict[str, Any]]:
    try:
        import torch
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as AutoVLMModel
        except ImportError:
            from transformers import AutoModelForVision2Seq as AutoVLMModel
    except ImportError as exc:
        raise ImportError(
            "Inference mode requires transformers and qwen-vl-utils; "
            "use --mode evaluate for saved JSONL predictions."
        ) from exc

    queries = load_qvhighlights_annotations(annotations_path, min_gt_moments=min_gt_moments)
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoVLMModel.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    records: list[dict[str, Any]] = []
    for q in queries:
        video_path = video_dir / f"{q.vid}.mp4"
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        prompt = PROMPT_TEMPLATE.format(duration=q.duration, query=q.query)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": str(video_path), "fps": 0.5},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[chat_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = gen_ids[:, inputs.input_ids.shape[1] :]
        raw_response = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        pred_windows = parse_predicted_moments(raw_response, video_duration=q.duration)
        records.append(
            {
                "qid": q.qid,
                "vid": q.vid,
                "model_name": model_name,
                "pred_windows": [[s, e] for s, e in pred_windows],
                "raw_response": raw_response,
            }
        )

    save_jsonl(records, output_preds_path)
    return records


def evaluate_qwen3vl_predictions(
    annotations_path: Path,
    predictions_path: Path,
    min_gt_moments: int = 2,
    tiou_threshold: float = 0.3,
) -> dict[str, Any]:
    queries = load_qvhighlights_annotations(annotations_path, min_gt_moments=min_gt_moments)
    dur_by_qid = {q.qid: q.duration for q in queries}

    preds_by_qid: dict[int, list[tuple[float, float]]] = {}
    for row in load_jsonl(predictions_path):
        qid = int(row["qid"])
        dur = dur_by_qid.get(qid, 150.0)
        if row.get("pred_windows") is not None:
            windows = [
                (float(w[0]), float(w[1]))
                for w in row["pred_windows"]
                if len(w) >= 2 and float(w[1]) > float(w[0])
            ]
        else:
            windows = parse_predicted_moments(str(row.get("raw_response", "")), video_duration=dur)
        preds_by_qid[qid] = windows

    # top_k=None evaluates all variable-length predictions emitted by the VLM
    metrics = evaluate_dataset(queries, preds_by_qid, top_k=None, tiou_threshold=tiou_threshold)
    return {
        "num_queries": metrics["num_queries"],
        "tiou_threshold": float(tiou_threshold),
        "avg_predicted_moments": metrics["avg_predicted_moments"],
        "avg_gt_moments": metrics["avg_gt_moments"],
        "full_coverage_recall": metrics["full_coverage_all_rate"],
        "full_coverage_count": metrics["full_coverage_all_count"],
        "segment_recall": metrics["top_k_segment_recall"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen3-VL-8B zero-shot multi-moment evaluation.")
    parser.add_argument("--mode", type=str, default="evaluate", choices=["evaluate", "infer"])
    parser.add_argument("--annotations", type=str, default="data/raw/highlight_val_release.jsonl")
    parser.add_argument("--predictions", type=str, default="data/predictions/qwen3vl_zeroshot_val_preds.jsonl")
    parser.add_argument("--video-dir", type=str, default=None)
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--min-gt-moments", type=int, default=2)
    parser.add_argument("--tiou-threshold", type=float, default=0.3)
    parser.add_argument("--output", type=str, default="outputs/qwen3vl_zeroshot_metrics.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ann_path = Path(args.annotations)
    pred_path = Path(args.predictions)

    if args.mode == "infer":
        if not args.video_dir:
            raise ValueError("--video-dir is required for --mode infer")
        run_zero_shot_inference(
            ann_path, Path(args.video_dir), args.model_name, pred_path, args.min_gt_moments
        )

    if not ann_path.exists() or not pred_path.exists():
        raise FileNotFoundError(f"Missing inputs: annotations={ann_path}, predictions={pred_path}")

    summary = evaluate_qwen3vl_predictions(
        ann_path, pred_path, min_gt_moments=args.min_gt_moments, tiou_threshold=args.tiou_threshold
    )
    save_json(summary, args.output)

    print("Qwen3-VL Zero-Shot Multi-Moment Evaluation:")
    print(f"  Queries evaluated          : {summary['num_queries']}")
    print(
        f"  Avg predicted vs GT        : "
        f"{summary['avg_predicted_moments']:.2f} vs {summary['avg_gt_moments']:.2f}"
    )
    print(
        f"  Full-coverage recall (@0.3): {summary['full_coverage_recall'] * 100.0:.1f}% "
        f"({summary['full_coverage_count']} / {summary['num_queries']})"
    )
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
