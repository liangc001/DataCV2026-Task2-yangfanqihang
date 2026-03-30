from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional

_RESULT_WRITE_LOCK = threading.Lock()

def load_mcq_data(json_path: str) -> List[Dict]:
    """Load MCQ data from JSON file."""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"Error loading MCQ data: {e}")
        sys.exit(1)


def find_image_path(image_name: str, image_dirs: List[str]) -> Optional[str]:
    """Find the full path to an image given its name and search directories."""
    for img_dir in image_dirs:
        img_path = Path(img_dir) / image_name
        if img_path.exists():
            return str(img_path)
    return None

def save_results_txt(results: List[Dict], output_path: str) -> None:
    """Save results to TXT: image_index answer_num."""
    try:
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            for result in results:
                index = result.get("index", -1)
                answer_num = result.get("answer_num", 3)
                f.write(f"{index} {answer_num}\n")
    except Exception as e:
        print(f"Error saving results to {output_path}: {e}")
        raise


def load_results_txt(output_path: str) -> List[Dict]:
    """Load existing TXT predictions for resume support."""
    path = Path(output_path)
    if not path.exists():
        return []

    results: List[Dict] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                try:
                    index = int(parts[0])
                    answer_num = int(float(parts[1]))
                except ValueError:
                    continue
                results.append(
                    {
                        "index": index,
                        "answer_num": answer_num,
                    }
                )
    except Exception as e:
        print(f"Warning: failed to load existing results from {output_path}: {e}", file=sys.stderr)
        return []
    return results


def update_results_txt(result: Dict, output_path: str, result_map: Dict[int, int]) -> None:
    """Persist one result immediately and keep file sorted by index."""
    try:
        index = int(result.get("index", -1))
        answer_num = int(result.get("answer_num", 3))
    except (TypeError, ValueError):
        return
    if index < 0:
        return

    with _RESULT_WRITE_LOCK:
        result_map[index] = answer_num
        save_results_txt(
            [{"index": idx, "answer_num": ans} for idx, ans in sorted(result_map.items())],
            output_path,
        )
