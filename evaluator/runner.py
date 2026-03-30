from __future__ import annotations

import concurrent.futures
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from .config import _safe_int, resolve_count_bias, resolve_verbose, resolve_vlm_log_path, resolve_vlm_settings
from .deps import Image, requests
from .framework import IllusionBusterFramework
from .io_utils import find_image_path, load_results_txt, save_results_txt, update_results_txt
from .parsing import extract_index_from_image_name, number_to_option, option_to_number
from .vision_client import OpenAIVisionClient

def evaluate_mcq(
    mcq_data: List[Dict],
    image_dirs: List[str],
    output_path: str,
    use_random: bool = False,
    config_path: Optional[str] = None,
    max_index: Optional[int] = None,
) -> List[Dict]:
    """Evaluate MCQ questions and generate competition predictions."""
    settings = None if use_random else resolve_vlm_settings(config_path)
    if not use_random and settings is None:
        print(
            "Warning: no valid model configuration found "
            f"(config: {config_path or 'N/A'}). "
            "Falling back to default option D for all samples.",
            file=sys.stderr,
        )

    if settings is not None and requests is None:
        print(
            "Warning: requests is not installed. "
            "Falling back to default option D for all samples.",
            file=sys.stderr,
        )
        settings = None

    if settings is not None and Image is None:
        print(
            "Warning: Pillow is not installed. "
            "Falling back to default option D for all samples.",
            file=sys.stderr,
        )
        settings = None

    verbose = resolve_verbose(config_path)
    vlm_log_path = resolve_vlm_log_path(config_path)
    count_alpha, count_beta = resolve_count_bias(config_path)
    worker_count = _safe_int(os.getenv("ILLUSION_BUSTER_WORKERS", "2"), 2)
    worker_count = max(worker_count, 1)
    results = []
    existing_results = load_results_txt(output_path)
    result_map = {
        int(item["index"]): int(item["answer_num"])
        for item in existing_results
        if item.get("index") is not None
    }
    if result_map:
        results.extend({"index": idx, "answer_num": ans, "lenient_option": number_to_option(ans)} for idx, ans in sorted(result_map.items()))

    if vlm_log_path:
        log_parent = Path(vlm_log_path).expanduser().resolve().parent
        log_parent.mkdir(parents=True, exist_ok=True)
        Path(vlm_log_path).expanduser().write_text("", encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="illusion_buster_") as temp_dir:
        client = OpenAIVisionClient(settings) if settings else None

        def process_one(question: Dict) -> Optional[Dict]:
            image_name = question.get("image_name", "")
            if not image_name:
                return None

            index = extract_index_from_image_name(image_name)
            if index is None:
                return None
            if max_index is not None and index > int(max_index):
                return None
            if index in result_map:
                return {
                    "index": index,
                    "lenient_option": number_to_option(result_map[index]),
                    "answer_num": int(result_map[index]),
                }

            image_path = find_image_path(image_name, image_dirs)
            if not image_path:
                return None

            question_text = question.get("Question", "")
            option_text = question.get("option", "")

            try:
                if use_random:
                    lenient_option = random.choice(["A", "B", "C", "D"])
                    answer_num = option_to_number(lenient_option)
                elif client is None:
                    lenient_option = "D"
                    answer_num = 3
                else:
                    # Use an isolated framework per task to avoid shared mutable state.
                    local_framework = IllusionBusterFramework(
                        client,
                        temp_dir,
                        verbose=verbose,
                        vlm_log_path=vlm_log_path,
                        count_missing_alpha=count_alpha,
                        count_bias_beta=count_beta,
                    )
                    answer_num = local_framework.process_single_image(
                        image_path, question_text, option_text
                    )
                    lenient_option = number_to_option(answer_num)

                return {
                    "index": index,
                    "lenient_option": lenient_option,
                    "answer_num": answer_num,
                }

            except Exception:
                return {"index": index, "lenient_option": "D", "answer_num": 3}

        if client is not None and not use_random and worker_count > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [executor.submit(process_one, q) for q in mcq_data]
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    if result is not None:
                        if int(result["index"]) not in result_map:
                            update_results_txt(result, output_path, result_map)
                            results.append(result)
        else:
            for question in mcq_data:
                result = process_one(question)
                if result is not None:
                    if int(result["index"]) not in result_map:
                        update_results_txt(result, output_path, result_map)
                        results.append(result)

    final_results = [{"index": idx, "answer_num": ans, "lenient_option": number_to_option(ans)} for idx, ans in sorted(result_map.items())]
    save_results_txt(final_results, output_path)
    return final_results
