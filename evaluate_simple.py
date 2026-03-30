#!/usr/bin/env python3
from __future__ import annotations

from evaluator import (
    IllusionBusterFramework,
    OpenAIVisionClient,
    VLMSettings,
    evaluate_mcq,
    load_mcq_data,
    main,
)

__all__ = [
    'IllusionBusterFramework',
    'OpenAIVisionClient',
    'VLMSettings',
    'evaluate_mcq',
    'load_mcq_data',
    'main',
]


if __name__ == '__main__':
    main()
