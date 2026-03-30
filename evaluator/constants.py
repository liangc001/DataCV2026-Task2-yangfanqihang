from __future__ import annotations

OPTION_TO_NUMBER = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
NUMBER_TO_OPTION = {v: k for k, v in OPTION_TO_NUMBER.items()}
ILLUSION_TYPES = ('VA', 'CI', 'MI', 'GI', 'GSI', 'VI')
SOLVER_TYPES = (
    'COUNT_DIGITS',
    'HIDDEN_TEXT',
    'COLOR_ARROW_AB',
    'GI_ODD_OBJECT',
    'MOTION_STATIC_CHECK',
    'IS_3D_FIGURE',
    'BINARY_VISUAL_CHECK',
    'PEOPLE_VISIBILITY',
    'COLOR_SQUARE_COUNT',
    'HUMAN_FIGURE_COUNT',
    'GENERIC_NUMERIC_COUNT',
    'MULTI_AGENT',
)

ROUTER_SYSTEM_PROMPT = """You are a visual-cognition classifier.
Classify the image + MCQ question into exactly one illusion type from:
- VA (Visual Anomaly)
- CI (Color Illusion)
- MI (Motion Illusion)
- GI (Gestalt Illusion)
- GSI (Geometric Spatial Illusion)
- VI (General Visual Illusion)
Return ONLY one label token: VA, CI, MI, GI, GSI, or VI.
"""

SOLVER_ROUTER_SYSTEM_PROMPT = """You are a task router for vision-language MCQ solvers.
Classify the image + MCQ question into exactly one solver type from:
- COUNT_DIGITS (count fingers/toes/digits)
- HIDDEN_TEXT (decode hidden number/word, e.g., Ishihara plates)
- COLOR_ARROW_AB (compare colors at arrows A/B)
- GI_ODD_OBJECT (odd-one-out gestalt puzzles)
- MOTION_STATIC_CHECK (literal motion/pulsing check for a single static image)
- IS_3D_FIGURE (decide whether a figure is a physically coherent 3D object)
- BINARY_VISUAL_CHECK (yes/no visual reasoning with multi-view verification)
- PEOPLE_VISIBILITY (is there a person visible?)
- COLOR_SQUARE_COUNT (count square colors)
- HUMAN_FIGURE_COUNT (count human figures)
- GENERIC_NUMERIC_COUNT (generic counting of objects/instances)
- MULTI_AGENT (fallback: general multi-agent reasoning)

Return ONLY one token from the list above.
"""

JUDGE_SYSTEM_PROMPT = """You are the final judge for visual-illusion QA.
Prioritize objective physical analysis over intuition.
Output must end with a strict JSON object:
{"reasoning": "...", "final_answer": x}
where x is an integer in {0,1,2,3}.
"""

COUNT_MARKER_SYSTEM_PROMPT = """You are a precise visual counter.
Task: locate every fingertip/toe-tip for counting.
Return strict JSON only, no extra text.
"""

COUNT_DIRECT_SYSTEM_PROMPT = """You are a careful visual counter.
Count exactly what is in the image. Do NOT assume a normal count.
Return strict JSON only, no extra text.
"""
