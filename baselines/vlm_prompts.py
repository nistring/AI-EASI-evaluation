"""Prompts and robust output parsing for the VLM EASI baseline (see baselines/vlm_easi.py).

The rubric paraphrases the official EASI instructions (Hanifin et al., "The Eczema Area
and Severity Index (EASI): an update", Br J Dermatol 2022; HOME EASI user guide):
each of the 4 signs is graded for its *average* severity over the affected skin, on
0 = none, 1 = mild, 2 = moderate, 3 = severe. Half points are allowed in the official
EASI but NOT here, because the paper's 5 raters graded the ROI crops on the integer scale.

The zero-shot and few-shot modes use exactly the same system prompt and the same user
text; few-shot only prepends example (user image + same text, assistant JSON) turns.
"""

import json
import math
import re

SIGN_KEYS = ("erythema", "edema_papulation", "excoriation", "lichenification")
AREA_KEY = "area_percent"
ALL_KEYS = SIGN_KEYS + (AREA_KEY,)

SYSTEM_PROMPT = """You are an experienced dermatologist who scores atopic dermatitis with the Eczema Area and Severity Index (EASI).

You will be shown a close-up photograph of one skin region of a patient with atopic dermatitis. Score the image with the EASI clinical signs, following the official EASI rubric:

Grade each of the four signs for its AVERAGE severity across the affected (eczematous) skin visible in the image. Use only whole numbers; half points are NOT allowed.
  0 = none (absent)
  1 = mild (just perceptible)
  2 = moderate (clearly visible, obvious)
  3 = severe (marked, very obvious)
If no eczema is visible, all four signs are 0.

Sign definitions:
1. Erythema (redness): inflammatory redness of the eczematous skin. On darker skin it may look dark brown, purple or grey. Do not score post-inflammatory hyperpigmentation or normal skin tone.
   1 = faint pink or light redness; 2 = clearly red; 3 = deep, intense or fiery red.
2. Edema/papulation (induration): swelling, thickening or raised, palpable-looking papules of the eczematous skin.
   1 = slight swelling or a few barely raised papules; 2 = definite swelling or obvious papules; 3 = marked swelling, prominent or confluent papules, possibly with oozing or vesicles.
3. Excoriation (scratch marks): linear or punctate scratch marks, erosions or abrasions caused by scratching, which may be crusted or bleeding.
   1 = a few superficial scratch marks; 2 = several obvious scratch marks or erosions; 3 = many, deep or extensive excoriations, often crusted.
4. Lichenification: thickened, leathery skin with exaggerated skin markings (accentuated skin lines). Prurigo nodules count as lichenification.
   1 = slight thickening with slightly accentuated skin lines; 2 = definite thickening with clearly exaggerated skin lines; 3 = marked leathery thickening with deep, coarse skin lines.

Area: also estimate the percentage (0-100) of the visible skin in the image that is affected by eczema. Ignore background, clothing and non-skin areas when judging what is visible skin.

Answer with a single strict JSON object and nothing else (no explanation, no markdown), with exactly these keys:
{"erythema": int, "edema_papulation": int, "excoriation": int, "lichenification": int, "area_percent": number}
The four sign values must be integers 0, 1, 2 or 3; area_percent must be a number from 0 to 100."""

USER_TEXT = (
    "This image is a close-up of one skin region of a patient with atopic dermatitis. "
    "Score erythema, edema/papulation, excoriation and lichenification (integers 0-3) and the "
    "percentage of the visible skin affected by eczema (0-100). Reply with the JSON object only."
)


# --- "describe, then score" variant (revision; vlm_easi.py --reasoning): the same rubric, but for the test image the
# model first writes a short description of what it sees, then the JSON on the last line. Few-shot example turns keep
# USER_TEXT + JSON-only answers (they act as scale anchors), so the default prompts above are unchanged.
SYSTEM_PROMPT_REASON = SYSTEM_PROMPT.replace(
    "Answer with a single strict JSON object and nothing else (no explanation, no markdown), with exactly these keys:",
    "When the user asks you to describe the image first, write a short description (at most 6 sentences) of the "
    "findings relevant to each of the four signs and to the affected area, and then give your scores as a single "
    "strict JSON object on the last line. Otherwise answer with the JSON object only. The JSON object has exactly "
    "these keys:",
)
assert SYSTEM_PROMPT_REASON != SYSTEM_PROMPT
USER_TEXT_REASON = (
    "This image is a close-up of one skin region of a patient with atopic dermatitis. "
    "First describe the findings relevant to erythema, edema/papulation, excoriation, lichenification and the "
    "extent of the affected skin (at most 6 sentences). Then, on the last line, give the JSON object with the four "
    "sign grades (integers 0-3) and the percentage of the visible skin affected by eczema (0-100)."
)


# --- Official-wording variant (revision; vlm_easi.py --prompt official): sensitivity analysis for the rubric wording.
# Built from the HOME "EASI guidance v3 January 17" (homeforeczema.org/documents/easi-user-guide-jan-2017-v3.pdf):
# scale, averaging rule, exclusions and the FAQ definitions are verbatim; the only adaptations are one close-up image
# as the region, integer grades (the raters graded integers; the guide allows 1.5/2.5), area as % of the visible skin
# (-> the same continuous area score as every model) and the JSON answer. Our own verbal anchors are removed.
SYSTEM_PROMPT_OFFICIAL = """You are an experienced dermatologist who scores atopic dermatitis with the Eczema Area and Severity Index (EASI), following the official EASI guidance (HOME, EASI guidance v3).

You will be shown a close-up photograph of one skin region of a patient with atopic dermatitis. Treat the visible skin in the image as the region to be assessed.

Grade the severity of each sign on a scale of 0 to 3:
0 None
1 Mild
2 Moderate
3 Severe

Take an average of the severity across the involved area. Be careful not to score the highest severity in a region but the average one. Use whole numbers only (0, 1, 2 or 3). If a sign is present it should be at least mild (1).

Remember: Include only inflamed areas in your assessment; do not include xerosis (dryness), ichthyosis, keratosis pilaris, urticaria, infection (unless there is underlying eczema), or post inflammatory pigmentation changes.

The four signs:
1. Erythema: erythema is skin redness. To avoid underestimating inflammation in patients with darker skin tones, take into account the underlying skin pigment when grading erythema. Often this means increasing your erythema grade by one level.
2. Edema/papulation: edema/papulation refers to an elevation or swelling of the skin (that should be differed from lichenification). Consider edema/papulation as corresponding to the acute signs of atopic dermatitis.
3. Excoriation: excoriations are scratch marks that have broken the skin surface.
4. Lichenification: lichenification is a leathery thickening of the skin with exaggerated skin markings. Lichenification are more firm thickened plaques with accentuation of the skin markings that develop as a result of prolonged scratching or rubbing in chronic disease. In darker skin types, follicular lichenification may present as firm flat-topped discrete papules. Grade these chronic lesions as lichenification. Prurigo nodules are graded as areas of lichenification.

Extent: Precise measurements are not required. Estimate the percentage (0-100) of the visible skin in the image that is affected by eczema; ignore background, clothing and non-skin areas.

Answer with a single strict JSON object and nothing else (no explanation, no markdown), with exactly these keys:
{"erythema": int, "edema_papulation": int, "excoriation": int, "lichenification": int, "area_percent": number}
The four sign values must be integers 0, 1, 2 or 3; area_percent must be a number from 0 to 100."""
SYSTEM_PROMPTS = {"default": SYSTEM_PROMPT, "official": SYSTEM_PROMPT_OFFICIAL}


def _reasoning_version(system_prompt):
    out = system_prompt.replace(
        "Answer with a single strict JSON object and nothing else (no explanation, no markdown), with exactly these keys:",
        "When the user asks you to describe the image first, write a short description (at most 6 sentences) of the "
        "findings relevant to each of the four signs and to the affected area, and then give your scores as a single "
        "strict JSON object on the last line. Otherwise answer with the JSON object only. The JSON object has exactly "
        "these keys:",
    )
    assert out != system_prompt
    return out


assert _reasoning_version(SYSTEM_PROMPT) == SYSTEM_PROMPT_REASON


def format_answer(signs, area_percent):
    """Assistant answer for a few-shot example, in exactly the required JSON format."""
    d = {k: int(v) for k, v in zip(SIGN_KEYS, signs)}
    d[AREA_KEY] = round(float(area_percent), 1)
    return json.dumps(d)


def build_messages(image, examples=(), system_role=True, reasoning=False, prompt="default"):
    """Chat messages in the HF multimodal chat format (also understood by qwen-vl-utils).

    Args:
        image: dict with the image fields, e.g. {"image": "file:///...", "max_pixels": N} (qwen-vl-utils) or
            {"image": PIL.Image} (HF processors).
        examples: iterable of (image_dict, answer_json_str) few-shot turns, prepended in order.
        system_role: False for a model whose chat template rejects system messages: the system text is then put
            as a leading text item of the first user turn. (Not needed for Gemma-3 / MedGemma: its template
            accepts a system message and itself prepends it, + a blank line, to the first user turn.)
    """
    sys_text = SYSTEM_PROMPTS[prompt]
    sys_text = _reasoning_version(sys_text) if reasoning else sys_text
    msgs = [{"role": "system", "content": [{"type": "text", "text": sys_text}]}] if system_role else []
    turns = list(examples) + [(image, None)]
    for j, (img, ans) in enumerate(turns):
        user_text = USER_TEXT_REASON if (reasoning and ans is None) else USER_TEXT
        content = [{"type": "image", **img}, {"type": "text", "text": user_text}]
        if not system_role and j == 0:  # same string Gemma-3's template renders for a system message
            content.insert(0, {"type": "text", "text": sys_text + "\n\n"})
        msgs.append({"role": "user", "content": content})
        if ans is not None:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": ans}]})
    return msgs


# ----------------------------------------------------------------------------- parsing
_NUM = r"-?\d+(?:\.\d+)?"
_KEY_PATTERNS = {
    "erythema": r"erythema",
    "edema_papulation": r"(?:o?edema[ _/\-]*(?:and[ _]*)?papulation|edema|papulation|induration)",
    "excoriation": r"excoriations?",
    "lichenification": r"lichenification",
    "area_percent": r"area(?:[ _]*percent(?:age)?)?",
}


def _valid(d):
    """Return a cleaned dict if every field is present and in range, else None."""
    out = {}
    for k in SIGN_KEYS:
        v = d.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or isinstance(v, float) and not math.isfinite(v):
            return None
        if float(v) != int(v) or not 0 <= int(v) <= 3:
            return None
        out[k] = int(v)
    a = d.get(AREA_KEY)
    if isinstance(a, str):
        a = a.strip().rstrip("%").strip()
        try:
            a = float(a)
        except ValueError:
            return None
    if isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) or not 0 <= a <= 100:
        return None
    out[AREA_KEY] = float(a)
    return out


def parse_response(text, reasoning=False):
    """Parse a model response.

    Returns (values or None, status) where status is one of
      "strict"    - the whole response (whitespace stripped) is a JSON object with exactly the 5 keys, all valid;
      "recovered" - valid values recovered from a non-strict response (code fence, extra text, extra keys,
                    string numbers, regex fallback);
      "invalid"   - values missing, non-integer signs (e.g. 1.5) or out of range -> NaN downstream.
    Both "recovered" and "invalid" count as non-compliant.
    """
    s = text.strip()
    if reasoning:  # describe-then-score: the LAST JSON object is the answer; exact keys + valid -> "strict"
        blocks = list(re.finditer(r"\{[^{}]*\}", re.sub(r"```(?:json)?", "", s, flags=re.I), flags=re.S))
        if blocks:
            try:
                obj = json.loads(blocks[-1].group(0))
            except (json.JSONDecodeError, ValueError):
                obj = None
            if isinstance(obj, dict) and set(obj) == set(ALL_KEYS) and not isinstance(obj.get(AREA_KEY), str):
                v = _valid(obj)
                if v is not None:
                    return v, "strict"
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and set(obj) == set(ALL_KEYS) and not isinstance(obj.get(AREA_KEY), str):
            v = _valid(obj)
            if v is not None:
                return v, "strict"
    except (json.JSONDecodeError, ValueError):
        pass

    # Code fences / surrounding prose: try every {...} block.
    s2 = re.sub(r"```(?:json)?", "", s, flags=re.I)
    for m in re.finditer(r"\{[^{}]*\}", s2, flags=re.S):
        try:
            obj = json.loads(m.group(0))
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            v = _valid({k.strip().lower(): val for k, val in obj.items()})
            if v is not None:
                return v, "recovered"

    # Regex fallback: "key": value pairs anywhere in the text.
    d = {}
    low = s2.lower()
    for k, pat in _KEY_PATTERNS.items():
        m = re.search(r'"?' + pat + r'"?\s*[:=]\s*"?(' + _NUM + r")", low)
        if m:
            x = float(m.group(1))
            d[k] = int(x) if x == int(x) and k != AREA_KEY else x
    v = _valid(d)
    if v is not None:
        return v, "recovered"
    return None, "invalid"


if __name__ == "__main__":
    tests = [
        '{"erythema": 1, "edema_papulation": 2, "excoriation": 0, "lichenification": 1, "area_percent": 35}',
        '```json\n{"erythema": 1, "edema_papulation": 2, "excoriation": 0, "lichenification": 1, "area_percent": "35%"}\n```',
        'Here: {"erythema": 1.5, "edema_papulation": 2, "excoriation": 0, "lichenification": 1, "area_percent": 35}',
        "erythema: 2, edema_papulation: 1, excoriation: 1, lichenification: 0, area_percent: 12.5",
        "I cannot assess this image.",
    ]
    for t in tests:
        print(parse_response(t))
