"""Multiple-choice questions (GPQA, MMLU-Pro): question text with lettered options, and the chosen letter.

The math benchmarks are judged by an LLM because a final answer like ``\\frac{1}{2}`` has many spellings.
A multiple-choice answer is one letter, so it is read from the model output by rules and compared exactly:
no judge call, and no judge errors.

The question text is built exactly like the saved benchmark embeddings (``benchmark_embeddings/<model>/``
in ``mostafabehroozi/non-math_ds``): the question, a blank line, then one ``A) option`` line per option.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

LETTERS = "ABCDEFGHIJKLMNOP"


def with_options(question: str, options: Sequence[str]) -> str:
    """``question`` + blank line + ``A) option`` lines (the embedded text of GPQA and MMLU-Pro)."""
    return str(question).strip() + "\n\n" + "\n".join(
        f"{LETTERS[i]}) {str(option).strip()}" for i, option in enumerate(options))


_OPTION_LINE = re.compile(r"^([A-P])\) ", re.MULTILINE)


def option_count(question_text: str) -> int:
    """Number of ``A) ...`` option lines at the end of a question built by :func:`with_options` (0 if none)."""
    letters = _OPTION_LINE.findall(str(question_text or "").rsplit("\n\n", 1)[-1])
    count = 0
    for letter in letters:
        if letter != LETTERS[count]:
            break
        count += 1
    return count


def is_letter_answer(ground_truth: str) -> bool:
    """Whether a ground truth is only an option letter ("B", "(B)"), as GPQA / MMLU-Pro targets are.

    A retrieved example's worked solution is not, even in a multiple-choice run, so it keeps the LLM judge.
    """
    return bool(re.fullmatch(r"\s*\(?[A-P]\)?\s*", str(ground_truth or "")))


def ground_truth_letter(ground_truth: str) -> Optional[str]:
    """The letter of a multiple-choice ground truth: ``"B"`` or ``"B) text"``."""
    match = re.match(r"\s*\(?([A-P])\)?(?:[\s).:]|$)", str(ground_truth or ""))
    return match.group(1) if match else None


# --- reading the chosen letter ---------------------------------------------------------------------------
# Wrappers around a letter that carry no meaning: LaTeX ($B$, \(B\), \text{B}, \mathbf{B}), markdown bold,
# smart quotes. They are removed before matching.
_WRAPPERS = re.compile(r"\\(?:text|textbf|mathrm|mathbf|mathit|bf)\s*\{([^{}]*)\}|\\[()\[\]]|\$|\*\*|__|[“”‘’`]")
_FINAL_ANSWER = re.compile(r"final\s+answer", re.IGNORECASE)
_OTHER_MARKER = re.compile(
    r"(?:(?:correct|best|right)\s+(?:answer|option|choice)|answer|option|choice)\s*(?:is|:|=)", re.IGNORECASE)
# After a marker: optional ':' / '=' / 'is', an optional "the correct answer is", an optional "option".
_LEAD = re.compile(
    r"[\s:=\-–—>\"']*(?:is\s+)?(?:(?:the\s+)?(?:correct|best|right|final)?\s*(?:answer|option|choice)\s*"
    r"(?:is|:|=)?\s*)?(?:option|choice)?\s*", re.IGNORECASE)
# The letter: "(B)", "[B]", "{B}" (anything may follow), or a bare "B" / "B)" / "B." that ends its phrase
# (not the "A" of "A force ...").
_LETTER = re.compile(
    r"(?:[\(\[\{]\s*([A-Pa-p])\s*[\)\]\}]"
    r"|[\"']?([A-Pa-p])[\"']?(?=\s*(?:$|\n|[.,;:!)\]}]|\s[(\-–—]|\s+(?:and|or|because|since|as)\b)))")
# A second letter right after the first: a hedged answer ("B and D", "(C) or (D)", "B, D").
_SECOND = re.compile(r"\s*(?:,|/|\band\b|\bor\b|&)\s*[\(\[]?\s*([A-Pa-p])\s*[\)\]]?(?![A-Za-z0-9])", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\s*\{\s*\(?\s*([A-P])\s*\)?\s*\}")
_OPTION_WORD = re.compile(r"\b(?:option|choice)\s*\(?([A-P])\)?(?![A-Za-z0-9])", re.IGNORECASE)


def _letter_after(text: str, start: int, valid: str) -> Optional[str]:
    """The letter right after a marker ending at ``start``; None if there is none or two are named."""
    tail = text[start: start + 160]
    boxed = _BOXED.match(tail.lstrip(" :=\n"))
    if boxed:
        return boxed.group(1) if boxed.group(1) in valid else None
    lead = _LEAD.match(tail)
    rest = tail[lead.end():] if lead else tail
    found = _LETTER.match(rest)
    if not found:
        return None
    letter = (found.group(1) or found.group(2)).upper()
    if _SECOND.match(rest[found.end():]):
        return None
    return letter if letter in valid else None


def _matching_option(text: str, options: Sequence[str]) -> Optional[str]:
    """The letter of the one option whose text the final answer states (an answer given as option text)."""
    answer = re.sub(r"\s+", " ", text).strip(" .").lower()
    if not answer:
        return None
    hits = [LETTERS[i] for i, option in enumerate(options)
            if str(option).strip() and re.sub(r"\s+", " ", str(option)).strip(" .").lower() == answer]
    return hits[0] if len(hits) == 1 else None


def extract_choice_letter(text: str, n_options: Optional[int] = None,
                          options: Optional[Sequence[str]] = None) -> Optional[str]:
    """The option letter a model output chose, or None (no letter, or two letters named).

    In order: the letter after the **last** "Final Answer" (the requested format); the last ``\\boxed{X}``;
    the letter after the last "answer is" / "correct option:" / ... marker; the option whose text the final
    answer repeats (``options``); the last "option X"; a reply that is only a letter. Earlier markers are never
    used, so reasoning like "the answer is not (A)" before the final answer cannot win. With ``n_options`` a
    letter outside the options (e.g. "E" for a 4-option GPQA question) is not accepted.
    """
    value = str(text or "")
    if not value.strip():
        return None
    count = n_options or (len(options) if options else None)
    valid = LETTERS[: count] if count else LETTERS
    clean = _WRAPPERS.sub(lambda m: m.group(1) or "", value)

    finals = list(_FINAL_ANSWER.finditer(clean))
    if finals:
        letter = _letter_after(clean, finals[-1].end(), valid)
        if letter:
            return letter
    boxed = [m.group(1) for m in _BOXED.finditer(clean) if m.group(1) in valid]
    if boxed:
        return boxed[-1]
    others = list(_OTHER_MARKER.finditer(clean))
    if others:
        letter = _letter_after(clean, others[-1].end(), valid)
        if letter:
            return letter
    if options and finals:
        stated = clean[finals[-1].end():].strip(" :=\n").split("\n")[0]
        letter = _matching_option(stated, list(options)[: len(valid)])
        if letter:
            return letter
    named = [m.group(1) for m in _OPTION_WORD.finditer(clean) if m.group(1) in valid]
    if named:
        return named[-1]
    alone = re.fullmatch(r"\s*[\(\[]?\s*([A-P])\s*[\)\]]?(?:[.)]\s.*)?\s*", clean, re.DOTALL)
    return alone.group(1) if alone and alone.group(1) in valid else None


def evaluate_choice(model_answer: str, ground_truth: str, n_options: Optional[int] = None,
                    options: Optional[Sequence[str]] = None) -> dict:
    """``{"is_correct", "status", "error_details", "judge_method", "chosen"}`` for one multiple-choice answer.

    A reply without a readable letter is wrong (``judge_method="choice_not_found"``), like a wrong letter.
    """
    gold = ground_truth_letter(ground_truth)
    if gold is None:
        return {"is_correct": None, "status": "GROUND_TRUTH_NOT_A_LETTER", "error_details": None,
                "judge_method": "choice", "chosen": None}
    chosen = extract_choice_letter(model_answer, n_options, options)
    return {"is_correct": chosen == gold, "status": "SUCCESS", "error_details": None,
            "judge_method": "choice" if chosen else "choice_not_found", "chosen": chosen}
