# SPDX-FileCopyrightText: Copyright 2026 ossp-2026-llm-router-challenge contributors
# SPDX-License-Identifier: Apache-2.0

"""Prompt-only feature extraction.

Every value here is computed from the prompt or message bodies alone.  The
episode identifier, the input position, the split and the challenge id are
never passed into this module: :func:`episode_features` accepts the content of
one episode and nothing else, so an identifier- or order-dependent feature is
not expressible.

Two representations come out of the extractor:

* a fixed-length dense vector of hand-built statistics, regex and structure
  signals (:data:`DENSE_FEATURE_NAMES`), and
* a **sparse** signed feature-hashing map over word unigrams and bigrams.

The hashed part is sparse on purpose.  A dense ``[0.0] * hash_bins`` buffer per
episode makes the per-episode cost proportional to the number of bins rather
than to the number of distinct tokens, which does not fit the 90 second tier
budget once the table grows past a few hundred entries.
"""

from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..protocol import Episode


FEATURE_VERSION = 1
HASH_ALGORITHM = "fnv1a64-signed-unigram-bigram-v2"
# Unigram digests are memoised across episodes and bigram digests are
# derived arithmetically from them.  Re-running the byte-level FNV loop for
# every token occurrence was the second-largest cost in the extractor, and
# the corpus has far fewer distinct tokens than token occurrences.
MAX_HASH_CACHE = 200_000
DEFAULT_HASH_BINS = 4096
MIN_HASH_BINS = 16
MAX_HASH_BINS = 16_384

# Long prompts (32K context episodes) contribute tens of thousands of tokens
# each.  Hashing all of them would let a handful of episodes dominate the tier
# time budget while adding almost no signal, so the token stream is truncated
# to a head and a tail window.  Both windows are content-derived, so the result
# stays invariant under episode reordering.
MAX_HASHED_HEAD_TOKENS = 3_072
MAX_HASHED_TAIL_TOKENS = 1_024

_FNV_OFFSET = 14_695_981_039_346_656_037
_FNV_PRIME = 1_099_511_628_211
_UINT64_MASK = (1 << 64) - 1

_TOKEN = re.compile(r"[A-Za-z]+|[가-힣]+|\d+|[^\w\s]", re.UNICODE)
# Script and character-class counts run over multi-megabyte inputs, so they go
# through compiled patterns rather than a per-character Python loop.
_HANGUL = re.compile(r"[가-힣]")
_LATIN = re.compile(r"[A-Za-z]")
_LATIN_UPPER = re.compile(r"[A-Z]")
_CJK = re.compile(r"[\u4e00-\u9fff]")
_SPACE = re.compile(r"\s")
_WORD = re.compile(r"[A-Za-z가-힣]+")
_SENTENCE_END = re.compile(r"[.!?。！？]")
_DIGIT = re.compile(r"\d")
_BIG_NUMBER = re.compile(r"\d{5,}")
_LATEX = re.compile(
    r"\\(?:frac|sum|int|sqrt|prod|lim|infty|alpha|beta|theta|pi|cdot|times|"
    r"leq|geq|neq|forall|exists|begin|end|left|right|mathbb|mathrm)\b"
)
_DOLLAR_MATH = re.compile(r"\$[^$\n]{1,200}\$")
_MATH_SYMBOL = re.compile(r"[=+\-*/^%<>≤≥≠≈∑∫√∞±·×÷]")
_EQUALS = re.compile(r"=")
_MATH_VERB = re.compile(
    r"\b(?:prove|derive|evaluate|compute|calculate|simplify|solve|integrate|"
    r"differentiate|factor|expand)\b|"
    r"(?:증명|유도|계산|구하|풀이|전개|인수분해|미분|적분|간단히)",
    re.IGNORECASE,
)
_FENCE = re.compile(r"```")
_CODE_KEYWORD = re.compile(
    r"(?:^|\s)(?:def|class|import|from|return|function|const|let|var|public|"
    r"private|static|void|struct|template|package|SELECT|INSERT|UPDATE|DELETE|"
    r"FROM|WHERE|JOIN|#include|printf|console\.log)\b",
    re.IGNORECASE | re.MULTILINE,
)
_BRACE_SEMI = re.compile(r"[{};]")
_INDENTED_LINE = re.compile(r"^[ \t]{2,}\S", re.MULTILINE)
_IDENTIFIER = re.compile(r"\b[a-z]+_[a-z_0-9]+\b|\b[a-z]+[A-Z][A-Za-z0-9]*\b")
_TRACEBACK = re.compile(
    r"\b(?:traceback|stack\s*trace|exception|segmentation fault|"
    r"errno|assertionerror)\b|스택\s*추적|예외",
    re.IGNORECASE,
)
_IMPERATIVE = re.compile(
    r"\b(?:write|implement|explain|describe|answer|find|list|generate|create|"
    r"return|output|produce|summari[sz]e|translate|classify|choose|select)\b|"
    r"(?:하시오|하세요|해줘|작성|설명|서술|답하|고르|선택|구현|번역|요약)",
    re.IGNORECASE,
)
_CONSTRAINT = re.compile(
    r"\b(?:must|should|exactly|at least|at most|only|without|do not|don't|"
    r"never|ensure|required)\b|"
    r"(?:반드시|정확히|이상|이하|오직|제외하고|하지\s*말|필수|해야\s*한)",
    re.IGNORECASE,
)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
_OUTPUT_FORMAT = re.compile(
    r"\b(?:json|yaml|csv|markdown|table|step[- ]by[- ]step|format|schema)\b|"
    r"(?:표로|형식으로|단계별|json\s*형식)",
    re.IGNORECASE,
)
_MULTIPLE_CHOICE = re.compile(
    r"(?:^|\s)(?:\(?[A-E]\)|[①-⑩]|[1-5]\.)\s+\S", re.MULTILINE
)
_QUESTION = re.compile(r"[?？]")
_REASONING = re.compile(
    r"\b(?:why|because|reason|analyz|compare|contrast|design|evaluate|"
    r"algorithm|complexity|trade[- ]?off|step by step)\b|"
    r"(?:왜|이유|비교|분석|설계|추론|알고리즘|복잡도|단계별)",
    re.IGNORECASE,
)
_FORMAL_REASONING = re.compile(
    r"\b(?:theorem|lemma|corollary|counterexample|induction|proof|qed|"
    r"axiom|deduce|entail)\b|(?:정리|보조정리|반례|귀납|증명|공리)",
    re.IGNORECASE,
)
_COMPARISON = re.compile(
    r"\b(?:versus|vs\.?|difference between|better than|greater than|"
    r"less than|true or false)\b|(?:차이|대비|참인가|거짓)",
    re.IGNORECASE,
)
_SIMPLE_TRANSFORM = re.compile(
    r"\b(?:summari[sz]e|rewrite|translate|extract|rephrase|shorten|"
    r"paraphrase)\b|(?:요약|바꾸|번역|추출|다시\s*써)",
    re.IGNORECASE,
)
_ENUMERATION_TRIGGER = re.compile(
    r"\b(?:list all|enumerate all|every possible|all possible|for each of|"
    r"exhaustive)\b|(?:모두\s*나열|전부\s*열거|가능한\s*모든)",
    re.IGNORECASE,
)


DENSE_FEATURE_NAMES: Tuple[str, ...] = (
    # length and structure
    "log_char_count",
    "log_word_count",
    "log_sentence_count",
    "log_line_count",
    "log_message_count",
    "log_system_chars",
    "log_user_chars",
    "log_assistant_chars",
    "log_max_line_chars",
    # coarse length flags
    "long_context_4k",
    "long_context_16k",
    "has_assistant_turn",
    # script mixture
    "hangul_ratio",
    "latin_ratio",
    "cjk_ratio",
    "digit_ratio",
    "space_ratio",
    "upper_ratio",
    # mathematics
    "log_latex_count",
    "math_symbol_density",
    "numeric_density",
    "log_big_number_count",
    "log_math_verb_count",
    "log_equals_count",
    "has_dollar_math",
    # code
    "log_fence_count",
    "log_code_keyword_count",
    "brace_semicolon_density",
    "indent_line_ratio",
    "log_identifier_count",
    "has_traceback",
    # instruction shape
    "log_imperative_count",
    "log_constraint_count",
    "log_bullet_count",
    "output_format_marker",
    "multiple_choice_marker",
    "log_question_count",
    # reasoning signals
    "log_reasoning_count",
    "log_formal_reasoning_count",
    "log_comparison_count",
    "simple_transform_marker",
    # runaway-generation signals (see the pre-demotion pass in allocate.py)
    "repeat_line_ratio",
    "log_longest_repeat_run",
    "enumeration_trigger",
    "long_context_short_instruction",
    "type_token_ratio",
)

DENSE_FEATURE_COUNT = len(DENSE_FEATURE_NAMES)


def normalize_episode(episode: Episode) -> Tuple[str, Dict[str, int], int]:
    """Return the routable text, per-role character counts and message count.

    ``prompt`` and ``messages`` episodes are folded onto the same text so that
    a single feature function serves both shapes.  Role markers are kept as
    plain text because the role labels are part of the prompt content.
    """

    role_chars = {"system": 0, "user": 0, "assistant": 0}
    if episode.prompt is not None:
        role_chars["user"] = len(episode.prompt)
        return episode.prompt, role_chars, 1
    messages = episode.messages or ()
    parts: List[str] = []
    for message in messages:
        role_chars[message.role] = role_chars.get(message.role, 0) + len(
            message.content
        )
        parts.append(f"<{message.role}>\n{message.content}")
    return "\n".join(parts), role_chars, len(messages)


def _log1p_count(pattern: "re.Pattern[str]", text: str) -> float:
    return math.log1p(len(pattern.findall(text)))


def _repeat_statistics(lines: Sequence[str]) -> Tuple[float, float]:
    """Return the duplicate-line ratio and the longest run of equal lines."""

    stripped = [line.strip() for line in lines if line.strip()]
    if not stripped:
        return 0.0, 0.0
    seen: Dict[str, int] = {}
    for line in stripped:
        seen[line] = seen.get(line, 0) + 1
    duplicates = sum(count - 1 for count in seen.values() if count > 1)
    longest = 1
    current = 1
    for previous, line in zip(stripped, stripped[1:]):
        current = current + 1 if line == previous else 1
        if current > longest:
            longest = current
    return duplicates / len(stripped), math.log1p(longest)


def dense_features(
    text: str,
    role_chars: Mapping[str, int],
    message_count: int,
    tokens: Optional[Sequence[str]] = None,
) -> Tuple[float, ...]:
    """Compute the fixed-length dense vector for one episode body.

    ``tokens`` lets the caller share one tokenisation with :func:`hashed_bins`;
    tokenising twice is the single most expensive avoidable step on the long
    32K-context episodes.
    """

    characters = len(text)
    spaces = len(_SPACE.findall(text))
    nonspace = characters - spaces
    hangul = len(_HANGUL.findall(text))
    latin = len(_LATIN.findall(text))
    upper = len(_LATIN_UPPER.findall(text))
    cjk = len(_CJK.findall(text))
    digits = len(_DIGIT.findall(text))

    lines = text.split("\n")
    denominator = float(max(1, nonspace))
    words = _WORD.findall(text)
    if tokens is None:
        tokens = normalized_tokens(text)
    distinct = len(set(tokens))
    repeat_ratio, longest_repeat = _repeat_statistics(lines)
    instruction_tail = text[-600:] if characters > 4_000 else ""

    return (
        math.log1p(characters),
        math.log1p(len(words)),
        math.log1p(len(_SENTENCE_END.findall(text))),
        math.log1p(len(lines)),
        math.log1p(message_count),
        math.log1p(role_chars.get("system", 0)),
        math.log1p(role_chars.get("user", 0)),
        math.log1p(role_chars.get("assistant", 0)),
        math.log1p(max((len(line) for line in lines), default=0)),
        1.0 if characters >= 4_000 else 0.0,
        1.0 if characters >= 16_000 else 0.0,
        1.0 if role_chars.get("assistant", 0) > 0 else 0.0,
        hangul / denominator,
        latin / denominator,
        cjk / denominator,
        digits / denominator,
        spaces / float(max(1, characters)),
        upper / denominator,
        _log1p_count(_LATEX, text),
        len(_MATH_SYMBOL.findall(text)) / denominator,
        digits / denominator,
        _log1p_count(_BIG_NUMBER, text),
        _log1p_count(_MATH_VERB, text),
        _log1p_count(_EQUALS, text),
        1.0 if _DOLLAR_MATH.search(text) else 0.0,
        _log1p_count(_FENCE, text),
        _log1p_count(_CODE_KEYWORD, text),
        len(_BRACE_SEMI.findall(text)) / denominator,
        len(_INDENTED_LINE.findall(text)) / float(max(1, len(lines))),
        _log1p_count(_IDENTIFIER, text),
        1.0 if _TRACEBACK.search(text) else 0.0,
        _log1p_count(_IMPERATIVE, text),
        _log1p_count(_CONSTRAINT, text),
        _log1p_count(_BULLET, text),
        1.0 if _OUTPUT_FORMAT.search(text) else 0.0,
        1.0 if _MULTIPLE_CHOICE.search(text) else 0.0,
        _log1p_count(_QUESTION, text),
        _log1p_count(_REASONING, text),
        _log1p_count(_FORMAL_REASONING, text),
        _log1p_count(_COMPARISON, text),
        1.0 if _SIMPLE_TRANSFORM.search(text) else 0.0,
        repeat_ratio,
        longest_repeat,
        1.0 if _ENUMERATION_TRIGGER.search(text) else 0.0,
        1.0
        if instruction_tail and len(instruction_tail.strip()) < 400
        else 0.0,
        distinct / float(max(1, len(tokens))),
    )


def stable_hash(value: str) -> int:
    """Return the FNV-1a 64 digest of ``value``.

    A fixed arithmetic hash keeps the bin assignment reproducible across
    processes; :func:`hash` would not, because CPython randomises string
    hashing per process.
    """

    digest = _FNV_OFFSET
    for byte in value.encode("utf-8"):
        digest ^= byte
        digest = (digest * _FNV_PRIME) & _UINT64_MASK
    return digest


_TOKEN_DIGESTS: Dict[str, int] = {}


def token_digest(token: str) -> int:
    """Memoised unigram digest."""

    cached = _TOKEN_DIGESTS.get(token)
    if cached is None:
        cached = stable_hash("w1:" + token)
        if len(_TOKEN_DIGESTS) < MAX_HASH_CACHE:
            _TOKEN_DIGESTS[token] = cached
    return cached


def bigram_digest(left: int, right: int) -> int:
    """Combine two unigram digests without re-hashing the pair as a string."""

    return ((left * _FNV_PRIME) ^ right) & _UINT64_MASK


def normalized_tokens(text: str) -> List[str]:
    """Tokenize and fold case, mapping every literal number to one symbol."""

    result: List[str] = []
    for token in _TOKEN.findall(text):
        normalized = token.casefold()
        if normalized.isdecimal():
            normalized = "<number>"
        result.append(normalized)
    return result


def _windowed(tokens: Sequence[str]) -> Sequence[str]:
    limit = MAX_HASHED_HEAD_TOKENS + MAX_HASHED_TAIL_TOKENS
    if len(tokens) <= limit:
        return tokens
    head = list(tokens[:MAX_HASHED_HEAD_TOKENS])
    head.append("<elided>")
    head.extend(tokens[-MAX_HASHED_TAIL_TOKENS:])
    return head


def hashed_bins(
    text: str,
    hash_bins: int,
    tokens: Optional[Sequence[str]] = None,
) -> Dict[int, float]:
    """Return the L2-normalized signed hashing map of unigrams and bigrams."""

    validate_hash_bins(hash_bins)
    tokens = _windowed(normalized_tokens(text) if tokens is None else tokens)
    mask = hash_bins - 1
    bins: Dict[int, float] = {}
    digests = [token_digest(token) for token in tokens]
    get = bins.get
    for digest in digests:
        index = digest & mask
        bins[index] = get(index, 0.0) + (-1.0 if digest & (1 << 63) else 1.0)
    for left, right in zip(digests, digests[1:]):
        digest = bigram_digest(left, right)
        index = digest & mask
        bins[index] = get(index, 0.0) + (-1.0 if digest & (1 << 63) else 1.0)
    norm = math.sqrt(math.fsum(value * value for value in bins.values()))
    if norm:
        inverse = 1.0 / norm
        for index in bins:
            bins[index] *= inverse
    return bins


def validate_hash_bins(hash_bins: int) -> int:
    if (
        isinstance(hash_bins, bool)
        or not isinstance(hash_bins, int)
        or not MIN_HASH_BINS <= hash_bins <= MAX_HASH_BINS
        or hash_bins & (hash_bins - 1)
    ):
        raise ValueError("hash_bins는 허용 범위의 2의 거듭제곱이어야 합니다.")
    return hash_bins


def episode_features(
    episode: Episode, hash_bins: int = DEFAULT_HASH_BINS
) -> Tuple[Tuple[float, ...], Dict[int, float]]:
    """Return ``(dense_vector, sparse_bins)`` for one episode."""

    text, role_chars, message_count = normalize_episode(episode)
    tokens = normalized_tokens(text)
    return (
        dense_features(text, role_chars, message_count, tokens),
        hashed_bins(text, hash_bins, tokens),
    )


def iter_features(
    episodes: Iterable[Episode], hash_bins: int = DEFAULT_HASH_BINS
) -> Iterable[Tuple[Tuple[float, ...], Dict[int, float]]]:
    for episode in episodes:
        yield episode_features(episode, hash_bins)
