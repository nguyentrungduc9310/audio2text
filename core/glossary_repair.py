"""Fix near-miss transcriptions of known glossary terms.

Whisper's `initial_prompt` steers the decoder toward domain vocabulary, but it
only conditions the opening window: on a 13-minute Japanese recording the prompt
fixed 1 of 12 occurrences of キャンペーン and left キャンポーン everywhere else.
faster-whisper's `hotwords` re-applies per window and does better; mlx-whisper has
no equivalent.

So the glossary is also enforced after the fact. This is deliberately timid — it
only rewrites strings that are already within one or two edits of a term the user
typed in themselves, and it never changes the length of a match by more than a
character.
"""

import logging
import re

logger = logging.getLogger(__name__)

# Kana, CJK ideographs and halfwidth katakana. These scripts have no word
# boundaries, so matches are found by scanning rather than tokenising.
_CJK_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿ｦ-ﾟ]")

_LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'’-]*")

# Terms shorter than this are left alone: at three characters, an edit distance
# of one is a different word, not a mis-hearing.
MIN_TERM_LENGTH = 4


def _edit_distance(a, b, limit):
    """Levenshtein distance, giving up once it is provably above `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1

    previous = list(range(len(b) + 1))

    for i, ca in enumerate(a, 1):
        current = [i] + [0] * len(b)
        best = current[0]

        for j, cb in enumerate(b, 1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ca != cb),
            )
            best = min(best, current[j])

        if best > limit:
            return limit + 1

        previous = current

    return previous[-1]


def _max_distance(term):
    n = len(term)

    if n < MIN_TERM_LENGTH:
        return 0
    if n < 8:
        return 1

    return 2


def _repair_cjk(text, term, limit):
    """Scan for windows around `term`'s length that are one or two edits away."""
    out = []
    i = 0
    n = len(term)
    repairs = 0

    while i < len(text):
        # Anchoring on the first character keeps this cheap and rules out the
        # wilder false positives.
        if text[i] != term[0]:
            out.append(text[i])
            i += 1
            continue

        best = None

        for width in (n, n - 1, n + 1):
            if width < MIN_TERM_LENGTH - 1 or i + width > len(text):
                continue

            candidate = text[i:i + width]

            if candidate == term:
                best = (0, width)
                break

            distance = _edit_distance(candidate, term, limit)

            if distance <= limit and (best is None or distance < best[0]):
                best = (distance, width)

        if best is None:
            out.append(text[i])
            i += 1
            continue

        distance, width = best

        if distance > 0:
            out.append(term)
            repairs += 1
        else:
            out.append(text[i:i + width])

        i += width

    return "".join(out), repairs


def _repair_latin(text, term, limit):
    repairs = 0
    lowered = term.lower()

    def replace(match):
        nonlocal repairs
        token = match.group(0)

        if token == term:
            return token

        if token[0].lower() != lowered[0]:
            return token

        if _edit_distance(token.lower(), lowered, limit) == 0:
            return token

        if _edit_distance(token.lower(), lowered, limit) <= limit:
            repairs += 1
            return term

        return token

    return _LATIN_TOKEN_RE.sub(replace, text), repairs


def repair_terms(text, terms):
    """Snap near-misses of `terms` in `text` back to the exact spelling.

    Returns the corrected text and the number of substitutions made.
    """
    if not text or not terms:
        return text, 0

    total = 0

    # Longest first, so a term never gets rewritten by one of its own substrings.
    for term in sorted({t.strip() for t in terms if t and t.strip()}, key=len, reverse=True):
        limit = _max_distance(term)

        if limit == 0:
            continue

        if _CJK_RE.search(term):
            text, repairs = _repair_cjk(text, term, limit)
        else:
            text, repairs = _repair_latin(text, term, limit)

        total += repairs

    return text, total


def repair_segments(segments, terms):
    """Apply `repair_terms` to each segment in place. Returns the repair count."""
    if not terms:
        return 0

    total = 0

    for segment in segments:
        fixed, repairs = repair_terms(segment.get("text", ""), terms)

        if repairs:
            segment["text"] = fixed
            total += repairs

    return total
