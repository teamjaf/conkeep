"""Rule-based constraint tagger.

Marks words that carry *constraints* — negations, exceptions, quantities and
temporal limits/deadlines — and groups them into short spans that should be
kept or dropped atomically by a compressor.

Tags: 0 = none, 1 = NEG, 2 = EXC, 3 = QTY, 4 = TIME.
"""
import re

NONE, NEG, EXC, QTY, TIME = 0, 1, 2, 3, 4
TAG_NAMES = ["O", "NEG", "EXC", "QTY", "TIME"]

NEG_WORDS = {
    "not", "no", "never", "none", "nor", "neither", "cannot", "without",
    "nobody", "nothing", "nowhere", "prohibited", "forbidden", "ineligible",
    "disallowed", "barred",
}
EXC_WORDS = {
    "except", "excepting", "unless", "excluding", "exclude", "excludes",
    "excluded", "exception", "exceptions", "only", "provided", "however",
    "otherwise", "instead", "but", "save",
}
EXC_BIGRAMS = {("other", "than"), ("apart", "from"), ("aside", "from"), ("only", "if")}
NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
    "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
    "thousand", "million", "billion", "half", "twice", "double", "triple",
    "dozen", "single", "first", "second", "third", "fourth", "fifth",
}
QTY_MODIFIERS = {
    "least", "most", "maximum", "minimum", "max", "min", "more", "less",
    "fewer", "over", "under", "above", "below", "exceed", "exceeds",
    "exceeding", "up", "approximately", "about", "per", "at", "not", "no",
}
QTY_GLUE = {"of", "a", "to", "than"}
MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "jan", "feb", "mar",
    "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}
WEEKDAYS = {d + s for d in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday") for s in ("", "s")}
TIME_WORDS = {
    "deadline", "until", "before", "after", "within", "by", "during", "prior",
    "later", "earlier", "expires", "expire", "expiry", "noon", "midnight",
    "daily", "weekly", "monthly", "annually", "yearly", "overdue",
}
TIME_PREPS = {"by", "before", "after", "until", "within", "during", "prior", "later", "earlier"}

_strip = re.compile(r"^[^\w$%]+|[^\w$%]+$")
_digit = re.compile(r"\d")
_year = re.compile(r"^(1[5-9]|20)\d\d(s)?$")
_clock = re.compile(r"^\d{1,2}([:.]\d\d)?(am|pm|a\.m|p\.m)?$")


def norm(w):
    return _strip.sub("", w.lower())


def _is_number(n):
    return bool(_digit.search(n)) or n in NUMBER_WORDS


def _is_time_anchor(n):
    return n in MONTHS or n in WEEKDAYS or bool(_year.match(n)) or n in {"noon", "midnight", "end"}


def tag_words(words):
    """Return (tags, spans). spans is a list of (start, end_exclusive, tag)."""
    n = len(words)
    low = [norm(w) for w in words]
    tags = [NONE] * n
    spans = []

    i = 0
    while i < n:
        w = low[i]
        nxt = low[i + 1] if i + 1 < n else ""
        # --- negation: cue + negated head word
        if w in NEG_WORDS or w.endswith("n't"):
            # "May" is a month but also a modal; treat negation first.
            end = min(n, i + 2)
            spans.append((i, end, NEG))
            i = end
            continue
        # --- exceptions: cue (+ bigram) + 2 following words
        if (w, nxt) in EXC_BIGRAMS:
            end = min(n, i + 4)
            spans.append((i, end, EXC))
            i = end
            continue
        if w in EXC_WORDS and not (w == "but" and nxt not in {"not", "only", "never", "no"}):
            end = min(n, i + 3)
            spans.append((i, end, EXC))
            i = end
            continue
        # --- temporal: preposition followed by a time anchor or a number
        if w in TIME_PREPS:
            look = low[i + 1:i + 5]
            if any(_is_time_anchor(x) or _is_number(x) for x in look):
                end = i + 1
                while end < n and end < i + 5 and (
                    _is_time_anchor(low[end]) or _is_number(low[end]) or low[end] in
                    {"the", "of", "end", "days", "day", "weeks", "week", "months", "month",
                     "hours", "hour", "years", "year", "minutes", "business", "calendar", "working"}
                ):
                    end += 1
                spans.append((i, max(end, i + 2), TIME))
                i = max(end, i + 2)
                continue
        prev = low[i - 1] if i > 0 else ""
        modal_may = w == "may" and prev not in TIME_PREPS | {"in", "of"} and not _digit.search(nxt)
        if _is_time_anchor(w) and not modal_may:
            end = i + 1
            while end < n and end < i + 4 and (_is_number(low[end]) or _is_time_anchor(low[end])):
                end += 1
            spans.append((i, end, TIME))
            i = end
            continue
        if w in TIME_WORDS or (_clock.match(w) and ("am" in w or "pm" in w)):
            spans.append((i, i + 1, TIME))
            i += 1
            continue
        # --- quantities: (modifier) number (unit)
        if _is_number(w) or w.startswith("$") or w.endswith("%"):
            start = i
            while start > 0 and i - start < 4 and low[start - 1] in QTY_MODIFIERS | QTY_GLUE:
                start -= 1
            while start < i and low[start] in QTY_GLUE:
                start += 1
            end = i + 1
            if end < n and low[end].isalpha() and low[end] not in {"and", "or", "the", "a", "of", "to", "in"}:
                end += 1
            # do not overwrite an earlier span
            while spans and start < spans[-1][1]:
                start += 1
            spans.append((start, end, QTY))
            i = end
            continue
        i += 1

    for s, e, t in spans:
        for k in range(s, e):
            tags[k] = t
    return tags, spans
