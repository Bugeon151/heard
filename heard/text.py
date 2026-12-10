"""Transcript normalization shared by references and hypotheses."""
import re
import unicodedata

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUM = re.compile(r"\d+")
_DROP = re.compile(r"[^a-z' ]+")
_SPACE = re.compile(r"\s+")


def _num_words(m: re.Match) -> str:
    n = int(m.group())
    if n < 20:
        return f" {_ONES[n]} "
    if n < 100:
        t, o = divmod(n, 10)
        return f" {_TENS[t]} {_ONES[o] if o else ''} "
    return " " + " ".join(_ONES[int(d)] for d in m.group()) + " "


def normalize(s: str) -> str:
    """Lowercase, spell out numbers, drop punctuation except inner apostrophes."""
    s = unicodedata.normalize("NFKC", s).lower().replace("’", "'")
    s = _NUM.sub(_num_words, s)
    s = _DROP.sub(" ", s)
    s = " ".join(w.strip("'") for w in s.split())
    return _SPACE.sub(" ", s).strip()
