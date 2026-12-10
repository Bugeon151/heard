"""TORGO corpus scanning and manifest I/O.

Layout (per the TORGO page): <speaker>/Session*/prompts/<utt>.txt and
wav_headMic/ or wav_arrayMic/<utt>.wav, 16 kHz mono. One recording per
utterance is kept (head mic preferred) so a prompt is never counted twice.
"""
import csv
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .text import normalize

SPEAKER = re.compile(r"[FM]C?\d\d")
DYSARTHRIC = frozenset({"F01", "F03", "F04", "M01", "M02", "M03", "M04", "M05"})
MICS = ("wav_headMic", "wav_arrayMic")


@dataclass(frozen=True)
class Utt:
    uid: str
    speaker: str
    session: str
    mic: str
    wav: str
    prompt: str  # raw prompt text
    text: str  # normalized reference
    dysarthric: bool
    duration: float = 0.0

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def usable(prompt: str) -> bool:
    """Reject noise ('xxx'), picture-description prompts (.jpg) and bracketed instructions."""
    p = prompt.strip().lower()
    return bool(p) and p != "xxx" and ".jpg" not in p and "[" not in p and "/" not in p and bool(normalize(p))


def _speaker_dirs(root: Path):
    seen = set()
    for pattern in ("*", "*/*", "*/*/*"):
        for p in sorted(root.glob(pattern)):
            if p.is_dir() and SPEAKER.fullmatch(p.name) and p.name not in seen:
                seen.add(p.name)
                yield p


def scan(root: Path, with_duration: bool = True) -> list[Utt]:
    if with_duration:
        import soundfile as sf
    out = []
    for spk in _speaker_dirs(Path(root)):
        for ses in sorted(d for d in spk.glob("Session*") if d.is_dir()):
            pdir = ses / "prompts"
            if not pdir.is_dir():
                continue
            for pf in sorted(pdir.glob("*.txt")):
                prompt = pf.read_text(encoding="utf-8", errors="replace").strip()
                if not usable(prompt):
                    continue
                wav = next((ses / m / f"{pf.stem}.wav" for m in MICS if (ses / m / f"{pf.stem}.wav").is_file()), None)
                if wav is None:
                    continue
                dur = sf.info(str(wav)).duration if with_duration else 0.0
                out.append(Utt(
                    uid=f"{spk.name}_{ses.name}_{pf.stem}", speaker=spk.name, session=ses.name,
                    mic=wav.parent.name, wav=str(wav), prompt=prompt, text=normalize(prompt),
                    dysarthric=spk.name in DYSARTHRIC, duration=round(dur, 3)))
    return out


def write_manifest(utts: list[Utt], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[x.name for x in fields(Utt)])
        w.writeheader()
        w.writerows(asdict(u) for u in utts)


def read_manifest(path: Path) -> list[Utt]:
    with open(path, encoding="utf-8") as f:
        return [Utt(**{**r, "dysarthric": r["dysarthric"] == "True", "duration": float(r["duration"])})
                for r in csv.DictReader(f)]
