#!/usr/bin/env python3
# transcribe_inline.py
# macOS • lokální převod řeči na text (TXT, SRT, VTT) pomocí faster-whisper
# Upravit jen sekci CONFIG níže.

from __future__ import annotations
import sys
import os
from pathlib import Path
from datetime import timedelta
from typing import Iterable, List
from rich.console import Console
from rich.progress import track

from faster_whisper import WhisperModel

# =========================
# CONFIG — UPRAV TADY
# =========================
AUDIO_SOURCES: List[str] = [
    # PŘÍKLADY (ponech jen to, co chceš):
    "/Users/jirka/Documents/zvuk na text/Creative SoundblasterX G6 fro PS5 Review (128kbit_AAC).m4a",      # 1) konkrétní soubor
    # "/Users/uzivatel/Downloads/nahravky",        # 2) celá složka (načte všechny podporované soubory)
    # "/Users/uzivatel/Downloads/*.wav",           # 3) glob pattern
]

OUTPUT_DIR = "transcripts"     # kam se uloží TXT/SRT/VTT
MODEL_SIZE = "medium"           # tiny | base | small | medium | large-v3
LANGUAGE = "None"                # "cs" pro češtinu; None = autodetekce
DEVICE = "auto"                # auto | cpu | metal | cuda
COMPUTE_TYPE = "float16"  # pro Apple Silicon s metal můžeš dát "float16"
USE_VAD = True                 # filtr ticha a lepší segmentace
BEAM_SIZE = 5
TEMPERATURE = 0.0
# =========================


console = Console()
SUPPORTED_EXTS = {".wav", ".mp3", ".m4a", ".mp4", ".aac", ".flac", ".ogg", ".wma", ".mkv", ".mov"}


def format_timestamp(seconds: float, srt: bool = False) -> str:
    td = timedelta(seconds=max(0, seconds))
    hours, remainder = divmod(td.seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    ms = int(td.microseconds / 1000)
    hours += td.days * 24
    if srt:
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def write_txt(segments, out_path: Path) -> Path:
    with out_path.open("w", encoding="utf-8") as f:
        for seg in segments:
            f.write(seg.text.strip() + "\n")
    return out_path


def write_srt(segments, out_path: Path) -> Path:
    with out_path.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            f.write(f"{i}\n{format_timestamp(seg.start, True)} --> {format_timestamp(seg.end, True)}\n{seg.text.strip()}\n\n")
    return out_path


def write_vtt(segments, out_path: Path) -> Path:
    with out_path.open("w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for seg in segments:
            f.write(f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n{seg.text.strip()}\n\n")
    return out_path


def gather_inputs(sources: Iterable[str]) -> List[Path]:
    """Z 'sources' posbírá seznam audio/video souborů. Umí soubor, složku i glob pattern."""
    files: List[Path] = []
    for s in sources:
        p = Path(os.path.expanduser(s))
        if any(ch in s for ch in "*?[]"):  # glob
            files.extend([x for x in p.parent.glob(p.name) if x.suffix.lower() in SUPPORTED_EXTS])
        elif p.is_dir():
            files.extend([x for x in p.rglob("*") if x.suffix.lower() in SUPPORTED_EXTS])
        elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            files.append(p)
        else:
            console.print(f"[yellow]Přeskakuji '{s}' (není to existující soubor/složka s podporovanou příponou).[/yellow]")
    # Odstranit duplicitní cesty
    uniq = []
    seen = set()
    for f in files:
        rp = f.resolve()
        if rp not in seen:
            uniq.append(rp)
            seen.add(rp)
    return uniq


def transcribe_file(audio_path: Path, out_dir: Path, model: WhisperModel) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    console.log(f"Transkribuji: {audio_path.name}")

    vad_params = {"min_speech_duration_ms": 250, "threshold": 0.5} if USE_VAD else None

    segments_iter, info = model.transcribe(
        str(audio_path),
        language=LANGUAGE,
        vad_filter=USE_VAD,
        vad_parameters=vad_params,
        beam_size=BEAM_SIZE,
        temperature=TEMPERATURE,
        condition_on_previous_text=True,
    )

    segments = [seg for seg in track(segments_iter, description="Zpracovávám segmenty…")]

    stem = audio_path.stem
    txt = out_dir / f"{stem}.txt"
    srt = out_dir / f"{stem}.srt"
    vtt = out_dir / f"{stem}.vtt"

    write_txt(segments, txt)
    write_srt(segments, srt)
    write_vtt(segments, vtt)

    console.log(f"Jazyk: {info.language} (p={info.language_probability:.2f})")
    console.log(f"Uloženo: {txt.name}, {srt.name}, {vtt.name} → {out_dir}")


def main() -> None:
    inputs = gather_inputs(AUDIO_SOURCES)
    if not inputs:
        console.print("[red]Nenalezeny žádné vstupní soubory. Uprav prosím AUDIO_SOURCES v CONFIG sekci.[/red]")
        sys.exit(1)

    console.log(f"Nahrávám model '{MODEL_SIZE}' (device={DEVICE}, compute_type={COMPUTE_TYPE})…")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)

    out_dir = Path(OUTPUT_DIR)
    for ap in inputs:
        try:
            transcribe_file(ap, out_dir, model)
        except Exception as e:
            console.print(f"[red]Chyba při zpracování '{ap.name}':[/red] {e}")

    console.print("[green]Hotovo.[/green]")


if __name__ == "__main__":
    main()