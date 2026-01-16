#!/usr/bin/env python3
# convert_auto.py
# Transkripce audia/videa do TXT, SRT, VTT pomocí faster-whisper na macOS.
# - Automaticky zvolí vhodný device/compute_type (Metal na ARM, jinak CPU).
# - Vstupní soubory zadáš přímo v CONFIG sekci (soubor, složka, glob).
# Předpoklady: brew install ffmpeg; pip install faster-whisper rich

from __future__ import annotations
import os
import sys
import platform
from pathlib import Path
from datetime import timedelta
from typing import Iterable, List, Optional

from rich.console import Console
from rich.progress import track
from faster_whisper import WhisperModel

console = Console()

# =========================
# CONFIG — UPRAV TADY
# =========================
AUDIO_SOURCES: List[str] = [
    # PŘÍKLADY (ponech jen to, co chceš):
    "/Users/jirka/Downloads/nahravky prednasek hry/FEL CVUT Reupload/FEL_CVUT_Reupload/pouze audio"
   # "/Users/jirka/Documents/zvuk na text/HOW TO MAKE A BOSS BATTLE WITH UNITY & C# - TUTORIAL (128kbit_AAC-English).m4a",      # 1) konkrétní soubor
    # "/Users/jirka/Downloads/nahravky",        # 2) celá složka (všechny podporované soubory rekurzivně)
    # "/Users/jirka/Downloads/*.wav",           # 3) glob pattern
]

OUTPUT_DIR = "transcripts"       # kam se uloží TXT/SRT/VTT
MODEL_ID = "medium"              # tiny | base | small | medium | large-v3
LANGUAGE: Optional[str] = "cs"   # "cs" pro češtinu; None = autodetekce; napis tam en
USE_VAD = True                   # filtr ticha a lepší segmentace
BEAM_SIZE = 5
TEMPERATURE = 0.0

# Volitelné: lokální cesta k předstaženému modelu (např. ~/models/faster-whisper-medium).
# Pokud existuje, použije se offline; jinak se stáhne do DOWNLOAD_ROOT.
LOCAL_MODEL_DIR: Optional[str] = None
DOWNLOAD_ROOT = str(Path.home() / "models")
# =========================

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
        s_exp = os.path.expanduser(s)
        p = Path(s_exp)
        # glob pattern?
        if any(ch in s for ch in "*?[]"):
            parent = p.parent if p.parent.as_posix() != "" else Path(".")
            files.extend([x for x in parent.glob(p.name) if x.suffix.lower() in SUPPORTED_EXTS])
        elif p.is_dir():
            files.extend([x for x in p.rglob("*") if x.suffix.lower() in SUPPORTED_EXTS])
        elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            files.append(p)
        else:
            console.print(f"[yellow]Přeskakuji '{s}' (není to existující soubor/složka s podporovanou příponou).[/yellow]")

    # Odstranit duplicitní cesty
    uniq: List[Path] = []
    seen = set()
    for f in files:
        rp = f.resolve()
        if rp not in seen:
            uniq.append(rp)
            seen.add(rp)
    return uniq


def make_model(model_id: str) -> WhisperModel:
    """Automaticky vybere vhodný device/compute_type.
       - Apple Silicon (native arm64): Metal/float16 → Metal/float32
       - Fallback pro všechny: CPU/int8 → CPU/float32
       Pokud je nastaven LOCAL_MODEL_DIR a existuje, použije se offline.
    """
    is_macos = platform.system() == "Darwin"
    is_arm64 = platform.machine() == "arm64"  # Apple Silicon běžící native (ne Rosetta)

    candidates: List[tuple[str, str]] = []
    if is_macos and is_arm64:
        candidates += [("metal", "float16"), ("metal", "float32")]
    candidates += [("cpu", "int8"), ("cpu", "float32")]

    # Připrav cestu k lokálnímu modelu (pokud je)
    local_dir = Path(LOCAL_MODEL_DIR).expanduser() if LOCAL_MODEL_DIR else None
    use_local = local_dir and local_dir.exists()

    last_err: Optional[Exception] = None
    for dev, ctype in candidates:
        try:
            console.log(f"Zkouším device={dev}, compute_type={ctype}…")
            if use_local:
                return WhisperModel(
                    str(local_dir),
                    device=dev,
                    compute_type=ctype,
                    local_files_only=True,
                    cpu_threads=os.cpu_count(),
                )
            else:
                return WhisperModel(
                    model_id,
                    device=dev,
                    compute_type=ctype,
                    download_root=DOWNLOAD_ROOT,
                    cpu_threads=os.cpu_count(),
                )
        except Exception as e:
            console.log(f"Neuspělo (device={dev}, compute_type={ctype}): {e}")
            last_err = e
    raise RuntimeError(f"Nepodařilo se inicializovat model. Poslední chyba: {last_err}")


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
    console.log(f"Uloženo: {txt.name}, {srt.name}, {vtt.name} → {out_dir.resolve()}")


def main() -> None:
    inputs = gather_inputs(AUDIO_SOURCES)
    if not inputs:
        console.print("[red]Nenalezeny žádné vstupní soubory. Uprav prosím AUDIO_SOURCES v CONFIG sekci.[/red]")
        sys.exit(1)

    console.log(f"Nahrávám model '{MODEL_ID}'…")
    model = make_model(MODEL_ID)

    out_dir = Path(OUTPUT_DIR)
    for ap in inputs:
        try:
            transcribe_file(ap, out_dir, model)
        except Exception as e:
            console.print(f"[red]Chyba při zpracování '{ap.name}':[/red] {e}")

    console.print("[green]Hotovo.[/green]")


if __name__ == "__main__":
    main()