#!/usr/bin/env python3
# convert_mlx.py
# Extrémně rychlá transkripce na macOS (Apple Silicon) pomocí MLX.

from __future__ import annotations
import os
import sys
from pathlib import Path
from datetime import timedelta
from typing import Iterable, List, Optional, Dict, Any

from rich.console import Console
# pip install mlx-whisper rich
import mlx_whisper

console = Console()

# =========================
# CONFIG — UPRAV TADY
# =========================
AUDIO_SOURCES: List[str] = [
    # PŘÍKLADY:
    "/Users/jirka/Downloads/moje_nahravky",
    # "/Users/jirka/Downloads/video.mp4",
]

OUTPUT_DIR = "transcripts"
# Pro MLX se používají názvy z HuggingFace.
# Doporučuji: "mlx-community/whisper-large-v3-mlx" (nejpřesnější)
# Nebo pro rychlost: "mlx-community/whisper-small-mlx"
MODEL_PATH = "mlx-community/whisper-large-v3-mlx"

LANGUAGE: Optional[str] = "cs"  # None = autodetekce (nebo "en", "cs"...)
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

# MLX vrací segmenty jako dict, proto přistupujeme přes ['key']
def write_txt(segments: List[Dict[str, Any]], out_path: Path) -> Path:
    with out_path.open("w", encoding="utf-8") as f:
        for seg in segments:
            text = seg.get('text', '').strip()
            f.write(text + "\n")
    return out_path

def write_srt(segments: List[Dict[str, Any]], out_path: Path) -> Path:
    with out_path.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start = seg.get('start', 0.0)
            end = seg.get('end', 0.0)
            text = seg.get('text', '').strip()
            f.write(f"{i}\n{format_timestamp(start, True)} --> {format_timestamp(end, True)}\n{text}\n\n")
    return out_path

def write_vtt(segments: List[Dict[str, Any]], out_path: Path) -> Path:
    with out_path.open("w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for seg in segments:
            start = seg.get('start', 0.0)
            end = seg.get('end', 0.0)
            text = seg.get('text', '').strip()
            f.write(f"{format_timestamp(start)} --> {format_timestamp(end)}\n{text}\n\n")
    return out_path

def gather_inputs(sources: Iterable[str]) -> List[Path]:
    files: List[Path] = []
    for s in sources:
        s_exp = os.path.expanduser(s)
        p = Path(s_exp)
        if any(ch in s for ch in "*?[]"):
            parent = p.parent if p.parent.as_posix() != "" else Path(".")
            files.extend([x for x in parent.glob(p.name) if x.suffix.lower() in SUPPORTED_EXTS])
        elif p.is_dir():
            files.extend([x for x in p.rglob("*") if x.suffix.lower() in SUPPORTED_EXTS])
        elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            files.append(p)
        else:
            console.print(f"[yellow]Přeskakuji '{s}'[/yellow]")
    
    uniq = list(dict.fromkeys([f.resolve() for f in files]))
    return uniq

def transcribe_file(audio_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    console.rule(f"[bold cyan]Zpracovávám: {audio_path.name}[/]")

    # MLX Whisper volání
    # Transcribe vrací dict s klíči 'text' a 'segments'
    try:
        console.log(f"Načítám model {MODEL_PATH} a transkribuji...")
        
        # word_timestamps=True zajistí přesnější časování, ale může být o chlup pomalejší
        result = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=MODEL_PATH,
            language=LANGUAGE,
            word_timestamps=True 
        )
    except Exception as e:
        console.print(f"[red]Chyba v MLX:[/red] {e}")
        return

    segments = result.get('segments', [])
    text_full = result.get('text', '')

    stem = audio_path.stem
    txt = out_dir / f"{stem}.txt"
    srt = out_dir / f"{stem}.srt"
    vtt = out_dir / f"{stem}.vtt"

    write_txt(segments, txt)
    write_srt(segments, srt)
    write_vtt(segments, vtt)

    console.log(f"[green]Hotovo![/green] Uloženo do: {out_dir}")

def main() -> None:
    inputs = gather_inputs(AUDIO_SOURCES)
    if not inputs:
        console.print("[red]Žádné vstupy. Uprav AUDIO_SOURCES.[/red]")
        sys.exit(1)

    for ap in inputs:
        transcribe_file(ap, Path(OUTPUT_DIR))

    console.print("[bold green]Vše hotovo.[/bold green]")

if __name__ == "__main__":
    main()