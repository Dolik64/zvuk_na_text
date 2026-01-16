#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
from datetime import timedelta
from rich.console import Console
from rich.progress import track

from faster_whisper import WhisperModel

console = Console()

def format_timestamp(seconds: float, srt: bool = False) -> str:
    td = timedelta(seconds=max(0, seconds))
    hours, remainder = divmod(td.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = int(td.microseconds / 1000)
    hours += td.days * 24
    if srt:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"

def write_txt(segments, out_path: Path):
    with out_path.open("w", encoding="utf-8") as f:
        for seg in segments:
            f.write(seg.text.strip() + "\n")
    return out_path

def write_srt(segments, out_path: Path):
    with out_path.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start = format_timestamp(seg.start, srt=True)
            end = format_timestamp(seg.end, srt=True)
            text = seg.text.strip()
            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")
    return out_path

def write_vtt(segments, out_path: Path):
    with out_path.open("w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for seg in segments:
            start = format_timestamp(seg.start, srt=False)
            end = format_timestamp(seg.end, srt=False)
            text = seg.text.strip()
            f.write(f"{start} --> {end}\n{text}\n\n")
    return out_path

def transcribe_file(
    model_size: str,
    audio_path: Path,
    out_dir: Path,
    language: str | None,
    device: str,
    compute_type: str,
    vad: bool,
    beam_size: int,
    temperature: float,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    console.log(f"Nahrávám model '{model_size}' (device={device}, compute_type={compute_type})…")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    # Parametry VAD umí čistit ticho/šum a zlepšit segmentaci
    vad_params = {"min_speech_duration_ms": 250, "threshold": 0.5} if vad else None

    console.log(f"Transkribuji: {audio_path.name}")
    segments_iter, info = model.transcribe(
        str(audio_path),
        language=language,              # None = autodetekce; pro češtinu zadej "cs"
        vad_filter=vad,
        vad_parameters=vad_params,
        beam_size=beam_size,
        temperature=temperature,
        condition_on_previous_text=True,
    )

    segments = []
    for seg in track(segments_iter, description="Zpracovávám segmenty…"):
        segments.append(seg)

    stem = audio_path.stem
    txt_path = out_dir / f"{stem}.txt"
    srt_path = out_dir / f"{stem}.srt"
    vtt_path = out_dir / f"{stem}.vtt"

    write_txt(segments, txt_path)
    write_srt(segments, srt_path)
    write_vtt(segments, vtt_path)

    console.log(f"Jazyk: {info.language} (pravděpodobnost {info.language_probability:.2f})")
    console.log(f"Uloženo: {txt_path.name}, {srt_path.name}, {vtt_path.name} → {out_dir.resolve()}")
    return txt_path, srt_path, vtt_path

def main():
    parser = argparse.ArgumentParser(
        description="Rychlá lokální transkripce audia do textu (TXT, SRT, VTT) přes faster-whisper."
    )
    parser.add_argument("input", help="Cesta k audio/video souboru (mp3, wav, m4a, mp4…)")
    parser.add_argument("-o", "--out-dir", default="transcripts", help="Výstupní složka (default: transcripts)")
    parser.add_argument("-m", "--model", default="small",
                        help="Velikost modelu (tiny, base, small, medium, large-v3). Default: small")
    parser.add_argument("-l", "--language", default=None,
                        help="ISO kód jazyka (např. 'cs'). Pokud nezadáš, detekuje se automaticky.")
    parser.add_argument("--device", default="auto",
                        help="Zařízení: auto | cpu | cuda | metal (pokud je dostupné). Default: auto")
    parser.add_argument("--compute-type", default="int8_float16",
                        help="Výpočet: int8_float16 | int8 | float16 | float32 (dle zařízení). Default: int8_float16")
    parser.add_argument("--no-vad", action="store_true", help="Vypnout VAD filtr (segmentace ticha).")
    parser.add_argument("--beam-size", type=int, default=5, help="Beam search velikost (default: 5).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Teplota dekódování (default: 0.0).")

    args = parser.parse_args()

    audio_path = Path(args.input)
    if not audio_path.exists():
        console.print(f"[red]Soubor '{audio_path}' neexistuje.[/red]")
        raise SystemExit(1)

    out_dir = Path(args.out_dir)
    vad = not args.no_vad

    try:
        transcribe_file(
            model_size=args.model,
            audio_path=audio_path,
            out_dir=out_dir,
            language=args.language,
            device=args.device,
            compute_type=args.compute_type,
            vad=vad,
            beam_size=args.beam_size,
            temperature=args.temperature,
        )
    except Exception as e:
        console.print(f"[red]Chyba:[/red] {e}")
        raise

if __name__ == "__main__":
    main()