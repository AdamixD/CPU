from pathlib import Path
from pydub import AudioSegment


def convert_m4a_to_wav(source_root, target_root):
    src_path = Path(source_root)
    tgt_path = Path(target_root)

    files = list(src_path.rglob("*.m4a"))

    if not files:
        print(f"Log: No .m4a files found in {source_root}")
        return

    print(f"Log: Found {len(files)} files for conversion.")

    for m4a_file in files:
        relative_path = m4a_file.relative_to(src_path)
        wav_file_path = tgt_path / relative_path.with_suffix(".wav")
        wav_file_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            print(f"Processing: {relative_path} -> {wav_file_path.name}")

            audio = AudioSegment.from_file(m4a_file, format="m4a")
            audio.export(wav_file_path, format="wav")

        except Exception as e:
            print(f"Error: Failed to convert {m4a_file}. Details: {e}")


if __name__ == "__main__":
    source_dir = "recordings/m4a"
    target_dir = "recordings/wav"

    print("--- Starting Audio Conversion Process ---")
    convert_m4a_to_wav(source_dir, target_dir)
    print("--- Process Completed Successfully ---")
