"""Build two CSV tables from the corpus of annotated shad recordings.

Expected folder layout::

    <root>/<provider>/<river>/<year>/<recording>.txt    annotations (one bull per line)
                                     <recording>.wav    audio (optional, gives the duration)

Recordings are named ``YYYY_MM_DD-HH_MM_SS`` (e.g. ``2019_05_21-23_24_00.txt``).
Each annotation line is ``start<TAB>end[<TAB>comment]``, with times in seconds
(Audacity label format).

Outputs, written in the output folder:

* ``recordings_data.csv``: one row per recording.
* ``bulls_data.csv``: one row per bull, linked to its recording by ``recording_id``.

Optional: if ``recordings_summary.xlsx`` is in the corpus folder, the site, the recorder
and the GPS coordinates it contains are added to ``recordings_data.csv``. Without this
file (or if it cannot be read) the script works the same, without these columns.

Usage::

    python data_scrapper.py /path/to/shad_bulls -o results

Requirements: pandas and librosa >= 0.10 (openpyxl is only needed to read the optional Excel file).
"""

import argparse
import logging
import re
from datetime import date
from pathlib import Path

import librosa
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_CORPUS_PATH = "/Volumes/MRM_DATA/MRM/clean_corpus/shad_bulls"
DEFAULT_OUTPUT_DIR = "results"

FILENAME_PATTERN = re.compile(r"(\d{4})_(\d{2})_(\d{2})-(\d{2})_(\d{2})_(\d{2})")
# Optional Excel file at the root of the corpus. Its rows are matched with the recordings
# through the provider, the river and the file name. Excel column -> column in the CSV.
METADATA_FILE = "recordings_summary.xlsx"
METADATA_COLUMNS = {
    "Site": "site",
    "Recorder": "recorder",
    "Latitude (GPS)": "latitude",
    "Longitude (GPS)": "longitude",
}

RECORDING_COLUMNS = ["id", "provider", "river", "year", "date", "time", "timestamp", "file", "duration"]
BULL_COLUMNS = ["recording_id", "start time", "end time", "duration", "comment"]


def parse_file_name(filename):
    """Return the date and start time of a recording given its file name.

    Returns None if the name does not follow the pattern or if the date does not
    exist. If only the time is impossible (e.g. 77_77_77), the recording is kept
    with time="unknown".
    """
    match = FILENAME_PATTERN.match(Path(filename).stem)
    if match is None:
        return None
    year, month, day, hour, minute, second = map(int, match.groups())
    try:
        date(year, month, day)
    except ValueError:
        return None

    date_str = f"{year:04}-{month:02}-{day:02}"
    if hour >= 24 or minute >= 60 or second >= 60:
        return {"date": date_str, "time": "unknown", "timestamp": None}
    time_str = f"{hour:02}:{minute:02}:{second:02}"
    return {"date": date_str, "time": time_str, "timestamp": pd.Timestamp(f"{date_str} {time_str}")}


def read_bulls(txt_path):
    """Read the bulls of an annotation file as a list of dictionaries.

    Empty lines and Audacity frequency lines (starting with a backslash) are
    skipped. A malformed line is reported and skipped, not the whole file.
    """
    bulls = []
    with open(txt_path, encoding="utf-8-sig", errors="replace") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line or line.startswith("\\"):
                continue
            parts = line.split("\t")
            try:
                start, end = float(parts[0]), float(parts[1])
            except (ValueError, IndexError):
                logger.warning("%s, line %d skipped: %r", txt_path.name, line_number, line)
                continue
            bulls.append(
                {
                    "start time": round(start, 2),
                    "end time": round(end, 2),
                    "duration": round(end - start, 2),
                    "comment": parts[2] if len(parts) > 2 and parts[2] else None,
                }
            )
    return bulls


def read_audio_duration(txt_path):
    """Duration in seconds of the .wav file next to the annotation file, or None."""
    wav_path = txt_path.with_suffix(".wav")
    if not wav_path.is_file():
        return None
    try:
        return librosa.get_duration(path=wav_path)  # reads the file header only
    except Exception as error:  # corrupted or unsupported audio file
        logger.warning("Cannot read %s: %s", wav_path.name, error)
        return None


def add_metadata(recordings, root):
    """Add the columns of METADATA_COLUMNS from the optional Excel file, if available."""
    metadata_path = root / METADATA_FILE
    if not metadata_path.is_file():
        logger.info("%s not found: site, recorder and GPS columns are not added.", METADATA_FILE)
        return recordings

    key_columns = ["Provider", "River", "File"]
    try:
        metadata = pd.read_excel(metadata_path)
        missing = [c for c in key_columns + list(METADATA_COLUMNS) if c not in metadata.columns]
        if missing:
            raise ValueError(f"missing column(s): {missing}")
    except Exception as error:  # unreadable file, openpyxl not installed, missing column...
        logger.warning("%s could not be used (%s): the metadata columns are not added.", METADATA_FILE, error)
        return recordings

    metadata = metadata.rename(columns={"Provider": "provider", "River": "river", **METADATA_COLUMNS})
    metadata["stem"] = metadata["File"].astype(str).map(lambda name: Path(name).stem)
    metadata = metadata[["provider", "river", "stem", *METADATA_COLUMNS.values()]]
    if metadata.duplicated(["provider", "river", "stem"]).any():
        logger.warning("%s lists some recordings twice: only the first row is used.", METADATA_FILE)
        metadata = metadata.drop_duplicates(["provider", "river", "stem"])

    recordings = recordings.assign(stem=recordings["file"].map(lambda name: Path(name).stem))
    merged = recordings.merge(metadata, on=["provider", "river", "stem"], how="left")
    unmatched = merged[METADATA_COLUMNS.values()].isna().all(axis=1).sum()
    if unmatched:
        logger.warning("%d recording(s) not found in %s.", unmatched, METADATA_FILE)
    return merged.drop(columns="stem")


def collect_data(corpus_path):
    """Go through the corpus and return the recordings and bulls tables."""
    root = Path(corpus_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Corpus folder not found: {root}")

    recordings, bulls = [], []
    for txt_path in sorted(root.rglob("*.txt")):
        relative = txt_path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):  # hidden files (e.g. macOS "._")
            continue
        if len(relative.parts) != 4:  # not in provider/river/year/
            logger.info("Ignored (not in provider/river/year folders): %s", relative)
            continue

        provider, river, year, file = relative.parts
        file_info = parse_file_name(file)
        if file_info is None:
            logger.warning("Ignored (invalid file name or date): %s", relative)
            continue
        if year != file_info["date"][:4]:
            logger.warning("%s: the year folder differs from the recording date", relative)

        recording_number = len(recordings)  # temporary id, replaced after sorting
        recordings.append(
            {
                "id": recording_number,
                "provider": provider,
                "river": river,
                "year": int(year) if year.isdigit() else year,
                **file_info,
                "file": file,
                "duration": read_audio_duration(txt_path),
            }
        )
        bulls.extend({"recording_id": recording_number, **bull} for bull in read_bulls(txt_path))

    if not recordings:
        return pd.DataFrame(columns=RECORDING_COLUMNS), pd.DataFrame(columns=BULL_COLUMNS)

    # Number the recordings in a fixed order, so that ids do not change between runs.
    recordings = pd.DataFrame(recordings).sort_values(
        ["provider", "river", "year", "date", "time", "file"], kind="stable"
    )
    new_ids = {old: new for new, old in enumerate(recordings["id"], start=1)}
    recordings["id"] = recordings["id"].map(new_ids)

    bulls = pd.DataFrame(bulls, columns=BULL_COLUMNS)
    bulls["recording_id"] = bulls["recording_id"].map(new_ids)
    bulls = bulls.sort_values(["recording_id", "start time"], kind="stable")

    recordings = add_metadata(recordings[RECORDING_COLUMNS], root)
    return recordings.reset_index(drop=True), bulls.reset_index(drop=True)


def main(corpus_path=DEFAULT_CORPUS_PATH, output_dir=DEFAULT_OUTPUT_DIR):
    recordings, bulls = collect_data(corpus_path)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    recordings.to_csv(output / "recordings_data.csv", index=False)
    bulls.to_csv(output / "bulls_data.csv", index=False)

    print(f"{len(recordings)} recordings, {len(bulls)} bulls, "
          f"{recordings['duration'].sum() / 3600:.1f} h of audio. Saved in '{output}'.")
    print(f"Recordings without a readable .wav (duration unknown): {recordings['duration'].isna().sum()}")
    print(f"Recordings with an unreadable start time: {(recordings['time'] == 'unknown').sum()}")
    if "latitude" in recordings:
        print(f"Recordings with GPS coordinates (from {METADATA_FILE}): {recordings['latitude'].notna().sum()}")
    return recordings, bulls


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build the recordings and bulls tables.")
    parser.add_argument("corpus", nargs="?", default=DEFAULT_CORPUS_PATH, help="corpus folder")
    parser.add_argument("-o", "--output-dir", default=DEFAULT_OUTPUT_DIR, help="output folder")
    args = parser.parse_args()
    main(args.corpus, args.output_dir)
