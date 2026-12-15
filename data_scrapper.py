import os
import pandas as pd
import re
import yaml
from mutagen.wave import WAVE

verbose = True

AUDIO_FILES_PATH = "/Volumes/MRM_DATA/MRM/clean_corpus/shad_bulls"

def parse_txt_file(file_path):
    """Extrait les segments depuis un fichier texte."""
    data = []
    with open(file_path, "r") as file:
        for line in file:
            parts = line.strip().split("\t")
            if len(parts) > 1:
                data.append(
                    {
                        "start time": round(float(parts[0]), 2),
                        "end time": round(float(parts[1]), 2),
                        "duration": round(float(parts[1]) - float(parts[0]), 2),
                        "comment": parts[2] if len(parts) > 2 else None,
                    }
                )
    return data


def extract_file_info(filename):
    """Extrait la date et l'heure d'un fichier à partir de son nom."""
    match = re.match(
        r"(\d{4})_(\d{2})_(\d{2})-(\d{2})_(\d{2})_(\d{2})", filename.replace(".txt", "")
    )
    if match:
        year, month, day, hour, minute, second = map(int, match.groups())
        date_str = f"{year:04}-{month:02}-{day:02}"
        if hour >= 24 or minute >= 60 or second >= 60:
            return {
                "date": date_str,
                "heure": "unknown",
                "timestamp": "invalid",
            }
        time_str = f"{hour:02}:{minute:02}:{second:02}"
        try:
            timestamp = pd.Timestamp(f"{date_str}T{time_str}")
        except ValueError:
            # Date impossible (mois 13, 30 février, etc.)
            return {"date": date_str, "heure": time_str, "timestamp": "invalid"}
        return {"date": date_str, "heure": time_str, "timestamp": timestamp}
    print(f"Nom de fichier non conforme : {filename}")

    return {"date": "invalide", "heure": "invalide", "timestamp": "invalide"}


def get_audio_duration(input_file):
    """Retourne la durée d'un fichier WAV en secondes."""
    try:
        if os.path.isfile(input_file) and input_file.lower().endswith(".wav"):
            return WAVE(input_file).info.length
    except Exception as e:
        print(f"Impossible de lire {input_file}: {e}")
    return None


def collect_data(root_path):
    """Parcourt les dossiers et collecte les métadonnées."""
    recordings_data, bulls_data, invalid_files = [], [], []
    for region in filter(
        lambda d: os.path.isdir(os.path.join(root_path, d)), os.listdir(root_path)
    ):
        region_path = os.path.join(root_path, region)
        for year in filter(
            lambda d: os.path.isdir(os.path.join(region_path, d)),
            os.listdir(region_path),
        ):
            year_path = os.path.join(region_path, year)
            for river in filter(
                lambda d: os.path.isdir(os.path.join(year_path, d)),
                os.listdir(year_path),
            ):
                river_path = os.path.join(year_path, river)
                for file in filter(
                    lambda f: f.endswith(".txt") and not f.startswith("."),
                    os.listdir(river_path),
                ):
                    file_info = extract_file_info(file)
                    if file_info["date"] == "invalide":
                        invalid_files.append(file)
                        continue

                    txt_path = os.path.join(river_path, file)
                    audio_file = (
                        os.path.join(river_path, file.replace(".txt", ".wav"))
                        if os.path.exists(
                            os.path.join(river_path, file.replace(".txt", ".wav"))
                        )
                        else None
                    )
                    audio_duration = (
                        get_audio_duration(audio_file) if audio_file else None
                    )

                    try:
                        segments = parse_txt_file(txt_path)
                        recording_id = len(recordings_data) + 1
                        recordings_data.append(
                            {
                                "id": recording_id,
                                "provider": region,
                                "site": river,
                                "date": file_info["date"],
                                "time": file_info["heure"],
                                "timestamp": file_info["timestamp"],
                                "file": file,
                                "duration": audio_duration,
                            }
                        )
                        for segment in segments:
                            segment.update(
                                {
                                    "recording_id": recording_id,
                                    "provider": region,
                                    "site": river,
                                    "date": file_info["date"],
                                    "time": file_info["heure"],
                                    "timestamp": file_info["timestamp"],
                                    "file": file,
                                }
                            )
                            bulls_data.append(segment)
                    except Exception as e:
                        print(f"Erreur lors de l'analyse de {txt_path}: {e}")

    if invalid_files:
        print(f"Fichiers invalides : {invalid_files}")
    if verbose:
        print("Number of recordings found: ", len(recordings_data))

    recordings_df = pd.DataFrame(recordings_data)
    bulls_df = pd.DataFrame(bulls_data)

    if recordings_df.empty:
        return recordings_df, bulls_df

    # Ordre des providers : par ordre d'apparition (groupés, non alphabétique)
    provider_order = {p: i for i, p in enumerate(recordings_df["provider"].unique())}
    recordings_df["_provider_sort"] = recordings_df["provider"].map(provider_order)

    # Tri par provider (groupé), puis site, puis date, puis heure
    recordings_df = recordings_df.sort_values(
        ["_provider_sort", "site", "date", "time", "file"], kind="stable"
    ).drop(columns="_provider_sort")

    # Réattribution des id pour qu'ils suivent le nouvel ordre,
    # et mise à jour de recording_id dans bulls_df
    id_map = {old: new for new, old in enumerate(recordings_df["id"], start=1)}
    recordings_df["id"] = recordings_df["id"].map(id_map)
    recordings_df = recordings_df.reset_index(drop=True)

    if not bulls_df.empty:
        bulls_df["recording_id"] = bulls_df["recording_id"].map(id_map)
        bulls_df = bulls_df.sort_values(
            ["recording_id", "start time"], kind="stable"
        ).reset_index(drop=True)

    return recordings_df, bulls_df


def main():
    """Start of the script"""
    root_path = AUDIO_FILES_PATH
    recordings_df, bulls_df = collect_data(root_path)
    recordings_df.to_csv("data_stats/recordings_data.csv", index=False)
    bulls_df[
        ["recording_id", "start time", "end time", "duration", "comment"]
    ].to_csv("data_stats/bulls_data.csv", index=False)
    print(
        "Process finished. Results have been saved in the folder 'results'."
    )
    return recordings_df, bulls_df


if __name__ == "__main__":
    
    main()
