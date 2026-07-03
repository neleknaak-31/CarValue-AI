from pathlib import Path
import shutil
import pandas as pd
import kagglehub


def download_dataset():
    """
    Lädt den Datensatz über KaggleHub herunter und kopiert die CSV-Datei
    in den data/-Ordner des Projekts.
    """

    dataset_path = Path(
        kagglehub.dataset_download("wspirat/germany-used-cars-dataset-2023")
    )

    project_root = Path(__file__).resolve().parent.parent
    data_folder = project_root / "data"
    data_folder.mkdir(exist_ok=True)

    csv_files = list(dataset_path.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("Keine CSV-Datei gefunden.")

    source = csv_files[0]
    destination = data_folder / source.name

    shutil.copy(source, destination)

    print(f"Datensatz gespeichert unter:\n{destination}")

    return destination


def load_dataset():
    project_root = Path(__file__).resolve().parent.parent
    data_folder = project_root / "data"

    csv_files = list(data_folder.glob("*.csv"))

    if not csv_files:
        csv_path = download_dataset()
    else:
        csv_path = csv_files[0]

    df = pd.read_csv(csv_path)

    return df


if __name__ == "__main__":

    df = load_dataset()

    print("\n========== ERSTE 5 ZEILEN ==========\n")
    print(df.head())

    print("\n========== DATENSTRUKTUR ==========\n")
    print(df.info())

    print("\n========== DATENSATZ ==========\n")
    print(df.shape)