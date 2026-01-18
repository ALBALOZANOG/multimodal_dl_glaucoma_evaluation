"""
This script contains relative or absolute paths for local data
(i.e. dataframes for pretraining/transferability, data paths,
 and results paths)
"""
import os

_current_dir = os.path.dirname(os.path.abspath(__file__))
_workspace_root = os.path.abspath(os.path.join(_current_dir, "..", "..", ".."))

AVAILABLE_DATASETS = {
    "DATASET5": os.path.join(_workspace_root, "Datasets_generados", "DATASET5"),
    "DATASET5_FC5_CALIDAD": os.path.join(_workspace_root, "Datasets_generados", "DATASET5_FC5_CALIDAD"),
    "DATASET_FINAL5_CLEAN": os.path.join(_workspace_root, "Datasets_generados", "DATASET_FINAL5_CLEAN"),
}

CSV_PATHS = {
    "DATASET5": os.path.join(_workspace_root, "Datasets_generados", "DATASET5", "labels.csv"),
    "DATASET5_FC5_CALIDAD": os.path.join(_workspace_root, "Datasets_generados", "DATASET5_FC5_CALIDAD", "labels.csv"),
    "DATASET_FINAL5_CLEAN": os.path.join(_workspace_root, "Datasets_generados", "DATASET_FINAL5_CLEAN", "labels.csv"),
}
def get_dataset_path(dataset_name=None):
    """
    Obtiene el path del dataset seleccionado.
    Primero intenta desde variable de entorno, luego desde parámetro.
    """
    selected = dataset_name or os.environ.get("ACTIVE_DATASET", "DATASET_FINAL5_CLEAN")
    path = AVAILABLE_DATASETS.get(selected, AVAILABLE_DATASETS["DATASET_FINAL5_CLEAN"])
    return path

def get_csv_path(dataset_name=None):
    """
    Obtiene el path del CSV (labels_for_flair.csv) del dataset seleccionado.
    Primero intenta desde variable de entorno, luego desde parámetro.
    """
    selected = dataset_name or os.environ.get("ACTIVE_DATASET", "DATASET_FINAL5_CLEAN")
    return CSV_PATHS.get(selected, CSV_PATHS["DATASET_FINAL5_CLEAN"])

# Path with datasets (usa variable de entorno establecida desde Streamlit)
PATH_DATASETS = get_dataset_path()

# Path with pretraining and transferability dataframes
PATH_DATAFRAME_PRETRAIN = "./local_data/dataframes/pretraining/"
PATH_DATAFRAME_TRANSFERABILITY = "./local_data/dataframes/transferability/"
PATH_DATAFRAME_TRANSFERABILITY_CLASSIFICATION = PATH_DATAFRAME_TRANSFERABILITY + "classification/"
PATH_DATAFRAME_TRANSFERABILITY_SEGMENTATION = PATH_DATAFRAME_TRANSFERABILITY + "segmentation/"

# Paths for results
PATH_RESULTS_PRETRAIN = "./local_data/results/pretraining/"
PATH_RESULTS_TRANSFERABILITY = "./local_data/results/transferability/"

