"""
各种路径
"""
import os

# Obtener ruta base del workspace (nivel GIT_HUB)
# Desde: Implementación_modificada_modelos/MM-Retinal/KeepFIT/KeepFIT-CFP/local_data/constants.py
# Subir: local_data -> KeepFIT-CFP -> KeepFIT -> MM-Retinal -> Implementación_modificada_modelos -> GIT_HUB (5 niveles)
_current_dir = os.path.dirname(os.path.abspath(__file__))
_workspace_root = os.path.abspath(os.path.join(_current_dir, "..", "..","..", "..", ".."))

# Diccionario con todos los datasets disponibles (paths absolutos)
AVAILABLE_DATASETS = {
    "DATASET5": os.path.join(_workspace_root, "Datasets_generados", "DATASET5"),
    "DATASET5_FC5_CALIDAD": os.path.join(_workspace_root, "Datasets_generados", "DATASET5_FC5_CALIDAD"),
    "DATASET_FINAL5_CLEAN": os.path.join(_workspace_root, "Datasets_generados", "DATASET_FINAL5_CLEAN"),
}

# Diccionario con paths a los CSV de cada dataset (formato FLAIR)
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

# Por defecto, usar variable de entorno o DATASET_FINAL5_CLEAN
PATH_DATASETS = get_dataset_path()
PATH_RESIZED_DATASETS = "../../Datasets/FUNDUS/Resized/"

PATH_DATAFRAME_PRETRAIN = "./local_data/dataframes/pretraining/"

PATH_DATAFRAME_TRANSFERABILITY = "./local_data/dataframes/transferability/"
PATH_DATAFRAME_TRANSFERABILITY_CLASSIFICATION = PATH_DATAFRAME_TRANSFERABILITY + "classification/"
PATH_DATAFRAME_TRANSFERABILITY_SEGMENTATION = PATH_DATAFRAME_TRANSFERABILITY + "segmentation/"

PATH_RESULTS_PRETRAIN = "./results/pretraining/"
PATH_RESULTS_TRANSFERABILITY = "./results/transferability/"
