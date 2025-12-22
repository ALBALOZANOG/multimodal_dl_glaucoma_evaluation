# flair_model.py
"""
Módulo para ejecutar inferencia con FLAIR desde AA_EVALUACIÓN
(Versión adaptada para estar a nivel de AA_EVALUACIÓN)
"""
import os
import sys
import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from sklearn.metrics import classification_report, confusion_matrix

# Añadir FLAIR_MODEL al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'FLAIR_MODEL'))

try:
    from flair import FLAIRModel
except ImportError:
    # Alternativa: intentar importar desde FLAIR_MODEL
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'FLAIR_MODEL', 'flair'))
    from modeling.model import FLAIRModel


# =============================
# CONFIGURACIÓN
# =============================
CLASSES = ["normal", "glaucoma"]

# Valores por defecto (se pueden sobrescribir)
DEFAULT_DATASET_PATH = "DATASET_FINAL2/images"
DEFAULT_LABELS_CSV = "DATASET_FINAL2/labels.csv"


# =============================
# ZERO-SHOT
# =============================
def zero_shot_predict(image_path, model, classes):
    """Realizar predicción zero-shot para una imagen."""
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)

    with torch.no_grad():
        probs, _ = model(image_np, classes)

    probs = np.array(probs).squeeze()
    pred_idx = np.argmax(probs)

    return classes[pred_idx], probs


def run_single_image(image_path, classes=None):
    """Run zero-shot prediction for a single image path.

    Returns a dict with prediction and probabilities and saves a per-image json in results/per_image_single.
    """
    classes = classes or CLASSES

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FLAIRModel.from_pretrained("jusiro2/FLAIR")
    model = model.to(device)
    model.eval()

    pred, probs = zero_shot_predict(image_path, model, classes)

    # Save single image JSON result
    base_dir = os.path.abspath(os.path.dirname(__file__))
    results_dir = os.path.join(base_dir, "results", "flair")
    per_image_dir = os.path.join(results_dir, "per_image_single")
    os.makedirs(per_image_dir, exist_ok=True)

    img_name = os.path.basename(image_path)
    entry = {
        "image": img_name,
        "prediction": pred,
        "probabilities": {c: float(p) for c, p in zip(classes, probs.tolist())}
    }
    import json
    out_path = os.path.join(per_image_dir, f"{os.path.splitext(img_name)[0]}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(entry, f, indent=2, ensure_ascii=False)

    return entry


# =============================
# FUNCIÓN PRINCIPAL
# =============================
def run_flair_inference(dataset_path=None, labels_csv=None, experiment_type="zero-shot", lp_config=None):
    """Ejecutar inferencia con FLAIR desde AA_EVALUACIÓN.
    
    Args:
        dataset_path: Ruta al dataset (relativa a AA_EVALUACIÓN)
        labels_csv: Ruta al CSV de etiquetas
        experiment_type: "zero-shot" o "linear-probe"
        lp_config: Configuración para linear-probe
        
    Returns:
        Dict con resultados y métricas
    """
    # Usar parámetros o valores por defecto
    dataset_path = dataset_path or DEFAULT_DATASET_PATH
    labels_csv = labels_csv or DEFAULT_LABELS_CSV
    
    print(f"Tipo de experimento: {experiment_type}")
    if experiment_type == "linear-probe" and lp_config:
        print(f"   Train: {lp_config['train_percentage']}% | Test: {lp_config['test_percentage']}%")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = FLAIRModel.from_pretrained("jusiro2/FLAIR")
    model = model.to(device)
    model.eval()

    # Resolver rutas absolutas desde AA_EVALUACIÓN
    base_dir = os.path.dirname(__file__)
    dataset_path_abs = os.path.join(base_dir, dataset_path)
    labels_csv_abs = os.path.join(base_dir, labels_csv)

    print(f"Dataset path: {dataset_path_abs}")
    print(f"Labels CSV: {labels_csv_abs}")

    image_files = [
        f for f in os.listdir(dataset_path_abs)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff"))
    ]

    results = []

    for img_name in tqdm(image_files, desc="Procesando imágenes"):
        img_path = os.path.join(dataset_path_abs, img_name)

        try:
            pred, probs = zero_shot_predict(
                img_path,
                model,
                CLASSES
            )

            results.append({
                "image": img_name,
                "prediction": pred,
                "prob_normal": float(probs[0]),
                "prob_glaucoma": float(probs[1])
            })
        except Exception as e:
            print(f"Error procesando {img_name}: {e}")
            continue

    df_results = pd.DataFrame(results)

    # =============================
    # CARGA DE ETIQUETAS
    # =============================
    df_labels = pd.read_csv(labels_csv_abs)

    # Usar columna 'categories' (o la que exista)
    if "categories" in df_labels.columns:
        # Normalizar a minúsculas y limpiar
        def extract_label(cat_str):
            if isinstance(cat_str, str):
                cat_str = cat_str.strip("[]'\"")
            return str(cat_str).lower()
        
        df_labels["ground_truth"] = df_labels["categories"].apply(extract_label)
    elif "Etiqueta" in df_labels.columns:
        df_labels["ground_truth"] = df_labels["Etiqueta"].str.lower()
    else:
        # Si ninguna de las anteriores existe, usar la segunda columna por defecto
        df_labels["ground_truth"] = df_labels.iloc[:, 1].astype(str).str.lower()
    
    # Asegurar que 'image' sea la primera columna
    if "image" not in df_labels.columns:
        df_labels.rename(columns={df_labels.columns[0]: "image"}, inplace=True)

    df_eval = pd.merge(
        df_results,
        df_labels[["image", "ground_truth"]],
        on="image",
        how="inner"
    )

    df_errors = df_eval[df_eval["ground_truth"] != df_eval["prediction"]]

    # =============================
    # MÉTRICAS
    # =============================
    y_true = df_eval["ground_truth"]
    y_pred = df_eval["prediction"]

    report = classification_report(y_true, y_pred, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)

    # Guardar resultados en carpeta 'results/flair'
    results_dir = os.path.join(base_dir, "results", "flair")
    os.makedirs(results_dir, exist_ok=True)

    # Guardar reporte y matriz de confusión como JSON
    import json

    report_path = os.path.join(results_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    cm_path = os.path.join(results_dir, "confusion_matrix.json")
    with open(cm_path, "w", encoding="utf-8") as f:
        json.dump({"labels": CLASSES, "matrix": cm.tolist()}, f, indent=2)

    # Guardar df_eval como CSV y JSON
    df_eval_csv = os.path.join(results_dir, "df_eval.csv")
    df_eval.to_csv(df_eval_csv, index=False)

    df_eval_json = os.path.join(results_dir, "df_eval.json")
    df_eval.to_json(df_eval_json, orient="records", force_ascii=False)

    # Guardar JSON por imagen (predicción + probabilidades + ground_truth si existe)
    per_image_dir = os.path.join(results_dir, "per_image")
    os.makedirs(per_image_dir, exist_ok=True)
    for _, row in df_eval.iterrows():
        img_name = row["image"]
        entry = {
            "image": img_name,
            "prediction": row.get("prediction"),
            "prob_normal": float(row.get("prob_normal", None)) if pd.notna(row.get("prob_normal", None)) else None,
            "prob_glaucoma": float(row.get("prob_glaucoma", None)) if pd.notna(row.get("prob_glaucoma", None)) else None,
            "ground_truth": row.get("ground_truth")
        }
        img_json_path = os.path.join(per_image_dir, f"{os.path.splitext(img_name)[0]}.json")
        with open(img_json_path, "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=2, ensure_ascii=False)

    return {
        "df_eval": df_eval,
        "df_errors": df_errors,
        "report": report,
        "confusion_matrix": cm,
        "labels": CLASSES,
        "results_dir": results_dir,
        "report_path": report_path,
        "df_eval_csv": df_eval_csv,
        "df_eval_json": df_eval_json
    }
