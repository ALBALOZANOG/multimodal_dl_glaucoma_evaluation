# keepfit_model.py
import os
import sys
import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from sklearn.metrics import classification_report, confusion_matrix

# Añadir KeepFIT-CFP al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'MM-Retinal', 'KeepFIT', 'KeepFIT-CFP'))

# Intentar importar KeepFITModel. Si falla por falta de `tensorboard`, crear
# un stub mínimo para `torch.utils.tensorboard.SummaryWriter` y reintentar.
try:
    from keepfit.modeling.model import KeepFITModel
except ModuleNotFoundError as e:
    msg = str(e).lower()
    if 'tensorboard' in msg or 'torch.utils.tensorboard' in msg:
        import types as _types
        import sys as _sys

        class _DummySummaryWriter:
            def __init__(self, *args, **kwargs):
                pass
            def add_scalar(self, *a, **k):
                pass
            def add_image(self, *a, **k):
                pass
            def add_text(self, *a, **k):
                pass
            def flush(self):
                pass
            def close(self):
                pass

        # Registrar módulos simulados en sys.modules para cubrir import paths
        # Asegurarse de que los módulos tengan __spec__ no nulo para evitar
        # errores en importlib.util.find_spec (ValueError: __spec__ is None)
        import importlib.machinery as _machinery

        _tb = _types.ModuleType('tensorboard')
        _tb.__spec__ = _machinery.ModuleSpec('tensorboard', None)
        _sys.modules['tensorboard'] = _tb

        _tb_sum = _types.ModuleType('tensorboard.summary')
        _tb_sum.__spec__ = _machinery.ModuleSpec('tensorboard.summary', None)
        _sys.modules['tensorboard.summary'] = _tb_sum

        _torch_tb = _types.ModuleType('torch.utils.tensorboard')
        _torch_tb.__spec__ = _machinery.ModuleSpec('torch.utils.tensorboard', None)
        _torch_tb.SummaryWriter = _DummySummaryWriter
        _sys.modules['torch.utils.tensorboard'] = _torch_tb

        # Reintentar la importación
        from keepfit.modeling.model import KeepFITModel
    else:
        raise

from keepfit.transferability.modeling.adapters import ZeroShot


# =============================
# CONFIGURACIÓN
# =============================
CLASSES = {"NORMAL": 0, "GLAUCOMA": 1}
CLASSES_NAMES = ["NORMAL", "GLAUCOMA"]

# Valores por defecto (se pueden sobrescribir)
DEFAULT_DATASET_PATH = "DATASET_FINAL2/images"
DEFAULT_LABELS_CSV = "DATASET_FINAL2/labels_for_flair.csv"


# =============================
# ZERO-SHOT
# =============================
def zero_shot_predict(image_path, model, adapter, classes_names):
    """Run zero-shot prediction for a single image."""
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)

    # Normalizar imagen
    if np.max(image_np) > 1:
        image_np = image_np / 255.0

    # Convertir a tensor
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).float()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        features = model.vision_model(image_tensor)
        probs = adapter.zero_shot_forward(features)

    probs = probs.cpu().numpy().squeeze()
    pred_idx = np.argmax(probs)

    return classes_names[pred_idx], probs


def run_single_image(image_path, weights_path="MM-Retinal/KeepFIT/KeepFIT-CFP/checkpoints/KeepFIT (flair+MM).pth", classes_names=None):
    """Run zero-shot prediction for a single image path.

    Returns a dict with prediction and probabilities and saves a per-image json in results/per_image_single.
    """
    classes_names = classes_names or CLASSES_NAMES

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Cargar modelo
    weights_path_abs = os.path.join(os.path.dirname(__file__), weights_path)
    model = KeepFITModel(from_checkpoint=True, weights_path=weights_path_abs)
    model = model.to(device)
    model.eval()

    # Inicializar adaptador zero-shot
    adapter = ZeroShot(model, {"NORMAL": 0, "GLAUCOMA": 1})

    pred, probs = zero_shot_predict(image_path, model, adapter, classes_names)

    # Save single image JSON result
    base_dir = os.path.abspath(os.path.dirname(__file__))
    results_dir = os.path.join(base_dir, "results")
    per_image_dir = os.path.join(results_dir, "per_image_single")
    os.makedirs(per_image_dir, exist_ok=True)

    img_name = os.path.basename(image_path)
    entry = {
        "image": img_name,
        "prediction": pred,
        "probabilities": {c: float(p) for c, p in zip(classes_names, probs.tolist())}
    }
    import json
    out_path = os.path.join(per_image_dir, f"{os.path.splitext(img_name)[0]}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(entry, f, indent=2, ensure_ascii=False)

    return entry


# =============================
# FUNCIÓN PRINCIPAL
# =============================
def run_keepfit_inference(dataset_path=None, labels_csv=None, weights_path=None, experiment_type="zero-shot", lp_config=None):
    """Run KeepFIT inference (currently supports zero-shot only).
    
    Returns dict with results and evaluation metrics.
    """
    # Usar parámetros o valores por defecto
    dataset_path = dataset_path or DEFAULT_DATASET_PATH
    labels_csv = labels_csv or DEFAULT_LABELS_CSV
    weights_path = weights_path or "MM-Retinal/KeepFIT/KeepFIT-CFP/checkpoints/KeepFIT (flair+MM).pth"
    
    print(f"Tipo de experimento: {experiment_type}")
    print(f"Dataset path: {dataset_path}")
    print(f"Labels CSV: {labels_csv}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Cargar modelo
    weights_path_abs = os.path.join(os.path.dirname(__file__), weights_path)
    model = KeepFITModel(from_checkpoint=True, weights_path=weights_path_abs)
    model = model.to(device)
    model.eval()

    # Inicializar adaptador
    adapter = ZeroShot(model, CLASSES)

    # Buscar imágenes
    dataset_path_abs = os.path.join(os.path.dirname(__file__), dataset_path)
    image_files = [
        f for f in os.listdir(dataset_path_abs)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff"))
    ]

    results = []

    for img_name in tqdm(image_files):
        img_path = os.path.join(dataset_path_abs, img_name)
        
        try:
            pred, probs = zero_shot_predict(img_path, model, adapter, CLASSES_NAMES)
            results.append({
                "image": img_name,
                "prediction": pred,
                "prob_normal": float(probs[0]),
                "prob_glaucoma": float(probs[1])
            })
        except Exception as e:
            print(f"Error processing {img_name}: {e}")
            continue

    df_results = pd.DataFrame(results)

    # =============================
    # CARGA DE ETIQUETAS
    # =============================
    labels_csv_abs = os.path.join(os.path.dirname(__file__), labels_csv)
    df_labels = pd.read_csv(labels_csv_abs)

    # Normalizar nombres de columnas
    if "categories" in df_labels.columns:
        # Extraer categoría de la lista ['GLAUCOMA'] -> 'GLAUCOMA'
        def extract_category(cat_str):
            if isinstance(cat_str, str):
                cat_str = cat_str.strip("[]'\"")
            return str(cat_str).upper()
        
        df_labels["ground_truth"] = df_labels["categories"].apply(extract_category)
    elif "Etiqueta" in df_labels.columns:
        df_labels["ground_truth"] = df_labels["Etiqueta"].str.upper()
    else:
        df_labels["ground_truth"] = df_labels.iloc[:, 1].astype(str).str.upper()
    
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
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES_NAMES)

    # Guardar resultados en carpeta 'results'
    base_dir = os.path.abspath(os.path.dirname(__file__))
    results_dir = os.path.join(base_dir, "results", "keepfit")
    os.makedirs(results_dir, exist_ok=True)

    # Guardar reporte y matriz de confusión como JSON
    import json

    report_path = os.path.join(results_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    cm_path = os.path.join(results_dir, "confusion_matrix.json")
    with open(cm_path, "w", encoding="utf-8") as f:
        json.dump({"labels": CLASSES_NAMES, "matrix": cm.tolist()}, f, indent=2)

    # Guardar df_eval como CSV y JSON
    df_eval_csv = os.path.join(results_dir, "df_eval.csv")
    df_eval.to_csv(df_eval_csv, index=False)

    df_eval_json = os.path.join(results_dir, "df_eval.json")
    df_eval.to_json(df_eval_json, orient="records", force_ascii=False)

    # Guardar JSON por imagen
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
        "labels": CLASSES_NAMES,
        "results_dir": results_dir,
        "report_path": report_path,
        "df_eval_csv": df_eval_csv,
        "df_eval_json": df_eval_json
    }
