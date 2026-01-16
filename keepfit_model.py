"""
Módulo unificado para ejecutar experimentos con KeepFIT desde AA_EVALUACIÓN
Soporta: zero-shot, linear-probe, fine-tuning
Interfaz paralela con flair_model.py
"""
import os
import sys
import subprocess
import json
import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'Implementación_modificada_modelos', 'MM-Retinal', 'KeepFIT', 'KeepFIT-CFP'))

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
MODEL_NAME = "KeepFIT"

# Valores por defecto (se pueden sobrescribir)
DEFAULT_DATASET_PATH = "Datasets_generados/DATASET_FINAL5_CLEAN/images"
DEFAULT_LABELS_CSV = "Datasets_generados/DATASET_FINAL5_CLEAN/labels_for_flair.csv"
DEFAULT_WEIGHTS_PATH = "./checkpoints/KeepFIT (flair+MM).pth"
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
# FUNCIÓN PRINCIPAL UNIFICADA
# =============================
def run_experiment(experiment_name, dataset_name, experiment_type="zero-shot", 
                   train_percentage=80, test_percentage=20, folds=5,
                   load_weights=True, domain_knowledge=False, 
                   project_features=False, norm_features=False,
                   epochs=50, lr=1e-4, patience=10, update_bn=True, 
                   save_best=True, method="FT_last",
                   weights_path=None, data_root_path=None,
                   shots_per_class=None):
    """
    Función unificada para ejecutar experimentos con KeepFIT.
    Interfaz paralela con flair_model.py
    
    Args:
        experiment_name: Nombre del experimento (ej: "PRUEBA_MM")
        dataset_name: Nombre del dataset (ej: "DATASET5")
        experiment_type: "zero-shot", "few-shot", "linear-probe", o "fine-tuning"
        train_percentage: Porcentaje de datos para entrenamiento (0-100)
        test_percentage: Porcentaje de datos para test (0-100)
        folds: Número de folds para cross-validation
        load_weights: Cargar pesos pre-entrenados
        domain_knowledge: Usar conocimiento de dominio
        project_features: Proyectar características
        norm_features: Normalizar características
        epochs: Épocas de entrenamiento (solo fine-tuning)
        lr: Learning rate (solo fine-tuning)
        patience: Paciencia para early stopping (solo fine-tuning)
        update_bn: Actualizar BatchNorm (solo fine-tuning)
        save_best: Guardar mejor modelo (solo fine-tuning)
        method: Método de fine-tuning: "FT", "FT_last", "FT_bn_last" (solo fine-tuning)
        weights_path: Ruta a los pesos del modelo (relativa a KeepFIT-CFP)
        data_root_path: Ruta al directorio del dataset (opcional)
        shots_per_class: Número de ejemplos por clase para few-shot (solo few-shot)
        
    Nota: Parámetros ClipAdapter hardcoded (epochs=40, lr=0.001, ratio=0.2, reduction=4)
        
    Returns:
        dict: Resultados del experimento con métricas y paths
    """
    base_dir = os.path.dirname(__file__)
    keepfit_dir = os.path.join(base_dir, "Implementación_modificada_modelos", "MM-Retinal", "KeepFIT", "KeepFIT-CFP")
    
    # Usar weights_path por defecto si no se proporciona
    if weights_path is None:
        weights_path = DEFAULT_WEIGHTS_PATH
    
    # Configurar método según tipo de experimento
    if experiment_type == "zero-shot":
        method_arg = "zero_shot"
        shots_train = "0%"
        shots_test = "100%"
        folds = 1
        domain_knowledge = True
        project_features = True
        # norm_features se respeta (configurable desde la app)
    elif experiment_type == "few-shot":
        method_arg = "clipAdapter"
        # Para few-shot: entrenar con N shots, evaluar en el resto
        # Orden de split en KeepFIT: TEST → TRAIN → VAL
        # Estrategia: test=90% para evaluación, train=N shots absolutos
        shots_per_class_val = shots_per_class if shots_per_class else 10
        # Split: test=80% (para evaluar), train=N shots, resto no usado
        shots_test = "80%"  # 80% del dataset para evaluación
        shots_train = str(shots_per_class_val)  # Número absoluto de shots
        domain_knowledge = True
        project_features = True
        # norm_features se respeta (configurable desde la app)
    elif experiment_type == "linear-probe":
        method_arg = "lp"
        shots_train = f"{train_percentage}%"
        shots_test = f"{test_percentage}%"
    else:  # fine-tuning
        method_arg = method
        shots_train = f"{train_percentage}%"
        shots_test = f"{test_percentage}%"
    
    # Construir comando
    cmd = [
        sys.executable,
        "main_transferability.py",
        "--experiment", experiment_name,
        "--method", method_arg,
        "--load_weights", str(load_weights),
        "--domain_knowledge", str(domain_knowledge),
        "--shots_train", shots_train,
        "--shots_val", "0%",  # No usar validación split (se usa cross-validation con folds)
        "--shots_test", shots_test,
        "--project_features", str(project_features),
        "--norm_features", str(norm_features),
        "--folds", str(folds),
        "--weights_path", weights_path,
    ]
    
    # Agregar data_root_path si se especifica
    if data_root_path:
        cmd += ["--data_root_path", data_root_path]
    
    # Agregar parámetros específicos de fine-tuning
    if experiment_type == "fine-tuning":
        cmd += [
            "--epochs", str(epochs),
            "--lr", str(lr),
            "--patience", str(patience),
            "--update_bn", str(update_bn),
            "--save_best", str(save_best),
        ]
    
    # Agregar parámetros específicos de few-shot (ClipAdapter)
    # Nota: KeepFIT usa parámetros hardcoded en adapters.py para ClipAdapter:
    # - epochs=40, lr=0.001, ratio=0.2 (líneas similares a FLAIR)
    # Estos valores están en el código del adaptador y no se pasan por CLI
    # Si se quisiera personalizar, habría que modificar keepfit/transferability/modeling/adapters.py
    if experiment_type == "few-shot":
        # Los parámetros del adaptador están hardcoded en KeepFIT:
        # - adapter_epochs: 40 
        # - adapter_lr: 0.001
        # - adapter_ratio: 0.2
        # Para mantener consistencia con el paper original, se usan estos valores
        pass
    
    # Ejecutar comando
    print(f"[{MODEL_NAME}] Ejecutando {experiment_type} en {dataset_name}...")
    print(f"[{MODEL_NAME}] Comando: {' '.join(cmd)}")
    
    try:
        # Usar Popen para streaming de output en tiempo real
        import streamlit as st
        
        # Mostrar comando en la interfaz
        st.code(f"Ejecutando comando:\n{' '.join(cmd)}", language="bash")
        
        # Crear contenedor para output en tiempo real
        output_container = st.empty()
        output_lines = []
        
        process = subprocess.Popen(
            cmd,
            cwd=keepfit_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        # Leer output línea por línea
        for line in process.stdout:
            output_lines.append(line.rstrip())
            # Mostrar últimas 50 líneas
            output_container.code('\n'.join(output_lines[-50:]))
        
        # Esperar a que termine el proceso
        return_code = process.wait()
        
        if return_code != 0:
            print(f"[{MODEL_NAME}] Error: proceso terminó con código {return_code}")
            return {
                "success": False,
                "model": MODEL_NAME,
                "error": f"Proceso terminó con código {return_code}",
                "stdout": '\n'.join(output_lines),
                "stderr": ""
            }
        
        print(f"[{MODEL_NAME}] Ejecución completada exitosamente")
        
        # Buscar archivo de métricas generado
        results_dir = os.path.join(keepfit_dir, "results", "transferability")
        metrics_file = find_latest_metrics_file(results_dir)
        
        if metrics_file:
            with open(metrics_file, 'r', encoding='utf-8') as f:
                metrics = json.load(f)
            
            # Agregar dataset al archivo metrics.json si no existe
            if 'dataset' not in metrics:
                metrics['dataset'] = dataset_name
                # Guardar el archivo actualizado
                with open(metrics_file, 'w', encoding='utf-8') as f:
                    json.dump(metrics, f, indent=2)
            
            # IMPORTANTE: Renombrar carpeta con timestamp para evitar sobrescritura en múltiples datasets
            experiment_folder = os.path.dirname(metrics_file)
            folder_name = os.path.basename(experiment_folder)
            
            # Solo renombrar si no tiene ya timestamp (evitar renombrar múltiples veces)
            if not any(char.isdigit() for char in folder_name[-20:]):
                from datetime import datetime
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                new_folder_name = f"{folder_name}_{timestamp}"
                new_folder_path = os.path.join(os.path.dirname(experiment_folder), new_folder_name)
                
                try:
                    os.rename(experiment_folder, new_folder_path)
                    print(f"[{MODEL_NAME}] Carpeta renombrada: {new_folder_name}")
                    # Actualizar ruta de metrics_file
                    metrics_file = os.path.join(new_folder_path, os.path.basename(metrics_file))
                except Exception as e:
                    print(f"[{MODEL_NAME}] Advertencia: No se pudo renombrar carpeta: {e}")
            
            return {
                "success": True,
                "model": MODEL_NAME,
                "experiment_type": experiment_type,
                "dataset": dataset_name,
                "metrics": metrics,
                "metrics_file": metrics_file,
                "stdout": '\n'.join(output_lines),
                "stderr": ""
            }
        else:
            return {
                "success": False,
                "model": MODEL_NAME,
                "error": "No se encontró archivo de métricas",
                "stdout": '\n'.join(output_lines),
                "stderr": ""
            }
            
    except Exception as e:
        print(f"[{MODEL_NAME}] Error en ejecución: {e}")
        return {
            "success": False,
            "model": MODEL_NAME,
            "error": str(e),
            "stdout": '\n'.join(output_lines) if 'output_lines' in locals() else "",
            "stderr": str(e)
        }


def find_latest_metrics_file(results_dir):
    """Encuentra el archivo de métricas más reciente en el directorio de resultados."""
    if not os.path.exists(results_dir):
        return None
    
    metrics_files = []
    for root, dirs, files in os.walk(results_dir):
        for file in files:
            # Buscar tanto metrics.json como metrics_*.json
            if file == "metrics.json" or (file.startswith("metrics_") and file.endswith(".json")):
                full_path = os.path.join(root, file)
                metrics_files.append(full_path)
    
    if metrics_files:
        return max(metrics_files, key=os.path.getmtime)
    return None


# =============================
# FUNCIONES LEGACY (mantener compatibilidad hacia atrás)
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
