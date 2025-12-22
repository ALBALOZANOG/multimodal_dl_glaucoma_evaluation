# AA_EVALUACIÓN/app_integrado.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import sys
import subprocess
import numpy as np
import hashlib


# =============================
# Config
# =============================
st.set_page_config(page_title="FLAIR & KeepFIT Retinal", layout="wide")
st.markdown("<h1 style='text-align: center; color: #1f77b4;'>Retinal Image Classification</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #666;'>Evaluación integrada con FLAIR y KeepFIT</p>", unsafe_allow_html=True)
st.markdown("---")


# =============================
# Sidebar
# =============================
st.sidebar.header("Configuración Principal")
model_choice = st.sidebar.radio("Modelo a usar", ["FLAIR", "KeepFIT"]) 
experiment_type = st.sidebar.radio("Tipo de experimento", ["zero-shot", "linear-probe", "fine-tuning"]) 
dataset_choice = st.sidebar.selectbox("Dataset", ["DATASET_FINAL2", "DATASET_SIN_ATIPICOS"]) 

lp_config = {}
ft_config = {}

if experiment_type == "linear-probe":
    st.sidebar.markdown("**Parámetros Linear Probe:**")
    train_pct = st.sidebar.slider("Train ← → Test", 1, 99, 80)
    lp_config["train_percentage"] = train_pct
    lp_config["test_percentage"] = 100 - train_pct
    lp_config["folds"] = st.sidebar.number_input("Folds (LP)", 1, 20, 5)
    # Opciones adicionales
    st.sidebar.markdown("**Opciones adicionales:**")
    lp_config["load_weights"] = st.sidebar.checkbox("Cargar pesos pre-entrenados", value=True)
    lp_config["project_features"] = st.sidebar.checkbox("Proyectar características", value=False)
    lp_config["norm_features"] = st.sidebar.checkbox("Normalizar características", value=False)
elif experiment_type == "fine-tuning":
    st.sidebar.markdown("**Parámetros Fine-Tuning:**")
    st.sidebar.info("💡 Con 4000 imágenes puedes usar FT_last o FT completo")
    ft_config["method"] = st.sidebar.selectbox(
        "Estrategia",
        ["FT_bn_last", "FT_last", "FT"],
        help="FT_bn_last: solo BatchNorm último bloque (conservador)\n"
             "FT_last: todo el último bloque (recomendado)\n"
             "FT: full fine-tuning (más potente pero riesgo overfitting)"
    )
    train_pct = st.sidebar.slider("Train ← → Test", 1, 99, 80)
    ft_config["train_percentage"] = train_pct
    ft_config["test_percentage"] = 100 - train_pct
    ft_config["folds"] = st.sidebar.number_input("Folds (FT)", 1, 10, 5)
    ft_config["epochs"] = st.sidebar.slider("Épocas", 10, 200, 50)
    ft_config["lr"] = st.sidebar.select_slider(
        "Learning Rate",
        options=[1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3],
        value=1e-4 if ft_config["method"] != "FT" else 1e-5
    )
    ft_config["patience"] = st.sidebar.number_input("Early Stopping Patience", 5, 50, 10)
    st.sidebar.markdown("**Opciones adicionales:**")
    ft_config["load_weights"] = st.sidebar.checkbox("Cargar pesos pre-entrenados", value=True)
    ft_config["update_bn"] = st.sidebar.checkbox("Actualizar BatchNorm", value=True)
    ft_config["save_best"] = st.sidebar.checkbox("Guardar mejor modelo", value=True)


# =============================
# Helpers
# =============================

def run_and_stream(cmd, cwd=None, total_folds=None):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=cwd, text=True)
    out = st.empty()
    lines = []
    try:
        for line in p.stdout:
            lines.append(line.rstrip('\n'))
            out.code('\n'.join(lines[-200:]))
        p.wait()
    except Exception:
        p.kill(); raise
    return p.returncode, lines


def calculate_csv_hash(csv_path):
    if not os.path.isfile(csv_path):
        return ""
    h = hashlib.md5()
    with open(csv_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def build_experiment_folder_name(model_choice, experiment_name, method, shots_train, shots_test,
                                 load_weights, domain_knowledge, project_features, norm_features,
                                 dataset_choice, csv_hash):
    parts = [experiment_name, model_choice, f"method_{method}", f"shots_train_{shots_train}", f"shots_test_{shots_test}",
             f"load_{int(bool(load_weights))}", f"domain_{int(bool(domain_knowledge))}", f"proj_{int(bool(project_features))}",
             f"norm_{int(bool(norm_features))}", f"dataset_{dataset_choice}"]
    if csv_hash:
        parts.append(f"csv_{csv_hash}")
    return "_".join(parts)


def find_cached_results(results_root, expected_prefix):
    if not os.path.isdir(results_root):
        return None, False
    for d in sorted(os.listdir(results_root), reverse=True):
        if d.startswith(expected_prefix):
            p = os.path.join(results_root, d)
            if os.path.isdir(p):
                return p, True
    return None, False


# =============================
# Clasificación UI
# =============================

def classification_ui():
    st.markdown("<h2 style='color: #1f77b4;'>Clasificación</h2>", unsafe_allow_html=True)
    base_dir = os.path.dirname(__file__)
    csv_map = {
        "DATASET_FINAL2": os.path.join(base_dir, "DATASET_FINAL2", "labels_for_flair.csv"),
        "DATASET_SIN_ATIPICOS": os.path.join(base_dir, "DATASET_SIN_ATIPICOS", "labels_for_flair.csv"),
    }
    selected_csv = csv_map.get(dataset_choice)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"<div style='background-color: #f0f8ff; padding: 12px; border-radius: 6px; border-left: 4px solid #1f77b4;'><b>Dataset:</b> {dataset_choice}</div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div style='background-color: #f5f5f5; padding: 12px; border-radius: 6px;'><small>{selected_csv}</small></div>", unsafe_allow_html=True)
    st.markdown("---")

    # precompute csv hash for dataset identification
    csv_hash = calculate_csv_hash(selected_csv)

    # Initialize session state for execution
    if 'executing' not in st.session_state:
        st.session_state.executing = False
    
    button_label = f"Ejecutar {model_choice} {experiment_type.upper()}"
    col_btn, col_space = st.columns([1, 4])
    with col_btn:
        run_clicked = st.button(button_label, key="run_button", use_container_width=True, disabled=st.session_state.executing)
    
    if run_clicked and not st.session_state.executing:
        st.session_state.executing = True
        st.rerun()  # Recargar para mostrar estado de ejecución
    
    if st.session_state.executing:
        with st.spinner("Ejecutando experimento..."):
            try:
                # Track computation time
                import time
                start_time = time.time()
                
                if experiment_type == "zero-shot":
                    method = "zero_shot"
                    shots_train = "0%"
                    shots_test = "100%"
                    folds = 1
                    load_weights = True
                    domain_knowledge = True
                    project_features = True
                    norm_features = True
                    experiment_name_to_use = "PRUEBA" if model_choice == "FLAIR" else "PRUEBA_MM"
                    # No FT params needed
                    epochs = None
                    lr = None
                    patience = None
                    update_bn = None
                    save_best = None
                elif experiment_type == "linear-probe":
                    method = "lp"
                    shots_train = f"{lp_config.get('train_percentage', 80)}%"
                    shots_test = f"{lp_config.get('test_percentage', 20)}%"
                    folds = int(lp_config.get('folds', 5))
                    load_weights = lp_config.get('load_weights', True)
                    domain_knowledge = False
                    project_features = lp_config.get('project_features', False)
                    norm_features = lp_config.get('norm_features', False)
                    experiment_name_to_use = "PRUEBA" if model_choice == "FLAIR" else "PRUEBA_MM"
                    # No FT params needed
                    epochs = None
                    lr = None
                    patience = None
                    update_bn = None
                    save_best = None
                else:  # fine-tuning
                    method = ft_config.get('method', 'FT_last')
                    shots_train = f"{ft_config.get('train_percentage', 80)}%"
                    shots_test = f"{ft_config.get('test_percentage', 20)}%"
                    folds = int(ft_config.get('folds', 5))
                    load_weights = ft_config.get('load_weights', True)
                    domain_knowledge = False
                    project_features = False
                    norm_features = False
                    experiment_name_to_use = "PRUEBA" if model_choice == "FLAIR" else "PRUEBA_MM"
                    # FT specific params
                    epochs = int(ft_config.get('epochs', 50))
                    lr = float(ft_config.get('lr', 1e-4))
                    patience = int(ft_config.get('patience', 10))
                    update_bn = ft_config.get('update_bn', True)
                    save_best = ft_config.get('save_best', True)

                cwd = os.path.join(base_dir, "FLAIR_MODEL") if model_choice == "FLAIR" else os.path.join(base_dir, "MM-Retinal", "KeepFIT", "KeepFIT-CFP")

                # build expected folder prefix including dataset and csv hash so results include dataset in name
                expected_prefix = build_experiment_folder_name(
                    model_choice, experiment_name_to_use, method, shots_train, shots_test,
                    load_weights, domain_knowledge, project_features, norm_features,
                    dataset_choice, csv_hash
                )

                cmd = [
                    sys.executable,
                    "main_transferability.py",
                    "--experiment", str(experiment_name_to_use),
                    "--method", method,
                    "--load_weights", str(load_weights),
                    "--domain_knowledge", str(domain_knowledge),
                    "--shots_train", shots_train,
                    "--shots_test", shots_test,
                    "--project_features", str(project_features),
                    "--norm_features", str(norm_features),
                    "--folds", str(folds),
                ]

                # Add fine-tuning specific params if needed
                if epochs is not None:
                    cmd += ["--epochs", str(epochs)]
                if lr is not None:
                    cmd += ["--lr", str(lr)]
                if patience is not None:
                    cmd += ["--patience", str(patience)]
                if update_bn is not None:
                    cmd += ["--update_bn", str(update_bn)]
                if save_best is not None:
                    cmd += ["--save_best", str(save_best)]

                if model_choice == "KeepFIT":
                    cmd += ["--weights_path", "./checkpoints/KeepFIT (flair+MM).pth"]

                results_root = os.path.join(cwd, "local_data", "results", "transferability") if model_choice == "FLAIR" else os.path.join(cwd, "results", "transferability")
                cached_path, found = find_cached_results(results_root, expected_prefix)
                metrics_json_path = None

                # If cache found, try to locate metrics.json or any metrics_*.json inside
                if found:
                    st.success("Resultados en caché encontrados. Buscando métricas...")
                    # prefer exact metrics.json, otherwise metrics_metrics.json, otherwise look for metrics_*.json files
                    metrics_json_path = None
                    possible_top_names = ["metrics.json", "metrics_metrics.json"]
                    for top_name in possible_top_names:
                        candidate_path = os.path.join(cached_path, top_name)
                        if os.path.isfile(candidate_path):
                            metrics_json_path = candidate_path
                            break

                    if not metrics_json_path:
                        candidates = []
                        try:
                            for fname in os.listdir(cached_path):
                                if fname.startswith("metrics_") and fname.endswith(".json"):
                                    candidates.append(os.path.join(cached_path, fname))
                        except Exception:
                            candidates = []

                        # also search subdirs if none found at top level
                        if not candidates:
                            for root, dirs, files in os.walk(cached_path):
                                for fname in files:
                                    if fname.startswith("metrics_") and fname.endswith(".json"):
                                        candidates.append(os.path.join(root, fname))

                        if candidates:
                            metrics_json_path = max(candidates, key=lambda p: os.path.getmtime(p))
                        else:
                            st.warning("Carpeta de caché encontrada pero no hay archivos metrics_*.json; se ejecutará el experimento de nuevo.")
                            metrics_json_path = None

                # If no valid metrics JSON was located in cache, execute the experiment
                if not metrics_json_path:
                    st.info("No hay caché válida. Ejecutando proceso...")
                    returncode, _ = run_and_stream(cmd, cwd=cwd, total_folds=folds)
                    if returncode != 0:
                        st.session_state.executing = False
                        st.error(f"Ejecución fallida (code {returncode}). Revisa los logs.")
                        return

                    # Buscar último metrics_*.json generado
                    candidates = []
                    if os.path.isdir(results_root):
                        for root, dirs, files in os.walk(results_root):
                            for fname in files:
                                if fname.startswith("metrics_") and fname.endswith(".json"):
                                    candidates.append(os.path.join(root, fname))
                    if not candidates:
                        st.session_state.executing = False
                        st.error("No se encontró archivo de métricas después de la ejecución.")
                        return
                    metrics_json_path = max(candidates, key=lambda p: os.path.getmtime(p))

                    # rename the created results folder to include dataset token/hash
                    try:
                        created_dir = os.path.dirname(metrics_json_path)
                        target_dir = os.path.join(results_root, expected_prefix)
                        if os.path.isdir(created_dir) and created_dir != target_dir:
                            if not os.path.exists(target_dir):
                                os.rename(created_dir, target_dir)
                                metrics_json_path = os.path.join(target_dir, os.path.basename(metrics_json_path))
                            else:
                                # if target exists, do not overwrite
                                pass
                    except Exception:
                        pass

                # Load and display metrics
                with open(metrics_json_path, 'r', encoding='utf-8') as f:
                    metrics = json.load(f)

                # Calculate elapsed time
                elapsed_time = time.time() - start_time
                metrics['computation_time'] = elapsed_time

                st.session_state['metrics_data'] = metrics
                st.session_state['results_path'] = metrics_json_path
                st.session_state.executing = False  # Reset execution flag
                st.success("Métricas cargadas en sesión.")
                
                # Display metrics table
                st.markdown("### Métricas del Experimento")
                
                # Format computation time
                hours = int(elapsed_time // 3600)
                minutes = int((elapsed_time % 3600) // 60)
                seconds = int(elapsed_time % 60)
                time_str = f"{hours}h {minutes}m {seconds}s" if hours > 0 else f"{minutes}m {seconds}s"
                
                metrics_data = {
                    "ACA (Accuracy)": [f"{metrics.get('aca_avg', 0):.4f}"],
                    "Kappa": [f"{metrics.get('kappa_avg', 0):.4f}"],
                    "F1-Score": [f"{metrics.get('f1_avg_avg', 0):.4f}"],
                    "AUC": [f"{metrics.get('auc_avg_avg', 0):.4f}"],
                    "Tiempo Cómputo": [time_str]
                }
                df_metrics = pd.DataFrame(metrics_data)
                st.table(df_metrics)
                
                # Display confusion matrix if available
                if 'cm_avg' in metrics and metrics['cm_avg'] is not None:
                    st.markdown("### Matriz de Confusión")
                    cm = np.array(metrics['cm_avg'])
                    
                    # Create DataFrame with class labels
                    df_cm = pd.DataFrame(
                        cm,
                        index=["NORMAL", "GLAUCOMA"],
                        columns=["Pred: NORMAL", "Pred: GLAUCOMA"]
                    )
                    st.table(df_cm)

            except Exception as e:
                st.session_state.executing = False  # Reset on error
                st.error(f"Error en ejecución: {e}")



# =============================
# Exploración UI
# =============================

def exploration_ui():
    st.markdown("<h2 style='color: #1f77b4;'>Exploración de Resultados</h2>", unsafe_allow_html=True)
    base_dir = os.path.dirname(__file__)
    csv_final2 = os.path.join(base_dir, "DATASET_FINAL2", "labels_for_flair.csv")
    csv_sin = os.path.join(base_dir, "DATASET_SIN_ATIPICOS", "labels_for_flair.csv")
    hash_final2 = calculate_csv_hash(csv_final2)
    hash_sin = calculate_csv_hash(csv_sin)

    def parse_experiment_from_name(folder_name):
        # Robustly infer method and shot percentages from folder name tokens using regex
        import re
        info = {"type": "unknown", "shots_train": None, "shots_test": None}
        name = folder_name.lower()

        if "zero" in name and ("shot" in name or "zero_shot" in name or "method_zero_shot" in name):
            info["type"] = "zero-shot"
            info["shots_train"] = "0%"
            info["shots_test"] = "100%"
            return info

        # detect LP / few-shot
        if "lp" in name or "linear" in name or "shots_train" in name or "method_lp" in name:
            info["type"] = "few-shot (LP)"

            # try patterns like shots_train_80% or shots_train_80 or train80%
            m = re.search(r"shots[_-]?train[_-]?(\d{1,3}%?)", name)
            if m:
                info["shots_train"] = m.group(1) if m.group(1).endswith("%") else f"{m.group(1)}%"
            else:
                m2 = re.search(r"train[_-]?(\d{1,3}%?)", name)
                if m2:
                    info["shots_train"] = m2.group(1) if m2.group(1).endswith("%") else f"{m2.group(1)}%"

            m3 = re.search(r"shots[_-]?test[_-]?(\d{1,3}%?)", name)
            if m3:
                info["shots_test"] = m3.group(1) if m3.group(1).endswith("%") else f"{m3.group(1)}%"
            else:
                m4 = re.search(r"test[_-]?(\d{1,3}%?)", name)
                if m4:
                    info["shots_test"] = m4.group(1) if m4.group(1).endswith("%") else f"{m4.group(1)}%"

            # If only train is present, infer test = 100 - train when numeric
            try:
                if info["shots_train"] and not info["shots_test"]:
                    t = int(info["shots_train"].rstrip("%"))
                    info["shots_test"] = f"{100 - t}%"
            except Exception:
                pass

        return info

    def list_results_for_model(model_name):
        if model_name == "FLAIR":
            root = os.path.join(base_dir, "FLAIR_MODEL", "local_data", "results", "transferability")
        else:
            root = os.path.join(base_dir, "MM-Retinal", "KeepFIT", "KeepFIT-CFP", "results", "transferability")

        rows = []
        if not os.path.isdir(root):
            return rows
        for d in sorted(os.listdir(root), reverse=True):
            p = os.path.join(root, d)
            if not os.path.isdir(p):
                continue
            
            # Determine dataset: prefer explicit token in folder name
            import re
            ds = "Desconocido"
            
            # Try regex to extract dataset name from token like "dataset_DATASET_FINAL2" or "dataset_DATASET_SIN_ATIPICOS"
            m = re.search(r"dataset_(DATASET_\w+)", d)
            if m:
                ds_token = m.group(1)
                if "FINAL2" in ds_token:
                    ds = "DATASET_FINAL2"
                elif "SIN_ATIPICOS" in ds_token:
                    ds = "DATASET_SIN_ATIPICOS"
                else:
                    ds = ds_token
            elif f"csv_{hash_final2}" in d:
                ds = "DATASET_FINAL2"
            elif f"csv_{hash_sin}" in d:
                ds = "DATASET_SIN_ATIPICOS"
            else:
                # fallback: check known name snippets
                lname = d.lower()
                if "final2" in lname:
                    ds = "DATASET_FINAL2"
                elif "sin" in lname and "atipicos" in lname:
                    ds = "DATASET_SIN_ATIPICOS"

            # metrics file
            metrics_file = os.path.join(p, "metrics.json")
            if not os.path.isfile(metrics_file):
                for fname in os.listdir(p):
                    if fname.startswith("metrics_") and fname.endswith(".json"):
                        metrics_file = os.path.join(p, fname)
                        break

            metrics = None
            if os.path.isfile(metrics_file):
                try:
                    with open(metrics_file, 'r', encoding='utf-8') as f:
                        metrics = json.load(f)
                except Exception:
                    metrics = None

            exp_info = parse_experiment_from_name(d)

            rows.append({
                "model": model_name,
                "folder": d,
                "path": p,
                "dataset": ds,
                "experiment_type": exp_info.get("type"),
                "shots_train": exp_info.get("shots_train"),
                "shots_test": exp_info.get("shots_test"),
                "aca": metrics.get("aca_avg") if metrics else None,
                "kappa": metrics.get("kappa_avg") if metrics else None,
                "f1": metrics.get("f1_avg_avg") if metrics else None,
                "auc": metrics.get("auc_avg_avg") if metrics else None,
                "metrics_raw": metrics
            })
        return rows

    view_choice = st.selectbox("Filtrar por modelo:", ["Todos", "FLAIR", "KeepFIT"], index=0)
    dataset_filter = st.selectbox("Filtrar por dataset:", ["Todos", "DATASET_FINAL2", "DATASET_SIN_ATIPICOS"], index=0)
    st.markdown("---")

    all_rows = []
    if view_choice in ("Todos", "FLAIR"):
        all_rows += list_results_for_model("FLAIR")
    if view_choice in ("Todos", "KeepFIT"):
        all_rows += list_results_for_model("KeepFIT")

    if dataset_filter != "Todos":
        all_rows = [r for r in all_rows if r["dataset"] == dataset_filter]

    if not all_rows:
        st.warning("No se encontraron resultados para los filtros seleccionados.")
        return

    st.markdown("<h3 style='color: #1f77b4;'>Resultados encontrados</h3>", unsafe_allow_html=True)
    df_view = pd.DataFrame([{
        "Modelo": r["model"],
        "Dataset": r["dataset"],
        "Carpeta": r["folder"],
        "Tipo experimento": r["experiment_type"],
        "Train %": r["shots_train"],
        "Test %": r["shots_test"],
        "ACA_avg": r["aca"],
        "Kappa_avg": r["kappa"],
        "F1_avg": r["f1"],
        "AUC_avg": r["auc"]
    } for r in all_rows])

    st.dataframe(df_view, use_container_width=True)

    sel = st.selectbox("Selecciona una fila para ver detalles (por carpeta)", df_view.index.tolist())
    sel_row = all_rows[sel]

    # Mostrar metadatos de forma concisa (sin la tabla 'Valor')
    st.markdown("---")
    st.markdown("<h3 style='color: #1f77b4;'>Detalle de la carpeta seleccionada</h3>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='background-color: #e3f2fd; padding: 12px; border-radius: 6px; border-left: 4px solid #1f77b4;'>"
        f"<b>Carpeta:</b> <code style='color: #1f77b4;'>{sel_row.get('folder')}</code><br>"
        f"<b>Modelo:</b> {sel_row.get('model')} | "
        f"<b>Dataset:</b> {sel_row.get('dataset')} | "
        f"<b>Tipo:</b> <span style='background-color: #e3f2fd; padding: 2px 6px; border-radius: 3px;'>{sel_row.get('experiment_type')}</span><br>"
        f"<b>Train %:</b> {sel_row.get('shots_train')} | <b>Test %:</b> {sel_row.get('shots_test')}"
        f"</div>", unsafe_allow_html=True)

    metrics = sel_row.get("metrics_raw")
    if not metrics:
        st.info("No hay métricas disponibles para esta carpeta.")
        return

    st.markdown("<h4 style='color: #1f77b4;'>Métricas detalladas</h4>", unsafe_allow_html=True)
    # Separate scalar metrics from nested structures
    scalar = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str)) or v is None}
    nested = {k: v for k, v in metrics.items() if k not in scalar}

    # Mostrar escalares en tabla clara
    if scalar:
        df_scalar = pd.DataFrame(list(scalar.items()), columns=["Métrica", "Valor"])
        st.markdown("<div style='background-color: #e3f2fd; padding: 8px; border-radius: 4px;'>", unsafe_allow_html=True)
        st.table(df_scalar)
        st.markdown("</div>", unsafe_allow_html=True)

    # Mostrar items anidados con nombres de columnas útiles
    # helper to map class indices to names
    class_map = {"0": "NORMAL", "1": "GLAUCOMA", 0: "NORMAL", 1: "GLAUCOMA"}

    def is_confusion_matrix(name, value):
        """Detect if this is a confusion matrix (cm_avg, cm_std, cm_norm_avg, cm_norm_std)"""
        if name in ["cm_avg", "cm_std", "cm_norm_avg", "cm_norm_std"]:
            if isinstance(value, list) and len(value) > 0:
                return all(isinstance(row, list) for row in value)
        return False

    def is_class_metric(name):
        """Detect if this is a per-class metric table"""
        class_metrics = ["acc_class_avg", "acc_class_std", "auc_class_avg", "auc_class_std", 
                        "f1_class_avg", "f1_class_std", "sensitivity_class_avg", "sensitivity_class_std",
                        "specificity_class_avg", "specificity_class_std"]
        return name in class_metrics

    def render_confusion_matrix(name, matrix):
        """Render a confusion matrix as a labeled table"""
        st.markdown(f"**{name}**")
        try:
            df_cm = pd.DataFrame(matrix)
            # Map indices to class names
            df_cm.index = [class_map.get(i, i) for i in df_cm.index]
            df_cm.columns = [class_map.get(c, c) for c in df_cm.columns]
            st.table(df_cm)
        except Exception as e:
            st.write(f"Error rendering {name}: {e}")

    def normalize_class_labels(df):
        # If columns are ['0','1'] or [0,1], rename to class names
        try:
            cols_str = [str(c) for c in df.columns]
            if set(cols_str) <= {"0", "1"}:
                new_cols = [class_map.get(c, c) for c in df.columns]
                df.columns = new_cols

            # If index is numeric 0/1 and there is a single 'Valor' column, expose index as 'clase'
            idx_vals = [str(i) for i in df.index]
            if len(df.columns) == 1 and set(idx_vals) <= {"0", "1"}:
                df = df.reset_index()
                # rename index column to 'clase' and map values
                idx_name = df.columns[0]
                df = df.rename(columns={idx_name: 'clase', df.columns[1]: 'Valor'})
                df['clase'] = df['clase'].map(lambda x: class_map.get(x, x))
                return df
        except Exception:
            pass
        return df

    for name, value in nested.items():
        # Check if it's a confusion matrix
        if is_confusion_matrix(name, value):
            render_confusion_matrix(name, value)
        # Check if it's a per-class metric
        elif is_class_metric(name):
            st.markdown(f"**{name}**")
            try:
                if isinstance(value, dict):
                    df = pd.DataFrame(list(value.items()), columns=['clase', 'Valor'])
                    df['clase'] = df['clase'].map(lambda x: class_map.get(x, x))
                    st.table(df)
                elif isinstance(value, list):
                    df = pd.DataFrame(value, columns=['Valor'])
                    df.index = [class_map.get(i, i) for i in df.index]
                    st.table(df)
                else:
                    st.write(value)
            except Exception:
                st.write(value)
        else:
            st.markdown(f"**{name}**")
            try:
                if isinstance(value, dict):
                    if all(isinstance(x, (int, float, str)) or x is None for x in value.values()):
                        df = pd.DataFrame(list(value.items()), columns=['Métrica', 'Valor'])
                        # if keys are class indices, convert to 'clase' column
                        if set([str(k) for k, _ in value.items()]) <= {"0", "1"}:
                            df = df.rename(columns={'Métrica': 'clase'})
                            df['clase'] = df['clase'].map(lambda x: class_map.get(x, x))
                        st.table(df)
                    else:
                        df = pd.DataFrame(value)
                        df = normalize_class_labels(df)
                        st.dataframe(df, use_container_width=True)

                elif isinstance(value, list):
                    if len(value) == 0:
                        st.write("[]")
                    elif all(not isinstance(x, dict) for x in value):
                        df = pd.DataFrame(value, columns=['Valor'])
                        st.dataframe(df, use_container_width=True)
                    else:
                        df = pd.DataFrame(value)
                        df = normalize_class_labels(df)
                        st.dataframe(df, use_container_width=True)

                else:
                    st.write(value)
            except Exception:
                try:
                    df2 = pd.DataFrame(list(value.items()), columns=['Clave', 'Valor'])
                    st.table(df2)
                except Exception:
                    st.write(value)



# =============================
# Render tabs
# =============================

tab1, tab2 = st.tabs(["Clasificación", "Exploración"])
with tab1:
    classification_ui()
with tab2:
    exploration_ui()
