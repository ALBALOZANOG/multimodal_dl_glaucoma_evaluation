import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import sys
import subprocess
import numpy as np
import hashlib
import itertools
from datetime import datetime
import threading

import flair_model
import keepfit_model


# VISUALIZACION

def plot_metrics_boxplots(results, save_path=None):
    """Genera boxplots de distribución de métricas entre folds para evaluar estabilidad
    Args:
        results: Lista de resultados de experimentos
        save_path: Ruta donde guardar la imagen (opcional)
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Distribución de Métricas entre Folds (Estabilidad)', fontsize=14, fontweight='bold')
    
    metrics_data = {'AUC': [], 'F1': [], 'ACA': [], 'Kappa': [], 'Model': [], 'Dataset': []}
    
    for r in results:
        model = r.get('model', 'Unknown')
        dataset = r.get('dataset', 'Unknown')
        
        if 'auc_fold_0' in r or 'f1_fold_0' in r:
            fold_idx = 0
            while f'auc_fold_{fold_idx}' in r:
                metrics_data['AUC'].append(r.get(f'auc_fold_{fold_idx}', 0))
                metrics_data['F1'].append(r.get(f'f1_fold_{fold_idx}', 0))
                metrics_data['ACA'].append(r.get(f'aca_fold_{fold_idx}', 0))
                metrics_data['Kappa'].append(r.get(f'kappa_fold_{fold_idx}', 0))
                metrics_data['Model'].append(model)
                metrics_data['Dataset'].append(dataset)
                fold_idx += 1
        else:
            for _ in range(5):
                metrics_data['AUC'].append(r.get('auc_avg_avg', 0))
                metrics_data['F1'].append(r.get('f1_avg_avg', 0))
                metrics_data['ACA'].append(r.get('aca_avg', 0))
                metrics_data['Kappa'].append(r.get('kappa_avg', 0))
                metrics_data['Model'].append(model)
                metrics_data['Dataset'].append(dataset)
    
    if not metrics_data['AUC']:
        return None
    
    df_metrics = pd.DataFrame(metrics_data)
    
    metrics_list = [('AUC', 0, 0), ('F1', 0, 1), ('ACA', 1, 0), ('Kappa', 1, 1)]
    colors = {'FLAIR': '#1f77b4', 'KeepFIT': '#ff7f0e'}
    
    for metric, row, col in metrics_list:
        ax = axes[row, col]
        
        data_by_model = [df_metrics[df_metrics['Model'] == model][metric].values 
                         for model in ['FLAIR', 'KeepFIT'] if model in df_metrics['Model'].values]
        labels = [model for model in ['FLAIR', 'KeepFIT'] if model in df_metrics['Model'].values]
        
        bp = ax.boxplot(data_by_model, labels=labels, patch_artist=True, 
                        showmeans=True, meanline=True)
        
        for patch, label in zip(bp['boxes'], labels):
            patch.set_facecolor(colors.get(label, 'gray'))
            patch.set_alpha(0.7)
        
        ax.set_ylabel(metric, fontsize=11)
        ax.set_title(f'Distribución {metric}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Guardar imagen si se proporciona path
    if save_path:
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        except Exception as e:
            print(f"Error guardando boxplot: {e}")
    
    return fig


def plot_grid_search_heatmap(results, experiment_type, save_path=None):
    """Genera heatmap de Grid Search mostrando rendimiento según parámetros
    Args:
        results: Lista de resultados
        experiment_type: Tipo de experimento
        save_path: Ruta donde guardar la imagen (opcional)
    """
    models = sorted(set(r.get('model', 'Unknown') for r in results))
    n_models = len(models)
    if n_models == 0:
        return None

    fig, axes = plt.subplots(1, n_models, figsize=(7*n_models, 6))
    if n_models == 1:
        axes = [axes]

    for idx, model in enumerate(models):
        model_results = [r for r in results if r.get('model') == model]
        ax = axes[idx]
        im = None

        if not model_results:
            ax.set_visible(False)
            continue

        if experiment_type == 'linear-probe':
            train_pcts = sorted(set(r.get('config', {}).get('train_pct', 80) for r in model_results))
            folds_list = sorted(set(r.get('config', {}).get('folds', 5) for r in model_results))
            if not train_pcts or not folds_list:
                ax.set_visible(False)
                continue
            heatmap_data = np.zeros((len(train_pcts), len(folds_list)))
            for r in model_results:
                config = r.get('config', {})
                train_pct = config.get('train_pct', 80)
                folds = config.get('folds', 5)
                auc = r.get('auc_avg_avg', 0)
                try:
                    i = train_pcts.index(train_pct)
                    j = folds_list.index(folds)
                    heatmap_data[i, j] = auc
                except ValueError:
                    continue
            im = ax.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
            ax.set_xticks(range(len(folds_list)))
            ax.set_yticks(range(len(train_pcts)))
            ax.set_xticklabels([f'{f} folds' for f in folds_list])
            ax.set_yticklabels([f'{t}% train' for t in train_pcts])
            ax.set_xlabel('Número de Folds', fontsize=11)
            ax.set_ylabel('% Entrenamiento', fontsize=11)
            for i in range(len(train_pcts)):
                for j in range(len(folds_list)):
                    text = ax.text(j, i, f'{heatmap_data[i, j]:.3f}',
                                   ha="center", va="center", color="black", fontsize=9)

        elif experiment_type == 'fine-tuning':
            lrs = sorted(set(r.get('config', {}).get('lr', 1e-4) for r in model_results))
            epochs_list = sorted(set(r.get('config', {}).get('epochs', 20) for r in model_results))
            if not lrs or not epochs_list:
                ax.set_visible(False)
                continue
            heatmap_data = np.zeros((len(lrs), len(epochs_list)))
            for r in model_results:
                config = r.get('config', {})
                lr = config.get('lr', 1e-4)
                epochs = config.get('epochs', 20)
                auc = r.get('auc_avg_avg', 0)
                try:
                    i = lrs.index(lr)
                    j = epochs_list.index(epochs)
                    heatmap_data[i, j] = auc
                except ValueError:
                    continue
            im = ax.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
            ax.set_xticks(range(len(epochs_list)))
            ax.set_yticks(range(len(lrs)))
            ax.set_xticklabels([f'{e} epochs' for e in epochs_list])
            ax.set_yticklabels([f'{lr:.1e}' for lr in lrs])
            ax.set_xlabel('Épocas', fontsize=11)
            ax.set_ylabel('Learning Rate', fontsize=11)
            for i in range(len(lrs)):
                for j in range(len(epochs_list)):
                    text = ax.text(j, i, f'{heatmap_data[i, j]:.3f}',
                                   ha="center", va="center", color="black", fontsize=9)

        elif experiment_type == 'few-shot':
            shots_list = [5, 10, 20]
            folds_list = sorted(set(int(r.get('config', {}).get('folds', 5)) for r in model_results))
            if not folds_list:
                ax.set_visible(False)
                continue
            heatmap_data = np.full((len(shots_list), len(folds_list)), np.nan)
            for r in model_results:
                config = r.get('config', {})
                try:
                    shots = int(config.get('shots_per_class', config.get('shots', 10)))
                    folds = int(config.get('folds', 5))
                except Exception:
                    continue
                auc = r.get('auc_avg_avg', 0)
                if shots in shots_list and folds in folds_list:
                    i = shots_list.index(shots)
                    j = folds_list.index(folds)
                    heatmap_data[i, j] = auc
            im = ax.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
            ax.set_xticks(range(len(folds_list)))
            ax.set_yticks(range(len(shots_list)))
            ax.set_xticklabels([f'{f} folds' for f in folds_list])
            ax.set_yticklabels([f'{s} muestras' for s in shots_list])
            ax.set_xlabel('Número de Folds', fontsize=11)
            ax.set_ylabel('Nº de muestras por clase', fontsize=11)
            for i in range(len(shots_list)):
                for j in range(len(folds_list)):
                    val = heatmap_data[i, j]
                    if not np.isnan(val):
                        text = ax.text(j, i, f'{val:.3f}',
                                       ha="center", va="center", color="black", fontsize=9)

        if im is not None:
            ax.set_title(f'{model} - AUC por Configuración', fontsize=12, fontweight='bold')
            plt.colorbar(im, ax=ax, label='AUC')
        else:
            ax.set_visible(False)

    plt.tight_layout()

    # Guardar imagen si se proporciona path
    if save_path:
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        except Exception as e:
            print(f"Error guardando heatmap: {e}")

    return fig


# CACHE
CACHE_DIR = os.path.join(os.path.dirname(__file__), "experiment_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

def get_experiment_hash(model, dataset, experiment_type, config):
    """Genera un hash único para una configuración de experimento"""
    # Crear una representación ordenada de la configuración
    config_str = json.dumps({
        'model': model,
        'dataset': dataset,
        'experiment_type': experiment_type,
        'config': {k: v for k, v in sorted(config.items())}
    }, sort_keys=True)
    
    return hashlib.md5(config_str.encode()).hexdigest()

def save_experiment_to_cache(exp_hash, result_data, model_name=None):
    """Guarda un resultado de experimento en el caché"""
    cache_file = os.path.join(CACHE_DIR, f"{exp_hash}.json")
    result_data['timestamp'] = datetime.now().isoformat()
    result_data['cache_hash'] = exp_hash
    
    if model_name and 'model' not in result_data:
        result_data['model'] = model_name
    
    with open(cache_file, 'w') as f:
        json.dump(result_data, f, indent=2)

def load_experiment_from_cache(exp_hash, expected_model=None):
    """Carga un resultado de experimento desde el caché"""
    cache_file = os.path.join(CACHE_DIR, f"{exp_hash}.json")
    
    if os.path.exists(cache_file):
        with open(cache_file, 'r') as f:
            data = json.load(f)
        
        if expected_model and data.get('model') != expected_model:
            st.warning(f"El experimento cacheado es para modelo '{data.get('model')}' pero se esperaba '{expected_model}'. Se ejecutará de nuevo.")
            return None
        
        return data
    return None

def get_cache_stats():
    """Obtiene estadísticas del caché"""
    cache_files = [f for f in os.listdir(CACHE_DIR) if f.endswith('.json')]
    return len(cache_files)


# CONFIG
st.set_page_config(page_title="FLAIR & KeepFIT Retinal", layout="wide")
st.markdown("<h1 style='text-align: center; color: #1f77b4;'>Retinal Image Classification</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #666;'>Evaluación integrada con FLAIR y KeepFIT</p>", unsafe_allow_html=True)
st.markdown("---")


# HELPERS
# =============================

def run_and_stream(cmd, cwd=None, total_folds=None):
    if cwd and not os.path.isdir(cwd):
        raise FileNotFoundError(f"El directorio de trabajo no existe: {cwd}")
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
    if csv_path is None or not os.path.isfile(csv_path):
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


def plot_training_history(history, experiment_type, save_path=None):
    """Genera gráficas de pérdida y métricas durante el entrenamiento."""
    if not history or experiment_type != "fine-tuning":
        return None
    

    if 'train_loss' not in history or len(history['train_loss']) == 0:
        return None
    
    try:
        epochs = list(range(1, len(history['train_loss']) + 1))
        
        val_metrics = history.get('val_metrics', {})
        metrics_to_plot = ['auc_avg', 'f1_avg', 'aca', 'kappa', 'sensitivity_avg', 'specificity_avg']
        available_metrics = {k: v for k in metrics_to_plot if k in val_metrics for v in [val_metrics[k]]}
        
        if not available_metrics:
            available_metrics = val_metrics
        
        n_plots = 1 + len(available_metrics)
        n_cols = min(3, n_plots)
        n_rows = (n_plots + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(7*n_cols, 5*n_rows), dpi=100)
        axes = np.array(axes).flatten() if n_plots > 1 else [axes]
        
        # Plot 1: Pérdida (Loss)
        ax = axes[0]
        ax.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2, marker='o', markersize=4)
        if 'val_loss' in history and len(history['val_loss']) > 0:
            ax.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2, marker='s', markersize=4)
        ax.set_xlabel('Época', fontsize=12)
        ax.set_ylabel('Pérdida', fontsize=12)
        ax.set_title('Evolución de la Pérdida', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12', '#9b59b6', '#1abc9c']
        for idx, (metric_name, values) in enumerate(available_metrics.items(), start=1):
            if idx >= len(axes):
                break
            ax = axes[idx]
            color = colors[idx % len(colors)]
            ax.plot(epochs, values, color=color, linewidth=2, marker='D', markersize=4)
            ax.set_xlabel('Época', fontsize=12)
            ax.set_ylabel(metric_name.upper(), fontsize=12)
            ax.set_title(f'Evolución de {metric_name.upper()}', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            if len(values) > 0:
                final_value = values[-1]
                ax.annotate(f'{final_value:.3f}', 
                           xy=(len(values), final_value), 
                           xytext=(5, 5), 
                           textcoords='offset points',
                           fontsize=9,
                           bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.3))
        
        for idx in range(n_plots, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, bbox_inches='tight', dpi=100)
            plt.close(fig)
            return save_path
        
        return fig
    except Exception as e:
        st.warning(f"No se pudieron generar las gráficas de entrenamiento: {e}")
        return None


# BATCH

def run_single_experiment_batch(model_choice, experiment_type, dataset_choice, config, base_dir, csv_path, csv_hash, data_root_path=None):
    """Ejecuta un único experimento con la configuración dada y retorna las métricas.
    
    MODIFICADO: Ahora usa los wrappers (flair_model.py / keepfit_model.py) para garantizar
    consistencia total con la pestaña de Clasificación, incluyendo:
    - Renombrado automático de carpetas con timestamp (previene sobrescrituras)
    - Mismo comportamiento de guardado de dataset
    - Procesamiento unificado de resultados
    """
    import time
    
    exp_hash = get_experiment_hash(model_choice, dataset_choice, experiment_type, config)
    
    cached_result = load_experiment_from_cache(exp_hash, expected_model=model_choice)
    if cached_result:
        st.info(f"Experimento recuperado del caché (guardado el {cached_result.get('timestamp', 'fecha desconocida')})")
        if cached_result.get('model') != model_choice:
            st.warning(f"Modelo en caché ({cached_result.get('model')}) no coincide con el esperado ({model_choice}). Re-ejecutando...")
        else:
            return cached_result
    
    st.write(f"Ejecutando nuevo experimento (será guardado en caché)...")
    start_time = time.time()
    

    if experiment_type == "zero-shot":
        folds = 1
        domain_knowledge = config.get('domain_knowledge', True)
        project_features = True  
        norm_features = config.get('norm_features', True)
        experiment_name = "PRUEBA" if model_choice == "FLAIR" else "PRUEBA_MM"
        train_percentage = 0
        test_percentage = 100
        epochs, lr, patience, update_bn, save_best = 50, 1e-4, 10, True, True
        method = "FT_last"
        load_weights = True
        shots_per_class = None
    elif experiment_type == "few-shot":
        folds = config['folds']
        domain_knowledge = config.get('domain_knowledge', True)

        proj_from_config = config.get('project_features')
        if proj_from_config is None:
            project_features = (model_choice == "FLAIR")  
        else:
            project_features = proj_from_config
        norm_features = config.get('norm_features', True)  
        experiment_name = "PRUEBA" if model_choice == "FLAIR" else "PRUEBA_MM"
        train_percentage = 0
        test_percentage = 100
        epochs, lr, patience, update_bn, save_best = 50, 1e-4, 10, True, True
        method = "FT_last"
        load_weights = config.get('load_weights', True)
        shots_per_class = config['shots_per_class']
    elif experiment_type == "linear-probe":
        train_percentage = config['train_pct']
        test_percentage = 100 - config['train_pct']
        folds = config['folds']
        load_weights = config.get('load_weights', True)
        domain_knowledge = False
        project_features = config.get('project_features', False)
        norm_features = config.get('norm_features', False)
        experiment_name = "PRUEBA" if model_choice == "FLAIR" else "PRUEBA_MM"
        epochs, lr, patience, update_bn, save_best = 50, 1e-4, 10, True, True
        method = "FT_last"
        shots_per_class = None
    else:  # fine-tuning
        train_percentage = config['train_pct']
        test_percentage = 100 - config['train_pct']
        folds = config['folds']
        load_weights = config.get('load_weights', True)
        domain_knowledge = False
        project_features = False
        norm_features = False
        experiment_name = "PRUEBA" if model_choice == "FLAIR" else "PRUEBA_MM"
        epochs = config['epochs']
        lr = config['lr']
        patience = config['patience']
        update_bn = config.get('update_bn', True)
        save_best = config.get('save_best', True)
        method = config['method']
        shots_per_class = None

    # USAR WRAPPERS 
    try:
        model_module = flair_model if model_choice == "FLAIR" else keepfit_model
        
        # Llamar a la función unificada del wrapper
        result = model_module.run_experiment(
            experiment_name=experiment_name,
            dataset_name=dataset_choice,
            experiment_type=experiment_type,
            train_percentage=train_percentage,
            test_percentage=test_percentage,
            folds=folds,
            load_weights=load_weights,
            domain_knowledge=domain_knowledge,
            project_features=project_features,
            norm_features=norm_features,
            epochs=epochs,
            lr=lr,
            patience=patience,
            update_bn=update_bn,
            save_best=save_best,
            method=method,
            data_root_path=data_root_path,
            shots_per_class=shots_per_class
        )
        
        if not result['success']:
            st.error(f"Error en ejecución: {result.get('error', 'Error desconocido')}")
            with st.expander("Ver logs de error"):
                st.code(result.get('stderr', 'No stderr disponible'))
            return None
        
        # Obtener métricas del resultado
        metrics = result['metrics']
        metrics_json_path = result['metrics_file']
        
        # Calcular tiempo de ejecución
        elapsed_time = time.time() - start_time
        
        # Asegurar que las métricas tienen todos los campos necesarios
        if 'computation_time' not in metrics or metrics['computation_time'] == 0:
            metrics['computation_time'] = elapsed_time
        
        metrics['dataset'] = dataset_choice
        metrics['model'] = model_choice
        metrics['experiment_type'] = experiment_type
        metrics['config'] = config
        metrics['results_path'] = metrics_json_path
        
        # Guardar en caché
        save_experiment_to_cache(exp_hash, metrics, model_name=model_choice)
        
        # Registrar en archivo de log consolidado
        log_file = os.path.join(base_dir, "experiment_log.csv")
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'model': model_choice,
            'dataset': dataset_choice,
            'experiment_type': experiment_type,
            'auc': metrics.get('auc_avg_avg', 0),
            'f1': metrics.get('f1_avg_avg', 0),
            'aca': metrics.get('aca_avg', 0),
            'kappa': metrics.get('kappa_avg', 0),
            'exp_hash': exp_hash
        }
        
        try:
            if os.path.exists(log_file):
                log_df = pd.read_csv(log_file)
                log_df = pd.concat([log_df, pd.DataFrame([log_entry])], ignore_index=True)
            else:
                log_df = pd.DataFrame([log_entry])
            log_df.to_csv(log_file, index=False)
        except Exception as e:
            st.warning(f"No se pudo actualizar log consolidado: {e}")
        
        st.success(f"✓ Resultado guardado en caché con hash {exp_hash[:8]}...")
        
        return metrics
        
    except Exception as e:
        st.error(f"Error ejecutando experimento: {e}")
        import traceback
        st.code(traceback.format_exc())
        return None


def batch_experiments_ui():
    st.markdown("<h2 style='color: #1f77b4;'>Experimentos Batch y Optimización</h2>", unsafe_allow_html=True)
    st.markdown("Ejecuta experimentos automáticamente en **ambos modelos** (FLAIR y KeepFIT) para compararlos.")
    st.markdown("---")
    
    base_dir = os.path.dirname(__file__)
    
    # Configuración común
    col1, col2 = st.columns(2)
    with col1:
        batch_dataset = st.selectbox("Dataset", 
                                     ["Todos", "DATASET5", "DATASET5_FC5_CALIDAD", "DATASET_FINAL5_CLEAN"], 
                                     key="batch_dataset")
        batch_type = st.selectbox("Tipo de experimento", ["zero-shot", "few-shot", "linear-probe", "fine-tuning"], key="batch_type")
    with col2:
        search_mode = st.radio("Modo de búsqueda", ["Grid Search (Exhaustivo)", "Optuna (Inteligente)"], key="search_mode")
        st.info("Los experimentos se ejecutarán en FLAIR y KeepFIT")
    
    st.markdown("### Configuración de Hiperparámetros")
    
    if batch_type == "zero-shot":
        st.markdown("**Parámetros Zero-Shot:**")
        st.info("Zero-shot evalúa el modelo sin entrenamiento adicional (100% test, 1 fold). Conocimiento de dominio y proyección de características siempre activados.")
        test_norm_feat_zs = st.checkbox("Probar normalización ON/OFF", value=True, key="batch_norm_zs")
        test_proj_feat_zs = False  # No se prueba, siempre True
    
    elif batch_type == "few-shot":
        st.markdown("**Parámetros Few-Shot (ClipAdapter):**")
        st.info("Few-shot entrena un adaptador residual con pocos ejemplos por clase. Los hiperparámetros del adaptador están fijos según el paper (epochs=40, lr=0.001, ratio=0.2).")
        st.warning("⚠️ IMPORTANTE: FLAIR usa project=True por defecto, KeepFIT usa project=False. Los experimentos respetarán los defaults de cada modelo.")
        col1, col2, col3 = st.columns(3)
        with col1:
            shots_input = st.text_input("Shots por clase a probar (separados por coma)", value="5,10,20", key="batch_shots_input")
            shots_per_class_options = [int(x.strip()) for x in shots_input.split(',') if x.strip().isdigit() and 1 <= int(x.strip()) <= 100]
            if not shots_per_class_options:
                st.warning("Valores de shots inválidos. Se usará 10 por defecto.")
                shots_per_class_options = [10]
        with col2:
            folds_input = st.text_input("Folds a probar (separados por coma)", value="5", key="batch_folds_fs_input")
            folds_options = [int(x.strip()) for x in folds_input.split(',') if x.strip().isdigit()]
            if not folds_options:
                folds_options = [5]
        with col3:
            st.markdown("**Opciones de features:**")
            test_proj_feat_fs = st.checkbox("Probar proyección ON/OFF para ambos modelos", value=False, key="batch_proj_fs",
                help="Si activas esto, se probarán ambos valores ignorando los defaults del modelo")
            test_norm_feat_fs = st.checkbox("Probar normalización ON/OFF", value=False, key="batch_norm_fs")
    
    elif batch_type == "linear-probe":
        st.markdown("**Parámetros Linear Probe:**")
        col1, col2, col3 = st.columns(3)
        with col1:
            train_pcts_input = st.text_input("Train % a probar (separados por coma)", value="70,80", key="batch_train_pcts_input")
            train_pcts = [int(x.strip()) for x in train_pcts_input.split(',') if x.strip().isdigit() and 1 <= int(x.strip()) <= 99]
            if not train_pcts:
                st.warning("Los valores de porcentaje de entrenamiento introducidos no son válidos. El sistema requiere valores enteros entre 1 y 99 que representan la proporción de datos destinados al entrenamiento. Se utilizará el valor por defecto de 80% para continuar con la ejecución.")
                train_pcts = [80]
        with col2:
            folds_input = st.text_input("Folds a probar (separados por coma)", value="5", key="batch_folds_input")
            folds_options = [int(x.strip()) for x in folds_input.split(',') if x.strip().isdigit()]
            if not folds_options:
                folds_options = [5]
        with col3:
            st.markdown("**Opciones de features:**")
            test_proj_feat = st.checkbox("Probar proyección ON/OFF", value=False, key="batch_proj")
            test_norm_feat = st.checkbox("Probar normalización ON/OFF", value=False, key="batch_norm")
    else:  # fine-tuning
        st.markdown("**Parámetros Fine-Tuning:**")
        col1, col2 = st.columns(2)
        with col1:
            ft_methods = st.multiselect("Métodos FT", ["FT_bn_last", "FT_last", "FT"], default=["FT_last"], key="batch_methods")
            
            train_pcts_input = st.text_input("Train % a probar (separados por coma)", value="80", key="batch_train_pcts_ft_input")
            train_pcts = [int(x.strip()) for x in train_pcts_input.split(',') if x.strip().isdigit() and 1 <= int(x.strip()) <= 99]
            if not train_pcts:
                st.warning("Los valores de porcentaje de entrenamiento introducidos no son válidos. El sistema requiere valores enteros entre 1 y 99 que representan la proporción de datos destinados al entrenamiento. Se utilizará el valor por defecto de 80% para continuar con la ejecución.")
                train_pcts = [80]
            
            epochs_input = st.text_input("Épocas (separadas por coma, rango 1-10)", value="5,10", key="batch_epochs_input")
            epochs_options = [int(x.strip()) for x in epochs_input.split(',') if x.strip().isdigit() and 1 <= int(x.strip()) <= 10]
            if not epochs_options:
                epochs_options = [5]
        with col2:
            if "Grid Search" in search_mode:
                lr_options = st.multiselect("Learning Rates", [1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3], 
                                           default=[1e-5, 1e-4], key="batch_lrs",
                                           format_func=lambda x: f"{x:.0e}")
            else:
                st.markdown("**Optuna - Rango de LR:**")
                lr_min = st.select_slider("LR mínimo", [1e-6, 5e-6, 1e-5, 5e-5, 1e-4], value=1e-6, key="lr_min")
                lr_max = st.select_slider("LR máximo", [1e-5, 5e-5, 1e-4, 5e-4, 1e-3], value=1e-4, key="lr_max")
            
            folds_input = st.text_input("Folds (separados por coma)", value="5", key="batch_folds_ft_input")
            folds_options = [int(x.strip()) for x in folds_input.split(',') if x.strip().isdigit()]
            if not folds_options:
                folds_options = [5]
            
            patience_input = st.text_input("Patience (separados por coma)", value="10", key="batch_patience_input")
            patience_options = [int(x.strip()) for x in patience_input.split(',') if x.strip().isdigit()]
            if not patience_options:
                patience_options = [10]
        
        # Validación de coherencia epochs vs patience para fine-tuning
        max_epochs = max(epochs_options) if epochs_options else 5
        min_patience = min(patience_options) if patience_options else 10
        if min_patience >= max_epochs:
            st.error(f"Error de configuración detectado en la relación entre hiperparámetros. El valor mínimo de patience configurado ({min_patience}) es mayor o igual al número máximo de épocas ({max_epochs}), lo que impediría que el mecanismo de early stopping se active durante el entrenamiento. Para corregir este problema, es necesario reducir el valor de patience o incrementar el número de épocas de manera que patience sea significativamente menor que el total de épocas planificadas.")
        elif min_patience > max_epochs * 0.8:
            st.warning(f"Se ha detectado una configuración subóptima en los hiperparámetros de entrenamiento. El valor de patience ({min_patience}) está muy próximo al número máximo de épocas ({max_epochs}), representando más del 80% del total. Esta configuración podría resultar en que el mecanismo de early stopping no tenga suficiente margen para activarse de manera efectiva antes de alcanzar el límite de épocas, reduciendo su utilidad práctica.")
        
        # Validación de métodos FT
        if not ft_methods:
            st.error("No se ha seleccionado ningún método de fine-tuning. Para ejecutar experimentos de fine-tuning es necesario seleccionar al menos una estrategia de ajuste fino entre las opciones disponibles: FT_bn_last para ajuste conservador del último bloque BatchNorm, FT_last para ajuste completo del último bloque, o FT para fine-tuning completo de toda la red.")
        
        # Validación de learning rates
        if "Grid Search" in search_mode and not lr_options:
            st.error("No se ha configurado ningún valor de learning rate para la búsqueda exhaustiva. El modo Grid Search requiere la especificación explícita de al menos un valor de tasa de aprendizaje para poder ejecutar la exploración del espacio de hiperparámetros.")
    
    # Configuración de búsqueda Optuna
    if "Optuna" in search_mode:
        st.markdown("### Configuración Optuna")
        col1, col2 = st.columns(2)
        with col1:
            n_trials = st.number_input("Número de trials", 5, 50, 10, key="n_trials")
            optimize_metric = st.selectbox("Métrica a optimizar", ["auc_avg_avg", "f1_avg_avg", "aca_avg", "kappa_avg"], key="opt_metric")
        with col2:
            timeout_hours = st.number_input("Timeout (horas)", 1, 48, 12, key="timeout_hours")
        
        # Validación de configuración Optuna
        if batch_type == "fine-tuning" and 'lr_min' in locals() and 'lr_max' in locals():
            if lr_min >= lr_max:
                st.error(f"Error en la configuración del rango de learning rate para optimización con Optuna. El valor mínimo especificado ({lr_min:.0e}) es mayor o igual al valor máximo ({lr_max:.0e}), lo cual resulta en un rango inválido. Para que Optuna pueda explorar el espacio de hiperparámetros correctamente, el valor mínimo debe ser estrictamente menor que el valor máximo.")
            if lr_max > 0.1:
                st.warning(f"El valor máximo de learning rate configurado ({lr_max:.0e}) es considerablemente alto para tareas de fine-tuning en redes neuronales profundas. Valores de tasa de aprendizaje superiores a 0.1 pueden provocar inestabilidad durante el entrenamiento, causando oscilaciones en la función de pérdida o divergencia del proceso de optimización. Se recomienda utilizar valores más conservadores típicamente en el rango de 1e-5 a 1e-3.")
    
    st.markdown("---")
    
    # Determinar número de datasets
    n_datasets = 3 if batch_dataset == "Todos" else 1
    
    # Estadísticas estimadas y validaciones
    if "Grid Search" in search_mode:
        if batch_type == "zero-shot":
            # Solo varía normalización (proyección siempre True)
            norm_variants = 2 if test_norm_feat_zs else 1
            n_configs = norm_variants
        elif batch_type == "few-shot":
            proj_variants = 2 if test_proj_feat_fs else 1
            norm_variants = 2 if test_norm_feat_fs else 1
            n_configs = len(shots_per_class_options) * len(folds_options) * proj_variants * norm_variants
        elif batch_type == "linear-probe":
            proj_variants = 2 if test_proj_feat else 1
            norm_variants = 2 if test_norm_feat else 1
            n_configs = len(train_pcts) * len(folds_options) * proj_variants * norm_variants
        else:
            n_configs = len(ft_methods) * len(train_pcts) * len(epochs_options) * len(lr_options) * len(folds_options) * len(patience_options)
        
        # Validación de espacio de búsqueda vacío
        if n_configs == 0:
            st.error("El espacio de búsqueda configurado está vacío y no contiene ninguna combinación válida de hiperparámetros. Este problema ocurre cuando no se ha especificado al menos un valor para cada uno de los hiperparámetros requeridos por el tipo de experimento seleccionado. Es necesario revisar la configuración y asegurarse de que cada campo contenga valores válidos antes de proceder con la ejecución.")
        
        total_experiments = n_configs * 2 * n_datasets  # configs x modelos x datasets
        st.info(f"Se ejecutarán {n_configs} configuraciones x 2 modelos x {n_datasets} dataset(s) = {total_experiments} experimentos totales.")
        
        # Advertencia de recursos según tipo de experimento
        if batch_type == "fine-tuning" and total_experiments > 20:
            estimated_gb = total_experiments * 0.5  # Estimación: ~500MB por checkpoint
            st.warning(f"La ejecución de fine-tuning con la configuración actual generará aproximadamente {estimated_gb:.1f} GB de datos en forma de checkpoints de modelo. Cada experimento guarda el estado completo del modelo entrenado, consumiendo espacio significativo en disco. Se recomienda verificar que el sistema de archivos tenga suficiente espacio disponible antes de iniciar la ejecución para evitar interrupciones por falta de almacenamiento.")
        elif total_experiments > 100:
            st.warning(f"El espacio de búsqueda configurado generará un total de {total_experiments} experimentos, lo cual representa un volumen considerable de ejecuciones. Dependiendo de la complejidad del modelo y el tamaño de los datasets, esto podría requerir varias horas o días de computación. Si se busca obtener resultados más rápidamente, considere reducir el espacio de búsqueda disminuyendo el número de valores a probar para algunos hiperparámetros.")
    else:
        total_experiments = n_trials * 2 * n_datasets  # trials x modelos x datasets
        st.info(f"Optuna ejecutará {n_trials} trials x 2 modelos x {n_datasets} dataset(s) = {total_experiments} experimentos totales optimizando {optimize_metric}.")
        
        # Advertencia de recursos para Optuna
        if batch_type == "fine-tuning" and total_experiments > 20:
            estimated_gb = total_experiments * 0.5
            st.warning(f"La ejecución de fine-tuning con Optuna y la configuración actual generará aproximadamente {estimated_gb:.1f} GB de datos en forma de checkpoints de modelo. Cada trial de optimización guarda el estado completo del modelo entrenado, consumiendo espacio significativo en disco. Se recomienda verificar que el sistema de archivos tenga suficiente espacio disponible antes de iniciar la ejecución para evitar interrupciones por falta de almacenamiento.")
    
    # Botón de ejecución
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        start_batch = st.button("Iniciar Batch", type="primary", use_container_width=True)
    with col2:
        if st.button("Limpiar resultados", use_container_width=True):
            if 'batch_results' in st.session_state:
                del st.session_state['batch_results']
                st.rerun()
    
    # Ejecutar batch
    if start_batch:
        base_workspace = base_dir  # TFG root
        csv_map = {
            "DATASET5": os.path.join(base_dir, "Datasets_generados", "DATASET5", "labels_for_flair.csv"),
            "DATASET5_FC5_CALIDAD": os.path.join(base_dir, "Datasets_generados", "DATASET5_FC5_CALIDAD", "labels_for_flair.csv"),
            "DATASET_FINAL5_CLEAN": os.path.join(base_dir, "Datasets_generados", "DATASET_FINAL5_CLEAN", "labels_for_flair.csv"),
        }
        
        # Mapeo de datasets a directorios de datos
        dataset_dir_map = {
            "DATASET5": os.path.join(base_dir, "Datasets_generados", "DATASET5"),
            "DATASET5_FC5_CALIDAD": os.path.join(base_dir, "Datasets_generados", "DATASET5_FC5_CALIDAD"),
            "DATASET_FINAL5_CLEAN": os.path.join(base_dir, "Datasets_generados", "DATASET_FINAL5_CLEAN"),
        }
        
        # Determinar datasets a ejecutar
        if batch_dataset == "Todos":
            datasets_to_run = ["DATASET5", "DATASET5_FC5_CALIDAD", "DATASET_FINAL5_CLEAN"]
            st.info(f"Se ejecutarán experimentos en {len(datasets_to_run)} datasets")
        else:
            datasets_to_run = [batch_dataset]
        
        with st.spinner("Ejecutando experimentos batch en ambos modelos..."):
            if "Grid Search" in search_mode:
                # Grid Search
                configs = []
                if batch_type == "zero-shot":
                    # Generar combinaciones solo de normalización (proyección siempre True)
                    norm_values = [False, True] if test_norm_feat_zs else [True]
                    
                    for norm in norm_values:
                        configs.append({
                            'folds': 1,  # Siempre 1 fold en zero-shot
                            'project_features': True,
                            'norm_features': norm,
                            'domain_knowledge': True
                        })
                
                elif batch_type == "linear-probe":
                    # Generar todas las combinaciones de parámetros
                    proj_values = [False, True] if test_proj_feat else [False]
                    norm_values = [False, True] if test_norm_feat else [False]
                    
                    for train_pct, folds, proj, norm in itertools.product(train_pcts, folds_options, proj_values, norm_values):
                        configs.append({
                            'train_pct': train_pct,
                            'folds': folds,
                            'project_features': proj,
                            'norm_features': norm,
                            'load_weights': True
                        })
                
                elif batch_type == "few-shot":
                    # Generar todas las combinaciones de parámetros few-shot
                    # NOTA: Si test_proj_feat_fs=False, usaremos None para que cada modelo use su default
                    if test_proj_feat_fs:
                        proj_values = [False, True]  # Probar ambos valores
                    else:
                        proj_values = [None]  # None = usar default del modelo
                    
                    norm_values = [False, True] if test_norm_feat_fs else [True]  # Default True para ambos
                    
                    for shots, folds, proj, norm in itertools.product(shots_per_class_options, folds_options, proj_values, norm_values):
                        configs.append({
                            'shots_per_class': shots,
                            'folds': folds,
                            'project_features': proj,  # None o True/False
                            'norm_features': norm,
                            'load_weights': True,
                            'domain_knowledge': True
                        })
                
                else:  # fine-tuning
                    for method, train_pct, epochs, lr, folds, patience in itertools.product(
                        ft_methods, train_pcts, epochs_options, lr_options, folds_options, patience_options):
                        configs.append({
                            'method': method,
                            'train_pct': train_pct,
                            'epochs': epochs,
                            'lr': lr,
                            'folds': folds,
                            'patience': patience,
                            'load_weights': True,
                            'update_bn': True,
                            'save_best': True
                        })
                
                results = []
                total_experiments = len(configs) * 2 * len(datasets_to_run)  # configs x modelos x datasets
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                experiment_count = 0
                # Ejecutar para cada dataset
                for dataset in datasets_to_run:
                    csv_path = csv_map.get(dataset)
                    csv_hash = calculate_csv_hash(csv_path) if csv_path else ""
                    data_root_path = dataset_dir_map.get(dataset)
                    st.markdown(f"### Ejecutando en dataset: {dataset}")
                    st.info(f"Ruta del dataset: {data_root_path}")
                    
                    # Ejecutar para ambos modelos
                    for model_name in ["FLAIR", "KeepFIT"]:
                        st.markdown(f"**Modelo: {model_name}**")
                        for i, config in enumerate(configs):
                            status_text.text(f"Dataset: {dataset} | Modelo: {model_name} | Config {i+1}/{len(configs)} | Total: {experiment_count+1}/{total_experiments}")
                            metrics = run_single_experiment_batch(model_name, batch_type, dataset, config, base_dir, csv_path, csv_hash, data_root_path)
                            if metrics:
                                metrics['model'] = model_name  # Agregar identificador de modelo
                                results.append(metrics)
                            experiment_count += 1
                            progress_bar.progress(experiment_count / total_experiments)
                
                progress_bar.empty()
                status_text.empty()
                
                if results:
                    st.session_state['batch_results'] = results
                    st.success(f"Completados {len(results)} de {total_experiments} experimentos")
                else:
                    st.error("No se pudieron completar los experimentos")
            
            else:
                # Optuna optimization - ejecutar para ambos modelos y todos los datasets
                try:
                    import optuna
                    
                    all_studies = {}
                    
                    for dataset in datasets_to_run:
                        csv_path = csv_map.get(dataset)
                        csv_hash = calculate_csv_hash(csv_path) if csv_path else ""
                        data_root_path = dataset_dir_map.get(dataset)
                        st.markdown(f"### Optimizando en dataset: {dataset}")
                        st.info(f"Ruta del dataset: {data_root_path}")
                        
                        for model_name in ["FLAIR", "KeepFIT"]:
                            st.markdown(f"**Modelo: {model_name}**")
                            
                            def objective(trial):
                                # Definir hiperparámetros a optimizar
                                if batch_type == "zero-shot":
                                    # Proyección siempre True para ambos modelos
                                    config = {
                                        'project_features': True,
                                        'norm_features': trial.suggest_categorical('norm_features', [True, False]) if test_norm_feat_zs else True,
                                        'domain_knowledge': True
                                    }
                                elif batch_type == "few-shot":
                                    config = {
                                        'shots_per_class': trial.suggest_categorical('shots_per_class', shots_per_class_options),
                                        'folds': trial.suggest_categorical('folds', folds_options),
                                        # Si test_proj_feat_fs=False, usar None (default del modelo)
                                        'project_features': trial.suggest_categorical('project_features', [True, False]) if test_proj_feat_fs else None,
                                        'norm_features': trial.suggest_categorical('norm_features', [True, False]) if test_norm_feat_fs else True,
                                        'load_weights': True,
                                        'domain_knowledge': True
                                    }
                                elif batch_type == "linear-probe":
                                    config = {
                                        'train_pct': trial.suggest_categorical('train_pct', train_pcts),
                                        'folds': trial.suggest_categorical('folds', folds_options),
                                        'project_features': trial.suggest_categorical('project_features', [True, False]) if test_proj_feat else False,
                                        'norm_features': trial.suggest_categorical('norm_features', [True, False]) if test_norm_feat else False,
                                        'load_weights': True
                                    }
                                else:
                                    config = {
                                        'method': trial.suggest_categorical('method', ft_methods),
                                        'train_pct': trial.suggest_categorical('train_pct', train_pcts),
                                        'epochs': trial.suggest_categorical('epochs', epochs_options),
                                        'lr': trial.suggest_float('lr', lr_min, lr_max, log=True),
                                        'folds': trial.suggest_categorical('folds', folds_options),
                                        'patience': trial.suggest_categorical('patience', patience_options),
                                        'load_weights': True, 'update_bn': True, 'save_best': True
                                    }
                                
                                st.write(f"{dataset} - {model_name} - Trial {trial.number}: {config}")
                                metrics = run_single_experiment_batch(model_name, batch_type, dataset, config, base_dir, csv_path, csv_hash, data_root_path)
                                
                                if metrics is None:
                                    st.warning(f"{dataset} - {model_name} - Trial {trial.number}: No se obtuvieron métricas")
                                    raise optuna.TrialPruned()
                                
                                metric_value = metrics.get(optimize_metric)
                                
                                if metric_value is None:
                                    st.warning(f"{dataset} - {model_name} - Trial {trial.number}: Métrica {optimize_metric} no encontrada")
                                    raise optuna.TrialPruned()
                                
                                st.write(f"{dataset} - {model_name} - Trial {trial.number}: {optimize_metric} = {metric_value:.4f}")
                                return float(metric_value)
                            
                            study_name = f'{model_name}_{dataset}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
                            study = optuna.create_study(direction='maximize', study_name=study_name)
                            
                            progress_bar = st.progress(0)
                            status_text = st.empty()
                            
                            def callback(study, trial):
                                progress_bar.progress(min(trial.number / n_trials, 1.0))
                                status_text.text(f"{dataset} - {model_name} - Trial {trial.number + 1}/{n_trials} - Best {optimize_metric}: {study.best_value:.4f}")
                            
                            study.optimize(objective, n_trials=n_trials, timeout=timeout_hours*3600, callbacks=[callback])
                            
                            progress_bar.empty()
                            status_text.empty()
                            
                            all_studies[f"{model_name}_{dataset}"] = study
                            st.success(f"{dataset} - {model_name} completado: Mejor {optimize_metric} = {study.best_value:.4f}")
                    
                    st.session_state['optuna_studies'] = all_studies
                    
                    # Guardar resultados de Optuna en formato estructurado
                    optuna_results = []
                    for study_key, study in all_studies.items():
                        # La clave tiene formato "MODEL_DATASET", donde MODEL puede ser FLAIR o KeepFIT
                        # Dividir correctamente considerando que DATASET puede tener guiones bajos
                        if study_key.startswith('FLAIR_'):
                            model_name = 'FLAIR'
                            dataset_name = study_key[6:]  # Remover 'FLAIR_'
                        elif study_key.startswith('KeepFIT_'):
                            model_name = 'KeepFIT'
                            dataset_name = study_key[8:]  # Remover 'KeepFIT_'
                        else:
                            # Fallback a división simple
                            parts = study_key.split('_', 1)
                            if len(parts) == 2:
                                model_name, dataset_name = parts
                            else:
                                model_name, dataset_name = study_key, "Unknown"
                        
                        # Guardar todos los trials para análisis
                        for trial in study.trials:
                            if trial.state == optuna.trial.TrialState.COMPLETE:
                                result = {
                                    'model': model_name,
                                    'dataset': dataset_name,
                                    'trial_number': trial.number,
                                    'value': trial.value,
                                    **trial.params
                                }
                                optuna_results.append(result)
                    
                    if optuna_results:
                        st.session_state['optuna_results'] = optuna_results
                    
                    # Comparación de resultados
                    st.markdown("### Comparación de Mejores Resultados por Modelo y Dataset")
                    comparison_data = []
                    for study_key, study in all_studies.items():
                        # La clave tiene formato "MODEL_DATASET", donde MODEL puede ser FLAIR o KeepFIT
                        # Dividir correctamente considerando que DATASET puede tener guiones bajos
                        if study_key.startswith('FLAIR_'):
                            model_name = 'FLAIR'
                            dataset_name = study_key[6:]  # Remover 'FLAIR_'
                        elif study_key.startswith('KeepFIT_'):
                            model_name = 'KeepFIT'
                            dataset_name = study_key[8:]  # Remover 'KeepFIT_'
                        else:
                            # Fallback a división simple
                            parts = study_key.split('_', 1)
                            if len(parts) == 2:
                                model_name, dataset_name = parts
                            else:
                                model_name, dataset_name = study_key, "Unknown"
                        comparison_data.append({
                            'Modelo': model_name,
                            'Dataset': dataset_name,
                            'Mejor ' + optimize_metric: f"{study.best_value:.4f}",
                            'Parámetros': str(study.best_params)
                        })
                    st.table(pd.DataFrame(comparison_data))
                    
                    # Ejecutar evaluación final con mejores parámetros y obtener matriz de confusión
                    st.markdown("---")
                    st.markdown("### Matrices de Confusión con Mejores Parámetros")
                    
                    best_results = {}
                    for study_key, study in all_studies.items():
                        # Extraer modelo y dataset del study_key
                        # La clave tiene formato "MODEL_DATASET"
                        if study_key.startswith('FLAIR_'):
                            model_name = 'FLAIR'
                            dataset_name = study_key[6:]  # Remover 'FLAIR_'
                        elif study_key.startswith('KeepFIT_'):
                            model_name = 'KeepFIT'
                            dataset_name = study_key[8:]  # Remover 'KeepFIT_'
                        else:
                            # Fallback a división simple
                            parts = study_key.split('_', 1)
                            if len(parts) == 2:
                                model_name, dataset_name = parts
                            else:
                                model_name = study_key
                                dataset_name = batch_dataset if batch_dataset != "Todos" else "DATASET5"
                        
                        st.markdown(f"#### {model_name} - {dataset_name} - Evaluación Final")
                        best_config = study.best_params.copy()
                        if 'load_weights' not in best_config:
                            best_config['load_weights'] = True
                        if batch_type == "fine-tuning":
                            if 'update_bn' not in best_config:
                                best_config['update_bn'] = True
                            if 'save_best' not in best_config:
                                best_config['save_best'] = True
                        
                        # Obtener el CSV correcto para este dataset
                        dataset_csv_path = csv_map.get(dataset_name, csv_path)
                        dataset_csv_hash = calculate_csv_hash(dataset_csv_path) if dataset_csv_path else ""
                        
                        with st.spinner(f"Ejecutando evaluación final para {model_name} en {dataset_name}..."):
                            metrics = run_single_experiment_batch(model_name, batch_type, dataset_name, 
                                                                 best_config, base_dir, dataset_csv_path, dataset_csv_hash)
                            
                            if metrics:
                                best_results[model_name] = metrics
                                
                                # Mostrar matriz de confusión si está disponible
                                if 'cm_avg' in metrics:
                                    st.markdown(f"**Matriz de Confusión - {model_name}**")
                                    cm = metrics['cm_avg']
                                    df_cm = pd.DataFrame(cm, 
                                                        index=['NORMAL', 'GLAUCOMA'],
                                                        columns=['NORMAL', 'GLAUCOMA'])
                                    
                                    # Visualización con heatmap
                                    fig, ax = plt.subplots(figsize=(8, 6))
                                    sns.heatmap(df_cm, annot=True, fmt='.2f', cmap='Blues', 
                                              cbar_kws={'label': 'Promedio'}, ax=ax,
                                              vmin=0, vmax=max(cm[0][0], cm[1][1]))
                                    ax.set_ylabel('Verdadero')
                                    ax.set_xlabel('Predicho')
                                    ax.set_title(f'Matriz de Confusión Promedio - {model_name}')
                                    st.pyplot(fig)
                                    plt.close()
                                    
                                    # Tabla numérica
                                    st.table(df_cm.style.format("{:.2f}").background_gradient(cmap='Blues'))
                                    
                                    # Métricas derivadas
                                    col1, col2, col3, col4 = st.columns(4)
                                    tn, fp = cm[0][0], cm[0][1]
                                    fn, tp = cm[1][0], cm[1][1]
                                    total = tn + fp + fn + tp
                                    if total > 0:
                                        accuracy = (tp + tn) / total
                                        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                                        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                                        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                                        
                                        col1.metric("Accuracy", f"{accuracy:.4f}")
                                        col2.metric("Precision", f"{precision:.4f}")
                                        col3.metric("Recall", f"{recall:.4f}")
                                        col4.metric("F1-Score", f"{f1:.4f}")
                                else:
                                    st.warning(f"No se encontró matriz de confusión para {model_name}")
                            else:
                                st.error(f"No se pudieron obtener resultados para {model_name}")
                    
                    st.session_state['best_results'] = best_results
                    
                except ImportError:
                    st.error("Optuna no está instalado. Ejecuta: `pip install optuna`")
                except Exception as e:
                    st.error(f"Error en Optuna: {e}")
    
    # Mostrar resultados si existen
    if 'batch_results' in st.session_state and st.session_state['batch_results']:
        st.markdown("---")
        st.markdown("### Resultados de Experimentos Batch")
        
        results = st.session_state['batch_results']
        
        # Crear DataFrame comparativo
        rows = []
        for r in results:
            row = {}
            # Primero las columnas identificadoras
            row['Modelo'] = r.get('model', 'Unknown')
            row['Dataset'] = r.get('dataset', 'Desconocido')
            # Luego las métricas principales
            row['AUC'] = r.get('auc_avg_avg', 0)
            row['F1'] = r.get('f1_avg_avg', 0)
            row['ACA'] = r.get('aca_avg', 0)
            row['Kappa'] = r.get('kappa_avg', 0)
            row['Time (s)'] = int(r.get('computation_time', 0))
            # Finalmente la configuración
            config = r.get('config', {})
            for key, val in config.items():
                row[f'config_{key}'] = val
            rows.append(row)
        
        df_results = pd.DataFrame(rows)
        
        # Añadir resumen por dataset
        st.markdown("#### 📊 Resumen por Dataset")
        datasets_used = df_results['Dataset'].unique()
        col_datasets = st.columns(len(datasets_used))
        for idx, dataset in enumerate(datasets_used):
            with col_datasets[idx]:
                n_exp = len(df_results[df_results['Dataset'] == dataset])
                st.info(f"**{dataset}**\n{n_exp} experimentos")
        
        # Ordenar por métrica seleccionada
        sort_by = st.selectbox("Ordenar por", ['AUC', 'F1', 'ACA', 'Kappa'], key="sort_batch")
        df_results = df_results.sort_values(by=sort_by, ascending=False)
        
        # Destacar mejor resultado por modelo
        st.dataframe(df_results.style.highlight_max(subset=['ACA', 'Kappa', 'F1', 'AUC'], color='lightgreen'), use_container_width=True)
        
        # Comparación entre modelos
        st.markdown("### Comparación FLAIR vs KeepFIT")
        
        # Análisis por dataset
        for dataset in datasets_used:
            st.markdown(f"#### Dataset: **{dataset}**")
            dataset_results = df_results[df_results['Dataset'] == dataset]
            
            col1, col2 = st.columns(2)
            
            with col1:
                flair_results = dataset_results[dataset_results['Modelo'] == 'FLAIR']
                if not flair_results.empty:
                    st.markdown("**Mejor resultado FLAIR:**")
                    best_flair = flair_results.iloc[0]
                    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                    col_m1.metric("AUC", f"{best_flair['AUC']:.4f}")
                    col_m2.metric("F1", f"{best_flair['F1']:.4f}")
                    col_m3.metric("ACA", f"{best_flair['ACA']:.4f}")
                    col_m4.metric("Kappa", f"{best_flair['Kappa']:.4f}")
                    
                    # Mostrar configuración exacta
                    with st.expander("Ver configuración completa"):
                        config_info = []
                        for key, val in best_flair.items():
                            if key.startswith('config_'):
                                config_info.append(f"- **{key.replace('config_', '')}**: {val}")
                        st.markdown("\n".join(config_info) if config_info else "Sin configuración adicional")
                else:
                    st.info("No hay resultados de FLAIR para este dataset")
            
            with col2:
                keepfit_results = dataset_results[dataset_results['Modelo'] == 'KeepFIT']
                if not keepfit_results.empty:
                    st.markdown("**Mejor resultado KeepFIT:**")
                    best_keepfit = keepfit_results.iloc[0]
                    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                    col_m1.metric("AUC", f"{best_keepfit['AUC']:.4f}")
                    col_m2.metric("F1", f"{best_keepfit['F1']:.4f}")
                    col_m3.metric("ACA", f"{best_keepfit['ACA']:.4f}")
                    col_m4.metric("Kappa", f"{best_keepfit['Kappa']:.4f}")
                    
                    # Mostrar configuración exacta
                    with st.expander("Ver configuración completa"):
                        config_info = []
                        for key, val in best_keepfit.items():
                            if key.startswith('config_'):
                                config_info.append(f"- **{key.replace('config_', '')}**: {val}")
                        st.markdown("\n".join(config_info) if config_info else "Sin configuración adicional")
                else:
                    st.info("No hay resultados de KeepFIT para este dataset")
            
            st.markdown("---")
        
        # Descargar resultados
        csv_data = df_results.to_csv(index=False)
        st.download_button(
            label="Descargar resultados CSV",
            data=csv_data,
            file_name=f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
        
        # ===== NUEVAS VISUALIZACIONES AVANZADAS =====
        
        # Crear directorio para gráficos batch
        base_dir = os.path.join(os.path.dirname(__file__), "..")
        batch_plots_dir = os.path.join(base_dir, "batch_plots")
        os.makedirs(batch_plots_dir, exist_ok=True)
        
        # Crear timestamp único para esta sesión de batch
        batch_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        batch_session_dir = os.path.join(batch_plots_dir, f"batch_{batch_timestamp}")
        os.makedirs(batch_session_dir, exist_ok=True)
        
        # Guardar info de la sesión
        session_info = {
            'timestamp': batch_timestamp,
            'experiment_type': st.session_state.get('batch_type', 'unknown'),
            'search_mode': st.session_state.get('search_mode', 'unknown'),
            'datasets': list(datasets_used),
            'num_experiments': len(results)
        }
        with open(os.path.join(batch_session_dir, 'session_info.json'), 'w') as f:
            json.dump(session_info, f, indent=2)
        
        # 1. Boxplots de estabilidad entre folds
        st.markdown("---")
        st.markdown("### Análisis de Estabilidad: Distribución de Métricas entre Folds")
        st.info("Los boxplots muestran la variabilidad del rendimiento entre diferentes folds de validación cruzada. Menor dispersión indica mayor estabilidad.")
        
        with st.spinner("Generando boxplots de estabilidad..."):
            boxplot_path = os.path.join(batch_session_dir, 'boxplots_stability.png')
            fig_boxplots = plot_metrics_boxplots(results, save_path=boxplot_path)
            if fig_boxplots:
                st.pyplot(fig_boxplots)
                st.caption(f"Guardado en: {boxplot_path}")
                plt.close(fig_boxplots)
            else:
                st.warning("No hay suficientes datos de folds individuales para generar boxplots")
        
        # 2. Heatmap de Grid Search
        if "Grid Search" in st.session_state.get('search_mode', ''):
            st.markdown("---")
            st.markdown("### Heatmap Grid Search: Impacto de Hiperparámetros")
            st.info("El heatmap muestra cómo diferentes combinaciones de hiperparámetros afectan el rendimiento (AUC). Zonas verdes indican mejores configuraciones.")
            
            experiment_type_batch = st.session_state.get('batch_type', 'linear-probe')
            
            with st.spinner("Generando heatmap de Grid Search..."):
                heatmap_path = os.path.join(batch_session_dir, 'heatmap_grid_search.png')
                fig_heatmap = plot_grid_search_heatmap(results, experiment_type_batch, save_path=heatmap_path)
                if fig_heatmap:
                    st.pyplot(fig_heatmap)
                    st.caption(f"Guardado en: {heatmap_path}")
                    plt.close(fig_heatmap)
                else:
                    st.warning("No hay suficientes configuraciones de Grid Search para generar heatmap")
        
        # Mostrar curvas de entrenamiento para fine-tuning
        ft_results = [r for r in results if r.get('experiment_type') == 'fine-tuning']
        if ft_results:
            st.markdown("---")
            st.markdown("### Curvas de Entrenamiento (Fine-Tuning)")
            
            # Filtrar solo experimentos con historial de entrenamiento
            results_with_history = [r for r in ft_results if 'history' in r and r['history'] and 'train_loss' in r['history']]
            
            if results_with_history:
                # Selector para elegir qué experimento ver
                exp_options = []
                for idx, r in enumerate(results_with_history):
                    model = r.get('model', 'Unknown')
                    dataset = r.get('dataset', 'Unknown')
                    config = r.get('config', {})
                    method = config.get('method', 'N/A')
                    lr = config.get('lr', 'N/A')
                    epochs = config.get('epochs', 'N/A')
                    auc = r.get('auc_avg_avg', 0)
                    exp_options.append(f"Exp {idx+1}: {model} - {dataset} - {method} - LR:{lr:.1e} - Epochs:{epochs} - AUC:{auc:.4f}")
                
                selected_exp = st.selectbox("Selecciona experimento para ver curvas:", exp_options, key="select_training_curve")
                selected_idx = int(selected_exp.split(":")[0].split()[1]) - 1
                selected_result = results_with_history[selected_idx]
                
                # Mostrar información del experimento seleccionado
                st.markdown(f"**Modelo:** {selected_result.get('model', 'Unknown')}")
                st.markdown(f"**Dataset:** {selected_result.get('dataset', 'Unknown')}")
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("AUC", f"{selected_result.get('auc_avg_avg', 0):.4f}")
                col2.metric("F1", f"{selected_result.get('f1_avg_avg', 0):.4f}")
                col3.metric("ACA", f"{selected_result.get('aca_avg', 0):.4f}")
                col4.metric("Kappa", f"{selected_result.get('kappa_avg', 0):.4f}")
                
                # Generar y mostrar gráfica
                history = selected_result['history']
                fig = plot_training_history(history, 'fine-tuning', save_path=None)
                if fig:
                    st.pyplot(fig)
                    plt.close()
                else:
                    st.warning("No se pudo generar la gráfica de entrenamiento")
            else:
                st.info("No hay experimentos de fine-tuning con historial de entrenamiento disponible")
    
    elif 'optuna_studies' in st.session_state:
        import optuna
        studies = st.session_state['optuna_studies']
        
        st.markdown("---")
        st.markdown("### Resultados de Optimización Optuna")
        
        # Mostrar tabla resumen con dataset
        if 'optuna_results' in st.session_state:
            optuna_df = pd.DataFrame(st.session_state['optuna_results'])
            
            st.markdown("#### Todos los Trials Completados")
            st.info(f"Total de trials ejecutados: {len(optuna_df)}")
            
            # Reorganizar columnas para mostrar dataset
            cols_order = ['model', 'dataset', 'trial_number', 'value'] + [col for col in optuna_df.columns if col not in ['model', 'dataset', 'trial_number', 'value']]
            optuna_df = optuna_df[cols_order]
            optuna_df = optuna_df.sort_values(by='value', ascending=False)
            
            st.dataframe(optuna_df.style.highlight_max(subset=['value'], color='lightgreen'), use_container_width=True)
            
            # Descarga de resultados Optuna
            csv_data = optuna_df.to_csv(index=False)
            st.download_button(
                label="Descargar resultados Optuna CSV",
                data=csv_data,
                file_name=f"optuna_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        st.markdown("---")
        st.markdown("### Visualizaciones Optuna: Optimización Bayesiana")
        
        for model_name, study in studies.items():
            st.markdown(f"#### {model_name}")
            
            # Fila 1: Historia de optimización e importancia de parámetros
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Historia de Optimización**")
                st.caption("Evolución del mejor valor encontrado a lo largo de los trials")
                try:
                    fig = optuna.visualization.plot_optimization_history(study)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.warning(f"No se pudo generar gráfica de historia: {e}")
            
            with col2:
                st.markdown("**Importancia de Hiperparámetros**")
                st.caption("Qué parámetros influyen más en el rendimiento (mayor es más importante)")
                try:
                    fig = optuna.visualization.plot_param_importances(study)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.warning(f"No se pudo generar gráfica de importancia: {e}")
            
            # Fila 2: Coordenadas paralelas y slice plot
            col3, col4 = st.columns(2)
            
            with col3:
                st.markdown("**Coordenadas Paralelas**")
                st.caption("Relación entre parámetros y valor objetivo")
                try:
                    fig = optuna.visualization.plot_parallel_coordinate(study)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.warning(f"No se pudo generar coordenadas paralelas: {e}")
            
            with col4:
                st.markdown("**Contour Plot (Top 2 Parámetros)**")
                st.caption("Interacción entre los 2 parámetros más importantes")
                try:
                    # Intentar generar contour plot con los parámetros más importantes
                    importances = optuna.importance.get_param_importances(study)
                    if len(importances) >= 2:
                        top_params = list(importances.keys())[:2]
                        fig = optuna.visualization.plot_contour(study, params=top_params)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("Necesitas al menos 2 parámetros para contour plot")
                except Exception as e:
                    st.warning(f"No se pudo generar contour plot: {e}")
            
            # Información adicional
            with st.expander("Estadísticas del Estudio"):
                st.write(f"**Número de trials:** {len(study.trials)}")
                st.write(f"**Mejor valor:** {study.best_value:.4f}")
                st.write(f"**Mejores parámetros:**")
                for param, value in study.best_params.items():
                    st.write(f"  - {param}: {value}")
                
                # Mostrar distribución de valores objetivo
                trial_values = [trial.value for trial in study.trials if trial.value is not None]
                if trial_values:
                    st.write(f"**Distribución de valores:**")
                    st.write(f"  - Media: {np.mean(trial_values):.4f}")
                    st.write(f"  - Mediana: {np.median(trial_values):.4f}")
                    st.write(f"  - Desv. Std: {np.std(trial_values):.4f}")
                    st.write(f"  - Min: {np.min(trial_values):.4f}")
                    st.write(f"  - Max: {np.max(trial_values):.4f}")


# =============================
# Clasificación UI
# =============================

def classification_ui():
    st.markdown("<h2 style='color: #1f77b4;'>Clasificación</h2>", unsafe_allow_html=True)
    
    # CONFIG PRINCIPAL
    st.markdown("### Configuración del Experimento")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        model_choice = st.radio("Modelo a usar", ["FLAIR", "KeepFIT"])
    with col2:
        experiment_type = st.radio("Tipo de experimento", ["zero-shot", "few-shot", "linear-probe", "fine-tuning"])
    with col3:
        dataset_choice = st.selectbox("Dataset", ["Todos", "DATASET5", "DATASET5_FC5_CALIDAD", "DATASET_FINAL5_CLEAN"])
    
    # Configurar datasets a ejecutar
    if dataset_choice == "Todos":
        datasets_to_run = ["DATASET5", "DATASET5_FC5_CALIDAD", "DATASET_FINAL5_CLEAN"]
        st.info(f"Se ejecutará el experimento en {len(datasets_to_run)} datasets")
    else:
        datasets_to_run = [dataset_choice]
    
    st.markdown("---")
    
    # Configuración específica según tipo de experimento
    zs_config = {}
    fs_config = {}
    lp_config = {}
    ft_config = {}
    
    if experiment_type == "zero-shot":
        st.markdown("**Opciones Zero-Shot:**")
        st.info("Conocimiento de dominio y proyección de características siempre activados para zero-shot")
        
        # Proyección siempre activada para ambos modelos
        zs_config["project_features"] = True
        
        # Solo mostrar opción de normalización
        zs_config["norm_features"] = st.checkbox("Normalizar características", value=True)
    
    elif experiment_type == "few-shot":
        st.markdown("**Parámetros Few-Shot (ClipAdapter):**")
        st.info("Few-shot learning entrena un adaptador residual con pocos ejemplos por clase (5-50). Usa hiperparámetros fijos del paper (epochs=40, lr=0.001, ratio=0.2).")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            fs_config["shots_per_class"] = st.number_input(
                "Shots por clase",
                min_value=1,
                max_value=100,
                value=10,
                help="Número de ejemplos por clase para entrenar el adaptador (típicamente 5-50)"
            )
        with col2:
            fs_config["folds"] = st.number_input("Folds (Few-Shot)", 1, 20, 5,
                help="Número de folds para cross-validation con diferentes muestras de shots")
        with col3:
            st.markdown("**Opciones adicionales:**")
            fs_config["load_weights"] = st.checkbox("Cargar pesos pre-entrenados", value=True, key="fs_load_weights")
            # Defaults específicos del modelo (FLAIR: proj=True, KeepFIT: proj=False)
            default_proj = (model_choice == "FLAIR")
            fs_config["project_features"] = st.checkbox("Proyectar características", value=default_proj, key="fs_project",
                help=f"Default para {model_choice}: {'ON' if default_proj else 'OFF'}")
            # Normalización siempre True por defecto en ambos modelos
            fs_config["norm_features"] = st.checkbox("Normalizar características", value=True, key="fs_norm")
    
    elif experiment_type == "linear-probe":
        st.markdown("**Parámetros Linear Probe:**")
        col1, col2, col3 = st.columns(3)
        with col1:
            train_pct = st.slider("Train ← → Test", 1, 99, 80)
            lp_config["train_percentage"] = train_pct
            lp_config["test_percentage"] = 100 - train_pct
        with col2:
            lp_config["folds"] = st.number_input("Folds (LP)", 1, 20, 5)
        with col3:
            st.markdown("**Opciones adicionales:**")
            lp_config["load_weights"] = st.checkbox("Cargar pesos pre-entrenados", value=True)
            lp_config["project_features"] = st.checkbox("Proyectar características", value=False)
            lp_config["norm_features"] = st.checkbox("Normalizar características", value=False)
    
    elif experiment_type == "fine-tuning":
        st.markdown("**Parámetros Fine-Tuning:**")
        col1, col2 = st.columns(2)
        with col1:
            ft_config["method"] = st.selectbox(
                "Estrategia",
                ["FT_bn_last", "FT_last", "FT"],
                help="FT_bn_last: solo BatchNorm último bloque (conservador)\n"
                     "FT_last: todo el último bloque (recomendado)\n"
                     "FT: full fine-tuning (más potente pero riesgo overfitting)"
            )
            train_pct = st.slider("Train ← → Test", 1, 99, 80)
            ft_config["train_percentage"] = train_pct
            ft_config["test_percentage"] = 100 - train_pct
            ft_config["folds"] = st.number_input("Folds (FT)", 1, 10, 5)
        with col2:
            ft_config["epochs"] = st.slider("Épocas", 1, 10, 5)
            ft_config["lr"] = st.select_slider(
                "Learning Rate",
                options=[1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3],
                value=1e-4 if ft_config.get("method") != "FT" else 1e-5
            )
            ft_config["patience"] = st.number_input("Early Stopping Patience", 5, 50, 10)
            
            # Validación de coherencia epochs vs patience
            if ft_config.get("patience", 10) >= ft_config.get("epochs", 5):
                st.error(f"Error de configuración detectado en la relación entre hiperparámetros. El valor de patience configurado ({ft_config.get('patience', 10)}) es mayor o igual al número de épocas ({ft_config.get('epochs', 5)}), lo que impediría que el mecanismo de early stopping se active durante el entrenamiento, anulando su función de detener el proceso cuando el modelo deje de mejorar en validación.")
            elif ft_config.get("patience", 10) > ft_config.get("epochs", 5) * 0.8:
                st.warning("La configuración actual establece un valor de patience muy próximo al número total de épocas, representando más del 80% del límite de iteraciones. Esta configuración subóptima reduce significativamente la efectividad del mecanismo de early stopping, ya que podría no tener suficiente margen temporal para detectar y actuar ante la falta de mejora en las métricas de validación.")
        
        st.markdown("**Opciones adicionales:**")
        col_opt1, col_opt2, col_opt3 = st.columns(3)
        with col_opt1:
            ft_config["load_weights"] = st.checkbox("Cargar pesos pre-entrenados", value=True)
        with col_opt2:
            ft_config["update_bn"] = st.checkbox("Actualizar BatchNorm", value=True)
        with col_opt3:
            ft_config["save_best"] = st.checkbox("Guardar mejor modelo", value=True)
    
    st.markdown("---")
    
    # Definir base_dir (nivel GIT_HUB) para construcción de paths
    base_dir = os.path.dirname(__file__)  # Nivel GIT_HUB
    
    # Importar la configuración de datasets desde FLAIR constants
    import sys
    flair_path = os.path.join(base_dir, "Implementación_modificada_modelos", "FLAIR_MODEL")
    if flair_path not in sys.path:
        sys.path.insert(0, flair_path)
    
    from local_data.constants import AVAILABLE_DATASETS, get_dataset_path
    
    # Initialize session state for execution
    if 'executing' not in st.session_state:
        st.session_state.executing = False
    
    button_label = f"Ejecutar {model_choice} {experiment_type.upper()}"
    if len(datasets_to_run) > 1:
        button_label += f" ({len(datasets_to_run)} datasets)"
    
    # Botones de ejecución e interrupción
    if st.session_state.executing:
        col_run, col_stop, col_space = st.columns([2, 1, 5])
        with col_run:
            st.button(button_label, key="run_button", disabled=True)
        with col_stop:
            if st.button("Interrumpir", key="stop_button", type="secondary"):
                st.session_state.executing = False
                st.session_state.interrupted = True
                st.rerun()
    else:
        run_clicked = st.button(button_label, key="run_button")
        if run_clicked:
            st.session_state.executing = True
            st.session_state.interrupted = False
            st.rerun()
    
    # Mostrar mensaje de interrupción debajo de los botones
    if hasattr(st.session_state, 'interrupted') and st.session_state.interrupted:
        st.warning("Ejecución interrumpida por el usuario")
        st.session_state.interrupted = False
    
    if st.session_state.executing:
        with st.spinner("Ejecutando experimento..."):
            try:
                # Track computation time
                import time
                start_time = time.time()
                
                # Initialize storage for all results
                all_results = []
                
                # Iterar sobre todos los datasets seleccionados
                for dataset_idx, current_dataset in enumerate(datasets_to_run, 1):
                    # Show dataset header at the start
                    if len(datasets_to_run) > 1:
                        st.markdown(f"### Dataset {dataset_idx}/{len(datasets_to_run)}: {current_dataset}")
                    
                    # Track time for this specific dataset
                    dataset_start_time = time.time()
                    
                    # Establecer variable de entorno para que KeepFIT use el dataset seleccionado
                    os.environ["ACTIVE_DATASET"] = current_dataset
                    
                    # Obtener el path del dataset seleccionado
                    dataset_path = get_dataset_path(current_dataset)
                    
                    # Buscar el CSV correcto (priorizar labels_for_flair.csv para compatibilidad con FLAIR)
                    csv_options = ["labels_for_flair.csv", "labels.csv"]
                    selected_csv = None
                    for csv_name in csv_options:
                        candidate = os.path.join(dataset_path.rstrip('/'), csv_name)
                        if os.path.exists(candidate):
                            selected_csv = candidate
                            break
                    
                    if selected_csv is None:
                        st.error(f"No se encontró labels_for_flair.csv ni labels.csv en {dataset_path}")
                        continue
                    
                    # Show dataset info
                    st.markdown(f"<div style='background-color: #f0f8ff; padding: 12px; border-radius: 6px; border-left: 4px solid #1f77b4;'><b>Dataset:</b> {current_dataset}<br><small>{selected_csv}</small></div>", unsafe_allow_html=True)

                    # precompute csv hash for dataset identification
                    csv_hash = calculate_csv_hash(selected_csv)
                    
                    if experiment_type == "zero-shot":
                        method = "zero_shot"
                        shots_train = "0%"
                        shots_test = "100%"
                        folds = 1
                        load_weights = True
                        domain_knowledge = True  # Siempre activado para zero-shot
                        project_features = True  # Siempre activado para ambos modelos
                        norm_features = zs_config.get("norm_features", True)
                        # KeepFIT requiere exactamente "PRUEBA_MM" - el timestamp en la carpeta evita sobrescritura
                        experiment_name_to_use = "PRUEBA" if model_choice == "FLAIR" else "PRUEBA_MM"
                        # No FT params needed
                        epochs = None
                        lr = None
                        patience = None
                        update_bn = None
                        save_best = None
                        # No few-shot params
                        shots_per_class = None
                    elif experiment_type == "few-shot":
                        method = "clipAdapter"
                        shots_per_class = int(fs_config.get('shots_per_class', 10))
                        # Para few-shot, shots_train es un número absoluto de shots por clase
                        shots_train = str(shots_per_class)
                        shots_test = "100%"  # Test siempre 100%
                        folds = int(fs_config.get('folds', 5))
                        load_weights = fs_config.get('load_weights', True)
                        domain_knowledge = True  # Siempre activado para few-shot (usa text embeddings)
                        project_features = fs_config.get('project_features', True)
                        norm_features = fs_config.get('norm_features', True)
                        experiment_name_to_use = "PRUEBA" if model_choice == "FLAIR" else "PRUEBA_MM"
                        # No FT params ni adapter params (hardcoded en el modelo)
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
                        # KeepFIT requiere exactamente "PRUEBA_MM" - el timestamp en la carpeta evita sobrescritura
                        experiment_name_to_use = "PRUEBA" if model_choice == "FLAIR" else "PRUEBA_MM"
                        # No FT params needed
                        epochs = None
                        lr = None
                        patience = None
                        update_bn = None
                        save_best = None
                        # No few-shot params
                        shots_per_class = None
                    else:  # fine-tuning
                        method = ft_config.get('method', 'FT_last')
                        shots_train = f"{ft_config.get('train_percentage', 80)}%"
                        shots_test = f"{ft_config.get('test_percentage', 20)}%"
                        folds = int(ft_config.get('folds', 5))
                        load_weights = ft_config.get('load_weights', True)
                        domain_knowledge = False
                        project_features = False
                        norm_features = False
                        # KeepFIT requiere exactamente "PRUEBA_MM" - el timestamp en la carpeta evita sobrescritura
                        experiment_name_to_use = "PRUEBA" if model_choice == "FLAIR" else "PRUEBA_MM"
                        # FT specific params
                        epochs = int(ft_config.get('epochs', 50))
                        lr = float(ft_config.get('lr', 1e-4))
                        patience = int(ft_config.get('patience', 10))
                        update_bn = ft_config.get('update_bn', True)
                        save_best = ft_config.get('save_best', True)
                        # No few-shot params
                        shots_per_class = None

                    # Construir configuración para el hash
                    config_for_hash = {}
                    if experiment_type == "zero-shot":
                        config_for_hash = {
                            'folds': folds,
                            'project_features': project_features,
                            'norm_features': norm_features,
                            'domain_knowledge': domain_knowledge
                        }
                    elif experiment_type == "few-shot":
                        config_for_hash = {
                            'shots_per_class': shots_per_class,
                            'folds': folds,
                            'project_features': project_features,
                            'norm_features': norm_features
                        }
                    elif experiment_type == "linear-probe":
                        config_for_hash = {
                            'train_pct': lp_config.get('train_percentage', 80),
                            'folds': folds,
                            'project_features': project_features,
                            'norm_features': norm_features,
                            'load_weights': load_weights
                        }
                    else:  # fine-tuning
                        config_for_hash = {
                            'method': method,
                            'train_pct': ft_config.get('train_percentage', 80),
                            'epochs': epochs,
                            'lr': lr,
                            'folds': folds,
                            'patience': patience,
                            'load_weights': load_weights,
                            'update_bn': update_bn,
                            'save_best': save_best
                        }
                    
                    # Calcular hash del experimento
                    exp_hash = get_experiment_hash(model_choice, current_dataset, experiment_type, config_for_hash)
                    
                    # Verificar si ya existe en caché
                    cached_result = load_experiment_from_cache(exp_hash, expected_model=model_choice)
                    
                    if cached_result:
                        st.success(f"✓ Experimento recuperado del caché (guardado el {cached_result.get('timestamp', 'fecha desconocida')})")
                        st.info(f"Hash del experimento: {exp_hash[:8]}...")
                        
                        # Usar métricas del caché
                        metrics = cached_result
                        metrics_json_path = cached_result.get('results_path', 'cache')
                        
                        # El tiempo de ejecución ya está en las métricas cacheadas
                        dataset_elapsed_time = cached_result.get('computation_time', 0)
                    else:
                        # Ejecutar experimento nuevo
                        st.info(f"Ejecutando {experiment_type} con {model_choice} en {current_dataset}...")
                        st.caption(f"Hash del experimento: {exp_hash[:8]}... (se guardará en caché)")
                        
                        try:
                            # Seleccionar el módulo correcto
                            model_module = flair_model if model_choice == "FLAIR" else keepfit_model
                            
                            # Llamar a la función unificada
                            result = model_module.run_experiment(
                                experiment_name=experiment_name_to_use,
                                dataset_name=current_dataset,
                                experiment_type=experiment_type,
                                train_percentage=lp_config.get('train_percentage', ft_config.get('train_percentage', 80)) if experiment_type != "few-shot" else None,
                                test_percentage=lp_config.get('test_percentage', ft_config.get('test_percentage', 20)) if experiment_type != "few-shot" else None,
                                folds=folds,
                                shots_per_class=shots_per_class,
                                load_weights=load_weights,
                                domain_knowledge=domain_knowledge,
                                project_features=project_features,
                                norm_features=norm_features,
                                epochs=epochs if epochs is not None else 50,
                                lr=lr if lr is not None else 1e-4,
                                patience=patience if patience is not None else 10,
                                update_bn=update_bn if update_bn is not None else True,
                                save_best=save_best if save_best is not None else True,
                                method=method if experiment_type == "fine-tuning" else "FT_last",
                                data_root_path=dataset_path
                            )
                            
                            if not result['success']:
                                st.error(f"Error en ejecución: {result.get('error', 'Error desconocido')}")
                                with st.expander("Ver logs de error"):
                                    st.code(result.get('stderr', 'No stderr disponible'))
                                continue
                            
                            # Obtener métricas del resultado
                            metrics = result['metrics']
                            metrics_json_path = result['metrics_file']
                            
                            # Calcular tiempo de ejecución
                            dataset_elapsed_time = time.time() - dataset_start_time
                            
                            # Guardar en caché
                            if 'computation_time' not in metrics or metrics['computation_time'] == 0:
                                metrics['computation_time'] = dataset_elapsed_time
                            
                            metrics['dataset'] = current_dataset
                            metrics['model'] = model_choice
                            metrics['experiment_type'] = experiment_type
                            metrics['config'] = config_for_hash
                            metrics['results_path'] = metrics_json_path
                            
                            save_experiment_to_cache(exp_hash, metrics, model_name=model_choice)
                            st.success(f"✓ Resultado guardado en caché con hash {exp_hash[:8]}...")
                            
                        except Exception as e:
                            st.error(f"Error ejecutando experimento: {e}")
                            import traceback
                            st.code(traceback.format_exc())
                            continue

                    # Asegurar que métricas tienen todos los campos necesarios
                    if 'dataset' not in metrics:
                        metrics['dataset'] = current_dataset
                    if 'model' not in metrics:
                        metrics['model'] = model_choice
                    if 'experiment_type' not in metrics:
                        metrics['experiment_type'] = experiment_type
                    if 'config' not in metrics:
                        metrics['config'] = config_for_hash
                    
                    # Store results for this dataset
                    all_results.append(metrics)
                    
                    st.success(f"Métricas de {current_dataset} cargadas.")
                    
                    # Display metrics table
                    st.markdown(f"### Métricas del Experimento - {current_dataset}")
                    
                    # Format computation time
                    hours = int(dataset_elapsed_time // 3600)
                    minutes = int((dataset_elapsed_time % 3600) // 60)
                    seconds = int(dataset_elapsed_time % 60)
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
                        st.markdown("### Matriz de Confusión (Heatmap)")
                        cm = np.array(metrics['cm_avg'])
                        df_cm = pd.DataFrame(
                            cm,
                            index=["NORMAL", "GLAUCOMA"],
                            columns=["Pred: NORMAL", "Pred: GLAUCOMA"]
                        )
                        import matplotlib.pyplot as plt
                        import seaborn as sns
                        fig, ax = plt.subplots(figsize=(4.5, 4.5))  # Tamaño medio fijo
                        sns.heatmap(df_cm, annot=True, fmt='.2f', cmap='Blues', cbar=True, ax=ax, square=True)
                        ax.set_xlabel('Predicción')
                        ax.set_ylabel('Real')
                        ax.set_title('Matriz de Confusión')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                    
                    # Display training history plots if available (fine-tuning only)
                    if experiment_type == "fine-tuning" and 'history' in metrics:
                        st.markdown("### Curvas de Entrenamiento")
                        st.info("Las curvas de entrenamiento estarán disponibles próximamente.")
                        # TODO: Implementar visualización de curvas de entrenamiento
                        # try:
                        #     # Buscar imagen de gráficas guardada
                        #     results_dir = os.path.dirname(metrics_json_path)
                        #     plot_path = os.path.join(results_dir, 'training_history.png')
                        #     
                        #     # Verificar si hay datos válidos en history
                        #     if not metrics['history'] or 'train_loss' not in metrics['history']:
                        #         st.info("No hay datos de historial de entrenamiento en las métricas.")
                        #     elif not os.path.exists(plot_path):
                        #         # Si no existe, generarla y guardarla
                        #         st.info("Generando gráficas de entrenamiento...")
                        #         saved_path = plot_training_history(metrics['history'], experiment_type, save_path=plot_path)
                        #         if saved_path and os.path.exists(saved_path):
                        #             st.image(saved_path, use_column_width=True)
                        #             st.success(f"Gráfica guardada en: {saved_path}")
                        #         else:
                        #             st.warning("No se pudo generar la gráfica de entrenamiento.")
                        #         # Cargar y mostrar la imagen guardada
                        #         st.image(plot_path, use_column_width=True)
                        # except Exception as e:
                        #     st.error(f"Error al visualizar las gráficas: {e}")
                        #     import traceback
                        #     st.code(traceback.format_exc())
                    
                    # Add separator between datasets (still inside the loop)
                    if dataset_idx < len(datasets_to_run):
                        st.markdown("---")
                
                # End of the for loop - All datasets processed
                total_elapsed = time.time() - start_time
                
                # Save all results to session state
                if len(all_results) == 1:
                    # Single dataset - maintain backward compatibility
                    st.session_state['metrics_data'] = all_results[0]
                    st.session_state['results_path'] = all_results[0]['results_path']
                else:
                    # Multiple datasets - store all results
                    st.session_state['metrics_data'] = all_results
                    st.session_state['results_path'] = [r['results_path'] for r in all_results]
                
                st.success(f"Experimentos completados en {total_elapsed/60:.1f} minutos")
                st.session_state.executing = False

            except Exception as e:
                st.session_state.executing = False  # Reset on error
                st.error(f"Error en ejecución: {e}")



# =============================
# Exploración UI
# =============================

def exploration_ui():
    st.markdown("<h2 style='color: #1f77b4;'>Análisis de Resultados</h2>", unsafe_allow_html=True)
    
    # Crear tabs para vista simple y comparación
    tab_simple, tab_compare = st.tabs(["Exploración", "Comparación"])
    
    with tab_simple:
        exploration_simple_view()
    
    with tab_compare:
        exploration_compare_view()


def exploration_simple_view():
    import matplotlib.pyplot as plt
    import seaborn as sns
    base_dir = os.path.join(os.path.dirname(__file__), "..")
    base_workspace = os.path.dirname(base_dir)
    
    # Paths a los CSVs de cada dataset
    csv_dataset5 = os.path.join(base_dir, "Datasets_generados", "DATASET5", "labels.csv")
    csv_dataset5_calidad = os.path.join(base_dir, "Datasets_generados", "DATASET5_FC5_CALIDAD", "labels.csv")
    csv_final5_clean = os.path.join(base_dir, "Datasets_generados", "DATASET_FINAL5_CLEAN", "labels.csv")
    
    # Calcular hashes
    hash_dataset5 = calculate_csv_hash(csv_dataset5)
    hash_dataset5_calidad = calculate_csv_hash(csv_dataset5_calidad)
    hash_final5_clean = calculate_csv_hash(csv_final5_clean)

    def list_cache_experiments():
        """Lista todos los experimentos del caché que no estén duplicados en los directorios"""
        cache_rows = []
        
        if not os.path.isdir(CACHE_DIR):
            return cache_rows
        
        for cache_file in os.listdir(CACHE_DIR):
            if not cache_file.endswith('.json'):
                continue
            
            cache_path = os.path.join(CACHE_DIR, cache_file)
            try:
                with open(cache_path, 'r', encoding='utf-8') as f:
                    cache_data = json.load(f)
                
                # Extraer información del experimento
                model_name = cache_data.get('model', 'Unknown')
                dataset = cache_data.get('dataset', 'Desconocido')
                experiment_type = cache_data.get('experiment_type', 'unknown')
                config = cache_data.get('config', {})
                
                # Normalizar experiment_type
                if experiment_type == 'linear-probe' or experiment_type == 'lp':
                    experiment_type_display = 'Linear Probing'
                elif experiment_type == 'few-shot':
                    experiment_type_display = 'Few-Shot (ClipAdapter)'
                elif experiment_type == 'zero-shot':
                    experiment_type_display = 'zero-shot'
                elif 'FT' in str(experiment_type).upper() or experiment_type in ['FT_bn_last', 'FT_last', 'FT']:
                    experiment_type_display = 'fine-tuning'
                else:
                    experiment_type_display = experiment_type
                
                # Extraer parámetros
                folds = config.get('folds', cache_data.get('folds'))
                lr = config.get('lr', cache_data.get('lr'))
                epochs = config.get('epochs', cache_data.get('epochs'))
                method = config.get('method', cache_data.get('method'))
                train_pct = config.get('train_pct', cache_data.get('train_pct'))
                project_features = config.get('project_features', cache_data.get('project_features'))
                norm_features = config.get('norm_features', cache_data.get('norm_features'))
                
                # Calcular shots_train y shots_test según tipo de experimento
                shots_train = None
                shots_test = None
                if experiment_type_display == 'zero-shot':
                    shots_train = '0%'
                    shots_test = '100%'
                elif experiment_type_display == 'Few-Shot (ClipAdapter)':
                    # Para few-shot, buscar shots_per_class en config
                    shots_per_class = config.get('shots_per_class', config.get('shots_train'))
                    if shots_per_class:
                        shots_train = f"{shots_per_class} shots/class"
                    else:
                        shots_train = "10 shots/class"  # default
                    # Extraer shots_test del config o del cache_data directamente
                    shots_test = config.get('shots_test', cache_data.get('shots_test', '80%'))
                elif train_pct:
                    shots_train = f"{train_pct}%"
                    shots_test = f"{100 - train_pct}%"
                
                # Solo agregar si el dataset NO es "Desconocido"
                if dataset and dataset != "Desconocido":
                    cache_rows.append({
                    "model": model_name,
                    "computation_time": cache_data.get("computation_time"),
                    "path": cache_path,
                    "dataset": dataset,
                    "experiment_type": experiment_type_display,
                    "shots_train": shots_train,
                    "shots_test": shots_test,
                    "folds": folds,
                    "lr": lr,
                    "epochs": epochs,
                    "method": method,
                    "train_pct": train_pct,
                    "project_features": project_features,
                    "norm_features": norm_features,
                    "aca": cache_data.get("aca_avg"),
                    "kappa": cache_data.get("kappa_avg"),
                    "f1": cache_data.get("f1_avg_avg"),
                    "auc": cache_data.get("auc_avg_avg"),
                    "metrics_raw": cache_data,
                    "source": "cache"
                    })
            except Exception as e:
                continue
        
        return cache_rows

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

        # detect ClipAdapter / few-shot
        if "clipadapter" in name or "method_clipadapter" in name:
            info["type"] = "Few-Shot (ClipAdapter)"
            
            # For few-shot, shots_train is absolute number, not percentage
            m = re.search(r"shots[_-]?train[_-]?(\d{1,3})", name)
            if m:
                info["shots_train"] = f"{m.group(1)} shots/class"
            else:
                info["shots_train"] = "10 shots/class"  # default
            
            info["shots_test"] = "100%"
            return info

        # detect LP / linear probing
        if "lp" in name or "linear" in name or "shots_train" in name or "method_lp" in name:
            info["type"] = "Linear Probing"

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
            root = os.path.join(base_dir, "Implementación_modificada_modelos", "FLAIR_MODEL", "local_data", "results", "transferability")
        else:
            root = os.path.join(base_dir, "Implementación_modificada_modelos", "MM-Retinal", "KeepFIT", "KeepFIT-CFP", "results", "transferability")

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
            
            # First, check if dataset is stored in metrics file (from batch experiments)
            if metrics and 'dataset' in metrics and metrics['dataset'] and metrics['dataset'] != 'Desconocido':
                ds = metrics['dataset']
            else:
                # Si no está en metrics.json, intentar obtenerlo del caché usando el hash
                dataset_from_cache = None
                if metrics:
                    # Intentar calcular hash si tenemos la configuración
                    try:
                        config_data = metrics.get('config', {})
                        experiment_type = metrics.get('experiment_type', '')
                        
                        # Necesitamos dataset_hash si está disponible
                        dataset_hash = metrics.get('dataset_hash', '')
                        
                        if config_data and experiment_type:
                            # Construir configuración para hash (simplificada, puede no coincidir exactamente)
                            # Buscar el hash en el cache_hash si está almacenado
                            if 'cache_hash' in metrics:
                                cache_hash = metrics['cache_hash']
                            else:
                                # Si no hay cache_hash, intentar buscarlo por dataset_hash en todos los cachés
                                for cache_file in os.listdir(CACHE_DIR):
                                    if cache_file.endswith('.json'):
                                        cache_path = os.path.join(CACHE_DIR, cache_file)
                                        try:
                                            with open(cache_path, 'r', encoding='utf-8') as cf:
                                                cache_data = json.load(cf)
                                                # Comparar por metrics_file o dataset_hash
                                                if cache_data.get('metrics_file') == metrics_file or \
                                                   (dataset_hash and cache_data.get('dataset_hash') == dataset_hash):
                                                    dataset_from_cache = cache_data.get('dataset')
                                                    if dataset_from_cache and dataset_from_cache != 'Desconocido':
                                                        break
                                        except Exception:
                                            continue
                            
                            # Si encontramos cache_hash directamente, cargar ese archivo
                            if 'cache_hash' in metrics and not dataset_from_cache:
                                cache_hash = metrics['cache_hash']
                                cache_file_path = os.path.join(CACHE_DIR, f"{cache_hash}.json")
                                if os.path.exists(cache_file_path):
                                    try:
                                        with open(cache_file_path, 'r', encoding='utf-8') as cf:
                                            cache_data = json.load(cf)
                                            dataset_from_cache = cache_data.get('dataset')
                                    except Exception:
                                        pass
                    except Exception:
                        pass
                
                if dataset_from_cache and dataset_from_cache != 'Desconocido':
                    ds = dataset_from_cache
                    # Actualizar el metrics.json con el dataset del caché
                    if metrics:
                        metrics['dataset'] = ds
                        try:
                            with open(metrics_file, 'w', encoding='utf-8') as f:
                                json.dump(metrics, f, indent=2)
                        except Exception:
                            pass  # No es crítico si falla la actualización
                else:
                    # Try regex to extract dataset name from token like "dataset_DATASET5"
                    m = re.search(r"dataset_(DATASET_\w+)", d)
                    if m:
                        ds_token = m.group(1)
                        if "FINAL5_CLEAN" in ds_token:
                            ds = "DATASET_FINAL5_CLEAN"
                        elif "5_FC5_CALIDAD" in ds_token:
                            ds = "DATASET5_FC5_CALIDAD"
                        elif ds_token == "DATASET5":
                            ds = "DATASET5"
                        else:
                            ds = ds_token
                    elif f"csv_{hash_final5_clean}" in d:
                        ds = "DATASET_FINAL5_CLEAN"
                    elif f"csv_{hash_dataset5_calidad}" in d:
                        ds = "DATASET5_FC5_CALIDAD"
                    elif f"csv_{hash_dataset5}" in d:
                        ds = "DATASET5"
                    else:
                        # fallback: check known name snippets
                        lname = d.lower()
                        if "final5_clean" in lname:
                            ds = "DATASET_FINAL5_CLEAN"
                        elif "5_fc5_calidad" in lname:
                            ds = "DATASET5_FC5_CALIDAD"
                        elif lname.endswith("dataset5") or "dataset5" in lname:
                            ds = "DATASET5"

            exp_info = parse_experiment_from_name(d)
            
            # Extraer parámetros importantes de metrics si están disponibles
            config = metrics.get('config', {}) if metrics else {}
            folds = config.get('folds', None)
            lr = config.get('lr', None)
            epochs = config.get('epochs', None)
            method = config.get('method', None)
            train_pct = config.get('train_pct', None)
            project_features = config.get('project_features', None)
            norm_features = config.get('norm_features', None)
            
            # Si no están en config, intentar extraer del propio metrics
            if folds is None and metrics:
                folds = metrics.get('folds', None)
            if method is None and metrics:
                method = metrics.get('method', None)

            # Solo agregar si el dataset NO es "Desconocido"
            if ds and ds != "Desconocido":
                rows.append({
                    "model": model_name,
                    "folder": d,
                    "path": p,
                    "dataset": ds,
                    "experiment_type": exp_info.get("type"),
                    "shots_train": exp_info.get("shots_train"),
                    "shots_test": exp_info.get("shots_test"),
                    "folds": folds,
                    "lr": lr,
                    "epochs": epochs,
                    "method": method,
                    "train_pct": train_pct,
                    "project_features": project_features,
                    "norm_features": norm_features,
                    "aca": metrics.get("aca_avg") if metrics else None,
                    "kappa": metrics.get("kappa_avg") if metrics else None,
                    "f1": metrics.get("f1_avg_avg") if metrics else None,
                    "auc": metrics.get("auc_avg_avg") if metrics else None,
                    "metrics_raw": metrics,
                    "source": "directory"
                })
        return rows

    col_filter1, col_filter2, col_filter3 = st.columns(3)
    with col_filter1:
        view_choice = st.selectbox("Filtrar por modelo:", ["Todos", "FLAIR", "KeepFIT"], index=0)
    with col_filter2:
        dataset_filter = st.selectbox("Filtrar por dataset:", 
                                      ["Todos", "DATASET5", "DATASET5_FC5_CALIDAD", "DATASET_FINAL5_CLEAN"], 
                                      index=0)
    with col_filter3:
        experiment_type_filter = st.selectbox("Filtrar por tipo de transferencia:", 
                                              ["Todos", "zero-shot", "few-shot", "linear-probe", "fine-tuning"], 
                                              index=0)
    st.markdown("---")

    # Solo obtener experimentos del caché (más confiable y sin duplicados)
    all_rows = list_cache_experiments()

    # --- Filtros adicionales según tipo de transferencia seleccionado ---
    param_filters = {}
    # Filtros para linear-probe
    if experiment_type_filter == "linear-probe":
        lp_rows = [r for r in all_rows if r["experiment_type"] in ["linear-probe", "Linear Probing"]]
        train_pct_options = sorted(set(r.get("train_pct") for r in lp_rows if r.get("train_pct") is not None))
        folds_options = sorted(set(r.get("folds") for r in lp_rows if r.get("folds") is not None))
        lr_options = sorted(set(r.get("lr") for r in lp_rows if r.get("lr") is not None))
        epochs_options = sorted(set(r.get("epochs") for r in lp_rows if r.get("epochs") is not None))

        col_lp1, col_lp2, col_lp3, col_lp4 = st.columns(4)
        with col_lp1:
            train_pct_sel = st.selectbox("% Train", ["Todos"] + [str(x) for x in train_pct_options], key="lp_train_pct")
        with col_lp2:
            folds_sel = st.selectbox("Folds", ["Todos"] + [str(x) for x in folds_options], key="lp_folds")
        with col_lp3:
            lr_sel = st.selectbox("Learning Rate", ["Todos"] + [f"{x:.1e}" for x in lr_options], key="lp_lr")
        with col_lp4:
            epochs_sel = st.selectbox("Epochs", ["Todos"] + [str(x) for x in epochs_options], key="lp_epochs")

        param_filters = {
            "train_pct": None if train_pct_sel == "Todos" else float(train_pct_sel),
            "folds": None if folds_sel == "Todos" else int(folds_sel),
            "lr": None if lr_sel == "Todos" else float(lr_sel),
            "epochs": None if epochs_sel == "Todos" else int(epochs_sel),
        }
    # Filtros para few-shot
    elif experiment_type_filter == "few-shot":
        fs_rows = [r for r in all_rows if r["experiment_type"] in ["few-shot", "Few-Shot (ClipAdapter)"]]
        shots_train_options = sorted(set(r.get("shots_train") for r in fs_rows if r.get("shots_train") is not None))
        folds_options = sorted(set(r.get("folds") for r in fs_rows if r.get("folds") is not None))
        lr_options = sorted(set(r.get("lr") for r in fs_rows if r.get("lr") is not None))
        epochs_options = sorted(set(r.get("epochs") for r in fs_rows if r.get("epochs") is not None))

        col_fs1, col_fs2, col_fs3, col_fs4 = st.columns(4)
        with col_fs1:
            shots_train_sel = st.selectbox("Shots por clase", ["Todos"] + [str(x) for x in shots_train_options], key="fs_shots_train")
        with col_fs2:
            folds_sel = st.selectbox("Folds", ["Todos"] + [str(x) for x in folds_options], key="fs_folds")
        with col_fs3:
            lr_sel = st.selectbox("Learning Rate", ["Todos"] + [f"{x:.1e}" for x in lr_options], key="fs_lr")
        with col_fs4:
            epochs_sel = st.selectbox("Epochs", ["Todos"] + [str(x) for x in epochs_options], key="fs_epochs")

        param_filters = {
            "shots_train": None if shots_train_sel == "Todos" else int(shots_train_sel),
            "folds": None if folds_sel == "Todos" else int(folds_sel),
            "lr": None if lr_sel == "Todos" else float(lr_sel),
            "epochs": None if epochs_sel == "Todos" else int(epochs_sel),
        }
    # Filtros para zero-shot
    elif experiment_type_filter == "zero-shot":
        zs_rows = [r for r in all_rows if r["experiment_type"] in ["zero-shot", "Zero-Shot"]]
        norm_options = sorted(set(r.get("norm_features") for r in zs_rows if r.get("norm_features") is not None))
        project_options = sorted(set(r.get("project_features") for r in zs_rows if r.get("project_features") is not None))

        col_zs1, col_zs2 = st.columns(2)
        with col_zs1:
            norm_sel = st.selectbox("Normalización", ["Todos"] + [str(x) for x in norm_options], key="zs_norm")
        with col_zs2:
            project_sel = st.selectbox("Proyección", ["Todos"] + [str(x) for x in project_options], key="zs_proj")

        param_filters = {
            "norm_features": None if norm_sel == "Todos" else norm_sel,
            "project_features": None if project_sel == "Todos" else project_sel,
        }
    # Filtros para fine-tuning
    elif experiment_type_filter == "fine-tuning":
        ft_rows = [r for r in all_rows if r["experiment_type"] in ["fine-tuning", "Fine-Tuning"]]
        method_options = sorted(set(r.get("method") for r in ft_rows if r.get("method") is not None))
        lr_options = sorted(set(r.get("lr") for r in ft_rows if r.get("lr") is not None))
        epochs_options = sorted(set(r.get("epochs") for r in ft_rows if r.get("epochs") is not None))

        col_ft1, col_ft2, col_ft3 = st.columns(3)
        with col_ft1:
            method_sel = st.selectbox("Método FT", ["Todos"] + [str(x) for x in method_options], key="ft_method")
        with col_ft2:
            lr_sel = st.selectbox("Learning Rate", ["Todos"] + [f"{x:.1e}" for x in lr_options], key="ft_lr")
        with col_ft3:
            epochs_sel = st.selectbox("Epochs", ["Todos"] + [str(x) for x in epochs_options], key="ft_epochs")

        param_filters = {
            "method": None if method_sel == "Todos" else method_sel,
            "lr": None if lr_sel == "Todos" else float(lr_sel),
            "epochs": None if epochs_sel == "Todos" else int(epochs_sel),
        }
    
    # Filtrar por modelo
    if view_choice != "Todos":
        all_rows = [r for r in all_rows if r["model"] == view_choice]
    
    # Función para normalizar valores en comparación
    def normalize_for_comparison(val):
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return None
        return val
    
    # Eliminar duplicados basados en signature completa incluyendo shots_test
    seen_signatures = set()
    unique_rows = []
    for r in all_rows:
        sig = (r["model"], r["dataset"], r["experiment_type"], 
               normalize_for_comparison(r.get("train_pct")), 
               r.get("shots_train"),
               r.get("shots_test"),  # Incluir % de test en la comparación
               normalize_for_comparison(r.get("folds")), 
               normalize_for_comparison(r.get("lr")), 
               normalize_for_comparison(r.get("epochs")),
               r.get("project_features"),  # Incluir configuración de proyección
               r.get("norm_features"))     # Incluir configuración de normalización
        if sig not in seen_signatures:
            seen_signatures.add(sig)
            unique_rows.append(r)
    
    all_rows = unique_rows

    if dataset_filter != "Todos":
        all_rows = [r for r in all_rows if r["dataset"] == dataset_filter]
    
    if experiment_type_filter != "Todos":
        # Normalizar el filtro para la comparación
        if experiment_type_filter == "linear-probe":
            all_rows = [r for r in all_rows if r["experiment_type"] in ["linear-probe", "Linear Probing"]]
        elif experiment_type_filter == "few-shot":
            all_rows = [r for r in all_rows if r["experiment_type"] in ["few-shot", "Few-Shot (ClipAdapter)"]]
        else:
            all_rows = [r for r in all_rows if r["experiment_type"] == experiment_type_filter]

    # Aplicar filtros de parámetros si corresponde
    # Aplicar filtros de parámetros si corresponde
    if experiment_type_filter == "linear-probe" and param_filters:
        if param_filters["train_pct"] is not None:
            all_rows = [r for r in all_rows if r.get("train_pct") == param_filters["train_pct"]]
        if param_filters["folds"] is not None:
            all_rows = [r for r in all_rows if r.get("folds") == param_filters["folds"]]
        if param_filters["lr"] is not None:
            all_rows = [r for r in all_rows if r.get("lr") == param_filters["lr"]]
        if param_filters["epochs"] is not None:
            all_rows = [r for r in all_rows if r.get("epochs") == param_filters["epochs"]]
    elif experiment_type_filter == "few-shot" and param_filters:
        if param_filters["shots_train"] is not None:
            all_rows = [r for r in all_rows if r.get("shots_train") == param_filters["shots_train"]]
        if param_filters["folds"] is not None:
            all_rows = [r for r in all_rows if r.get("folds") == param_filters["folds"]]
        if param_filters["lr"] is not None:
            all_rows = [r for r in all_rows if r.get("lr") == param_filters["lr"]]
        if param_filters["epochs"] is not None:
            all_rows = [r for r in all_rows if r.get("epochs") == param_filters["epochs"]]
    elif experiment_type_filter == "zero-shot" and param_filters:
        if param_filters["norm_features"] is not None:
            all_rows = [r for r in all_rows if r.get("norm_features") == param_filters["norm_features"]]
        if param_filters["project_features"] is not None:
            all_rows = [r for r in all_rows if r.get("project_features") == param_filters["project_features"]]
    elif experiment_type_filter == "fine-tuning" and param_filters:
        if param_filters["method"] is not None:
            all_rows = [r for r in all_rows if r.get("method") == param_filters["method"]]
        if param_filters["lr"] is not None:
            all_rows = [r for r in all_rows if r.get("lr") == param_filters["lr"]]
        if param_filters["epochs"] is not None:
            all_rows = [r for r in all_rows if r.get("epochs") == param_filters["epochs"]]

    if not all_rows:
        st.warning("No se encontraron resultados para los filtros seleccionados.")
        return

    st.markdown("<h3 style='color: #1f77b4;'>Resultados encontrados</h3>", unsafe_allow_html=True)
    
    # Mostrar estadísticas de experimentos
    st.info(f"Total de experimentos encontrados: **{len(all_rows)}**")
    
    # Crear DataFrame para estadísticas
    df_view = pd.DataFrame([{
        "Modelo": r["model"],
        "Dataset": r["dataset"],
        "Tipo experimento": r["experiment_type"],
        "Train %": r.get("train_pct") if r.get("train_pct") is not None else r["shots_train"],
        "Folds": r.get("folds"),
        "Method": r.get("method"),
        "LR": f"{r.get('lr'):.1e}" if r.get('lr') is not None else None,
        "Epochs": r.get("epochs"),
        "Proj": r.get("project_features"),
        "Norm": r.get("norm_features"),
        "AUC": f"{r['auc']:.3f}" if r["auc"] is not None else None,
        "F1": f"{r['f1']:.3f}" if r["f1"] is not None else None,
        "ACA": f"{r['aca']:.3f}" if r["aca"] is not None else None,
        "Kappa": f"{r['kappa']:.3f}" if r["kappa"] is not None else None,
        "Tiempo": f"{r.get('computation_time', 0):.2f}s" if r.get('computation_time') is not None else None
    } for r in all_rows])
    
    # Eliminar columnas que están completamente vacías (todos None)
    cols_to_drop = []
    for col in ['Method', 'LR', 'Epochs']:
        if df_view[col].isna().all() or (df_view[col] == 'None').all():
            cols_to_drop.append(col)
    
    if cols_to_drop:
        df_view = df_view.drop(columns=cols_to_drop)
    
    # Mostrar resumen de parámetros únicos (solo si las columnas existen)
    col_stats1, col_stats2, col_stats3 = st.columns(3)
    with col_stats1:
        unique_folds = [x for x in df_view['Folds'].dropna().unique() if pd.notna(x)]
        if len(unique_folds) > 0:
            st.metric("Configuraciones de Folds", len(unique_folds))
            st.caption(f"Valores: {sorted([int(x) for x in unique_folds])}")
    with col_stats2:
        if 'LR' in df_view.columns:
            unique_lr = df_view['LR'].dropna().unique()
            if len(unique_lr) > 0:
                st.metric("Learning Rates distintos", len(unique_lr))
    with col_stats3:
        if 'Epochs' in df_view.columns:
            unique_epochs = [x for x in df_view['Epochs'].dropna().unique() if pd.notna(x)]
            if len(unique_epochs) > 0:
                st.metric("Valores de Epochs", len(unique_epochs))
                st.caption(f"Valores: {sorted([int(x) for x in unique_epochs])}")
    

    # Si todos los experimentos mostrados son Few-Shot (ClipAdapter), eliminar la columna 'Proj' si existe
    if (df_view['Tipo experimento'] == 'Few-Shot (ClipAdapter)').all() and 'Proj' in df_view.columns:
        df_view = df_view.drop(columns=['Proj'])
        final_cols = [c for c in ["Proj", "Norm", "AUC", "F1", "ACA", "Kappa", "Tiempo"] if c != 'Proj']
    else:
        final_cols = ["Proj", "Norm", "AUC", "F1", "ACA", "Kappa", "Tiempo"]

    base_cols = ["Modelo", "Dataset", "Tipo experimento", "Train %", "Folds"]
    optional_cols = ["Method", "LR", "Epochs"]
    col_order = base_cols + [c for c in optional_cols if c in df_view.columns] + final_cols
    df_view = df_view[[c for c in col_order if c in df_view.columns]]

    # Ordenar primero por Modelo, luego por Dataset y luego por Métrica (AUC, F1, ACA, Kappa)
    sort_cols = ["Modelo", "Dataset", "AUC", "F1", "ACA", "Kappa"]
    sort_cols = [col for col in sort_cols if col in df_view.columns]
    df_view = df_view.sort_values(by=sort_cols, ascending=[True, True, False, False, False, False])

    # Destacar mejores resultados
    styled_df = df_view.style.highlight_max(subset=['AUC', 'F1', 'ACA', 'Kappa'], color='lightgreen')
    st.dataframe(styled_df, use_container_width=True)
    
    # Botón de descarga CSV
    csv_data = df_view.to_csv(index=False)
    st.download_button(
        label="Descargar resultados como CSV",
        data=csv_data,
        file_name=f"exploracion_resultados_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )

    # Añadir opción neutra al selectbox - justo debajo de la tabla
    options = ["--"] + df_view.index.tolist()
    sel = st.selectbox("Selecciona una fila para ver detalles", options)
    
    # Nueva sección: Visualización de resultados de todos los experimentos
    st.markdown("---")
    st.markdown("<h3 style='color: #1f77b4;'>Visualización de Resultados</h3>", unsafe_allow_html=True)
    st.markdown("Gráficas comparativas de todos los experimentos en la tabla (según filtros aplicados)")
    
    # Filtrar los experimentos que tienen métricas válidas
    valid_experiments = []
    for idx, r in enumerate(all_rows):
        if r.get('aca') is not None and r.get('auc') is not None:
            r['tabla_row_idx'] = idx  # Guardar índice de la fila en la tabla
            valid_experiments.append(r)
    
    if not valid_experiments:
        st.warning("No hay experimentos con métricas válidas para visualizar")
    else:
        # Apartado General si el filtro de tipo de transferencia es 'Todos'
        if experiment_type_filter == "Todos":

            st.markdown("<h4 style='color: #1f77b4;'>General</h4>", unsafe_allow_html=True)
            st.markdown("Opciones de visualización general sobre todos los experimentos filtrados:")
            general_viz_option = st.radio(
                "Tipo de visualización general:",
                [
                    "Gráfica completa",
                    "Top 5 experimentos",
                    "Comparación por Modelo",
                    "Comparación por Dataset",
                    "Comparación por tipo de transferencia",
                    "Comparación de Tiempos (KeepFIT vs FLAIR)"
                ],
                key="viz_general",
                horizontal=False
            )

            # Preparar DataFrame general
            df_general = pd.DataFrame([{
                'Modelo': e.get('model'),
                'Dataset': e.get('dataset'),
                'ACA': e.get('aca'),
                'Kappa': e.get('kappa'),
                'F1': e.get('f1'),
                'AUC': e.get('auc'),
                'Tipo': e.get('experiment_type'),
                'idx_original': e.get('tabla_row_idx')
            } for e in valid_experiments])
            df_general = df_general.sort_values('AUC', ascending=False).reset_index(drop=True)
            color_map = {'FLAIR': '#1f77b4', 'KeepFIT': '#ff7f0e'}

            if general_viz_option == "Gráfica completa":
                def get_alpha_for_dataset(dataset_name):
                    ds_lower = str(dataset_name).lower()
                    if "dataset5_fc5_calidad" in ds_lower or "fc5_calidad" in ds_lower:
                        return 1.0
                    elif "final5_clean" in ds_lower:
                        return 0.7
                    elif "dataset5" in ds_lower:
                        return 0.4
                    return 0.8

                fig, axes = plt.subplots(2, 2, figsize=(16, 12))
                axes = axes.flatten()
                for idx, metric in enumerate(['ACA', 'Kappa', 'F1', 'AUC']):
                    colors = [color_map.get(model, '#gray') for model in df_general['Modelo']]
                    alphas = [get_alpha_for_dataset(ds) for ds in df_general['Dataset']]
                    for i, (idx_row, row) in enumerate(df_general.iterrows()):
                        axes[idx].bar(i, row[metric], color=colors[i], alpha=alphas[i])
                    axes[idx].set_title(f'{metric}', fontsize=14, fontweight='bold')
                    labels = [f"Fila {row['idx_original']}" for _, row in df_general.iterrows()]
                    axes[idx].set_xticks(range(len(df_general)))
                    axes[idx].set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
                    axes[idx].set_xlabel('Número de Fila', fontsize=10)
                    axes[idx].set_ylabel(metric, fontsize=11)
                    axes[idx].grid(True, alpha=0.3)
                from matplotlib.patches import Patch
                legend_elements = [Patch(facecolor=color_map['FLAIR'], label='FLAIR'),
                                  Patch(facecolor=color_map['KeepFIT'], label='KeepFIT')]
                fig.legend(handles=legend_elements, loc='upper right', fontsize=12)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            elif general_viz_option == "Top 5 experimentos":
                top5_df = df_general.head(5)
                if not top5_df.empty:
                    col1, col2, col3 = st.columns([0.3, 3, 0.3])
                    with col2:
                        fig, ax = plt.subplots(figsize=(9, 4.5))
                        x = np.arange(len(top5_df))
                        width = 0.2
                        metrics_to_plot = ['ACA', 'Kappa', 'F1', 'AUC']
                        colors_metrics = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
                        for i, metric in enumerate(metrics_to_plot):
                            offset = width * (i - 1.5)
                            bars = ax.bar(x + offset, top5_df[metric], width, 
                                         label=metric, color=colors_metrics[i])
                            for bar in bars:
                                height = bar.get_height()
                                ax.text(bar.get_x() + bar.get_width()/2., height,
                                       f'{height:.3f}',
                                       ha='center', va='bottom', fontsize=8)
                        labels = []
                        for idx, row in top5_df.iterrows():
                            labels.append(f"Fila {row['idx_original']}\n{row['Modelo']}\n{str(row['Dataset']).replace('DATASET', 'DS')}")
                        ax.set_xlabel('Experimento', fontsize=12, fontweight='bold')
                        ax.set_ylabel('Valor', fontsize=12, fontweight='bold')
                        ax.set_title(f'Top 5 Experimentos - General', fontsize=16, fontweight='bold')
                        ax.set_xticks(x)
                        ax.set_xticklabels(labels, fontsize=9)
                        ax.legend(loc='upper right', fontsize=11)
                        ax.set_ylim([0, 1.1])
                        ax.grid(True, alpha=0.3, axis='y')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                    st.markdown("**Detalles de Configuraciones Top 5:**")
                    for i, (idx, row) in enumerate(top5_df.iterrows(), 1):
                        exp_detail = valid_experiments[row['idx_original']]
                        with st.expander(f"#{i} - {row['Modelo']} ({str(row['Dataset']).replace('DATASET', 'DS')}) - AUC: {row['AUC']:.4f} | F1: {row['F1']:.4f}"):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("ACA", f"{row['ACA']:.4f}")
                                st.metric("Kappa", f"{row['Kappa']:.4f}")
                            with col2:
                                st.metric("F1", f"{row['F1']:.4f}")
                                st.metric("AUC", f"{row['AUC']:.4f}")
                            st.markdown("**Información del Experimento:**")
                            st.text(f"Carpeta: {exp_detail.get('folder', 'N/A')}")
                            st.text(f"Tipo: {exp_detail.get('experiment_type', 'N/A')}")
                            st.text(f"Train: {exp_detail.get('shots_train', 'N/A')}")
                            st.text(f"Test: {exp_detail.get('shots_test', 'N/A')}")
                            if exp_detail.get('metrics_raw') and 'config' in exp_detail['metrics_raw']:
                                st.markdown("**Configuración:**")
                                config = exp_detail['metrics_raw']['config']
                                for key, val in config.items():
                                    st.text(f"{key}: {val}")
                else:
                    st.warning("No hay suficientes resultados para mostrar top 5")

            elif general_viz_option == "Comparación por Modelo":
                st.markdown("**Comparación de rendimiento entre FLAIR y KeepFIT**")
                st.caption("Esta visualización muestra la distribución de resultados de ambos modelos mediante boxplots")
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))
                fig.suptitle(f'Comparación por Modelo - General', fontsize=16, fontweight='bold')
                metrics = ['ACA', 'Kappa', 'F1', 'AUC']
                positions = [(0,0), (0,1), (1,0), (1,1)]
                for metric, (row, col) in zip(metrics, positions):
                    ax = axes[row, col]
                    modelos = sorted(df_general['Modelo'].unique())
                    data_by_model = [df_general[df_general['Modelo'] == m][metric].values for m in modelos]
                    bp = ax.boxplot(data_by_model, labels=modelos, patch_artist=True,
                                   showmeans=True, meanline=True,
                                   meanprops=dict(linestyle='--', linewidth=2, color='red'),
                                   medianprops=dict(linestyle='-', linewidth=2, color='black'))
                    for patch, modelo in zip(bp['boxes'], modelos):
                        patch.set_facecolor(color_map.get(modelo, 'gray'))
                        patch.set_alpha(0.7)
                        patch.set_edgecolor('black')
                        patch.set_linewidth(1.5)
                    for i, modelo in enumerate(modelos):
                        valores = df_general[df_general['Modelo'] == modelo][metric]
                        x_jitter = np.random.normal(i+1, 0.04, size=len(valores))
                        ax.scatter(x_jitter, valores, color='darkred', 
                                  alpha=0.5, s=40, zorder=3)
                    ax.set_ylabel(metric, fontsize=12, fontweight='bold')
                    ax.set_title(f'{metric}', fontsize=13, fontweight='bold')
                    ax.grid(True, alpha=0.3, axis='y')
                    ax.set_ylim([0, 1.1])
                from matplotlib.lines import Line2D
                legend_elements = [
                    Line2D([0], [0], color='black', linewidth=2, label='Mediana'),
                    Line2D([0], [0], color='red', linewidth=2, linestyle='--', label='Media'),
                    Line2D([0], [0], marker='o', color='w', markerfacecolor='darkred', 
                           markersize=8, label='Experimentos individuales')
                ]
                fig.legend(handles=legend_elements, loc='upper right', fontsize=10, 
                          bbox_to_anchor=(0.98, 0.98))
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                st.markdown("**Estadísticas por Modelo:**")
                summary_data = []
                for modelo in df_general['Modelo'].unique():
                    modelo_data = df_general[df_general['Modelo'] == modelo]
                    summary_data.append({
                        'Modelo': modelo,
                        'N° Experimentos': len(modelo_data),
                        'AUC Medio': f"{modelo_data['AUC'].mean():.4f} ± {modelo_data['AUC'].std():.4f}",
                        'F1 Medio': f"{modelo_data['F1'].mean():.4f} ± {modelo_data['F1'].std():.4f}",
                        'ACA Medio': f"{modelo_data['ACA'].mean():.4f} ± {modelo_data['ACA'].std():.4f}",
                        'Kappa Medio': f"{modelo_data['Kappa'].mean():.4f} ± {modelo_data['Kappa'].std():.4f}"
                    })
                st.table(pd.DataFrame(summary_data))

            elif general_viz_option == "Comparación de Tiempos (KeepFIT vs FLAIR)":
                st.markdown("**Comparación de Tiempo de Ejecución: FLAIR vs KeepFIT**")
                st.caption("Esta visualización muestra el tiempo medio de computación de ambos modelos")
                tiempos_data = []
                for e in valid_experiments:
                    metrics_raw = e.get('metrics_raw', {})
                    comp_time = metrics_raw.get('computation_time')
                    if comp_time and comp_time > 0:
                        tiempos_data.append({
                            'Modelo': e.get('model'),
                            'Dataset': e.get('dataset'),
                            'Tiempo_segundos': comp_time,
                            'Tiempo_horas': comp_time / 3600
                        })
                if not tiempos_data:
                    st.warning("No hay datos de tiempo de computación disponibles para los experimentos seleccionados")
                else:
                    df_tiempos = pd.DataFrame(tiempos_data)
                    col1, col2, col3 = st.columns([0.5, 2, 0.5])
                    with col2:
                        fig, ax = plt.subplots(figsize=(10, 6))
                        modelos = sorted(df_tiempos['Modelo'].unique())
                        medias_horas = []
                        for modelo in modelos:
                            tiempo_medio = df_tiempos[df_tiempos['Modelo'] == modelo]['Tiempo_horas'].mean()
                            medias_horas.append(tiempo_medio)
                        x = np.arange(len(modelos))
                        bars = ax.bar(x, medias_horas,
                                     color=[color_map.get(m, 'gray') for m in modelos],
                                     alpha=0.8, edgecolor='black', linewidth=2,
                                     width=0.6)
                        for i, (modelo, media) in enumerate(zip(modelos, medias_horas)):
                            ax.text(i, media + 0.05, f'{media:.2f}h',
                                   ha='center', va='bottom', fontsize=12, fontweight='bold')
                        ax.set_ylabel('Tiempo Medio (horas)', fontsize=13, fontweight='bold')
                        ax.set_title('Tiempo Medio de Ejecución por Modelo', fontsize=15, fontweight='bold')
                        ax.set_xticks(x)
                        ax.set_xticklabels(modelos, fontsize=12, fontweight='bold')
                        ax.grid(True, alpha=0.3, axis='y')
                        ax.set_ylim([0, max(medias_horas) * 1.2])
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                    st.markdown("**Estadísticas de Tiempo por Modelo:**")
                    summary_time = []
                    for modelo in modelos:
                        modelo_tiempos = df_tiempos[df_tiempos['Modelo'] == modelo]['Tiempo_horas']
                        summary_time.append({
                            'Modelo': modelo,
                            'N° Experimentos': len(modelo_tiempos),
                            'Tiempo Medio': f"{modelo_tiempos.mean():.2f}h",
                            'Desv. Est.': f"{modelo_tiempos.std():.2f}h",
                            'Mínimo': f"{modelo_tiempos.min():.2f}h",
                            'Máximo': f"{modelo_tiempos.max():.2f}h",
                            'Total Acumulado': f"{modelo_tiempos.sum():.2f}h"
                        })
                    st.table(pd.DataFrame(summary_time))
                    if len(modelos) == 2:
                        flair_time = df_tiempos[df_tiempos['Modelo'] == 'FLAIR']['Tiempo_horas'].mean()
                        keepfit_time = df_tiempos[df_tiempos['Modelo'] == 'KeepFIT']['Tiempo_horas'].mean()
                        if flair_time > keepfit_time:
                            diff_pct = ((flair_time - keepfit_time) / keepfit_time) * 100
                            st.info(f"📊 FLAIR tarda en promedio un **{diff_pct:.1f}%** más que KeepFIT")
                        else:
                            diff_pct = ((keepfit_time - flair_time) / flair_time) * 100
                            st.info(f"📊 KeepFIT tarda en promedio un **{diff_pct:.1f}%** más que FLAIR")

            elif general_viz_option == "Comparación por Dataset":
                st.markdown("**Comparación de rendimiento entre diferentes Datasets (Boxplots)**")
                st.caption("Esta visualización muestra la distribución de métricas por dataset usando boxplots")
                fig, axes = plt.subplots(2, 2, figsize=(16, 12))
                fig.suptitle(f'Comparación por Dataset (Boxplots) - General', fontsize=16, fontweight='bold')
                metrics = ['ACA', 'Kappa', 'F1', 'AUC']
                positions = [(0,0), (0,1), (1,0), (1,1)]
                datasets = df_general['Dataset'].unique()
                dataset_colors = {'DATASET5': '#3498db', 'DATASET5_FC5_CALIDAD': '#e74c3c', 
                                 'DATASET_FINAL5_CLEAN': '#2ecc71', 'Desconocido': '#95a5a6'}
                for metric, (row, col) in zip(metrics, positions):
                    ax = axes[row, col]
                    data_by_dataset = [df_general[df_general['Dataset'] == d][metric].values for d in datasets]
                    labels = [str(d).replace('DATASET', 'DS') for d in datasets]
                    bp = ax.boxplot(data_by_dataset, labels=labels, patch_artist=True,
                                   showmeans=True, meanline=True)
                    for patch, dataset in zip(bp['boxes'], datasets):
                        patch.set_facecolor(dataset_colors.get(dataset, '#95a5a6'))
                        patch.set_alpha(0.7)
                        patch.set_edgecolor('black')
                        patch.set_linewidth(1.5)
                    ax.set_ylabel(metric, fontsize=12, fontweight='bold')
                    ax.set_title(f'{metric} por Dataset', fontsize=13, fontweight='bold')
                    ax.grid(True, alpha=0.3, axis='y')
                    ax.set_ylim([0, 1.1])
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                st.markdown("**Estadísticas por Dataset:**")
                summary_data = []
                for dataset in datasets:
                    dataset_data = df_general[df_general['Dataset'] == dataset]
                    summary_data.append({
                        'Dataset': dataset,
                        'N° Experimentos': len(dataset_data),
                        'AUC Medio': f"{dataset_data['AUC'].mean():.4f} ± {dataset_data['AUC'].std():.4f}",
                        'F1 Medio': f"{dataset_data['F1'].mean():.4f} ± {dataset_data['F1'].std():.4f}",
                        'Mejor Modelo': dataset_data.loc[dataset_data['AUC'].idxmax(), 'Modelo'] if not dataset_data.empty else 'N/A'
                    })
                st.table(pd.DataFrame(summary_data))

            elif general_viz_option == "Comparación por tipo de transferencia":
                st.markdown("**Comparación de rendimiento por tipo de transferencia**")
                st.caption("Esta visualización compara el rendimiento medio de cada tipo de transferencia (zero-shot, few-shot, linear-probe, fine-tuning)")
                tipos = df_general['Tipo'].unique()
                metrics = ['ACA', 'Kappa', 'F1', 'AUC']
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))
                axes = axes.flatten()
                for idx, metric in enumerate(metrics):
                    means = []
                    stds = []
                    for tipo in tipos:
                        subset = df_general[df_general['Tipo'] == tipo]
                        mean_val = subset[metric].mean() if not subset.empty else 0
                        std_val = subset[metric].std() if not subset.empty else 0
                        means.append(mean_val)
                        stds.append(std_val)
                    axes[idx].bar(tipos, means, yerr=stds, capsize=5, color='#1f77b4', alpha=0.7)
                    axes[idx].set_title(f'{metric} por Tipo de Transferencia', fontsize=13, fontweight='bold')
                    axes[idx].set_ylabel(metric, fontsize=11)
                    axes[idx].set_xlabel('Tipo de Transferencia', fontsize=11)
                    axes[idx].set_ylim([0, 1.1])
                    axes[idx].grid(True, alpha=0.3, axis='y')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

        # Agrupar por tipo de experimento
        experiments_by_type = {}
        for exp in valid_experiments:
            exp_type = exp.get('experiment_type', 'unknown')
            if exp_type not in experiments_by_type:
                experiments_by_type[exp_type] = []
            experiments_by_type[exp_type].append(exp)
        
        # Crear visualizaciones para cada tipo de experimento
        for exp_type, exps in experiments_by_type.items():
            st.markdown(f"#### {exp_type}")
            
            # Preparar datos para gráficas
            df_viz = pd.DataFrame([{
                'Modelo': e['model'],
                'Dataset': e['dataset'],
                'ACA': e['aca'],
                'Kappa': e['kappa'],
                'F1': e['f1'],
                'AUC': e['auc'],
                'idx_original': e['tabla_row_idx']  # Índice de la fila en la tabla de resultados
            } for e in exps])
            
            # Ordenar por AUC
            df_viz = df_viz.sort_values('AUC', ascending=False).reset_index(drop=True)
            
            # Selector de tipo de gráfica
            viz_option = st.radio(
                f"Tipo de visualización para {exp_type}:",
                ["Gráfica completa", "Top 5 experimentos", "Comparación por Modelo", "Comparación por Dataset", "Comparación de Tiempos", "Análisis de Parámetros"],
                key=f"viz_{exp_type}",
                horizontal=False
            )
            
            color_map = {'FLAIR': '#1f77b4', 'KeepFIT': '#ff7f0e'}
            
            if viz_option == "Gráfica completa":
                # Función para determinar alpha según dataset
                def get_alpha_for_dataset(dataset_name):
                    ds_lower = dataset_name.lower()
                    if "dataset5_fc5_calidad" in ds_lower or "fc5_calidad" in ds_lower:
                        return 1.0  # Totalmente opaco
                    elif "final5_clean" in ds_lower:
                        return 0.7  # Opacidad media
                    elif "dataset5" in ds_lower:
                        return 0.4  # Más transparente
                    return 0.8  # Por defecto
                
                # Gráfica con todas las configuraciones en 2 filas y 2 columnas
                fig, axes = plt.subplots(2, 2, figsize=(16, 12))
                axes = axes.flatten()  # Convertir matriz 2x2 a lista de 4 ejes
                
                for idx, metric in enumerate(['ACA', 'Kappa', 'F1', 'AUC']):
                    colors = [color_map.get(model, '#gray') for model in df_viz['Modelo']]
                    alphas = [get_alpha_for_dataset(ds) for ds in df_viz['Dataset']]
                    
                    # Crear barras individuales con su alpha correspondiente
                    for i, (idx_row, row) in enumerate(df_viz.iterrows()):
                        axes[idx].bar(i, row[metric], color=colors[i], alpha=alphas[i])
                    
                    axes[idx].set_title(f'{metric}', fontsize=14, fontweight='bold')
                    
                    # Usar el índice original de la tabla de resultados
                    labels = [f"Fila {row['idx_original']}" for _, row in df_viz.iterrows()]
                    axes[idx].set_xticks(range(len(df_viz)))
                    axes[idx].set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
                    axes[idx].set_xlabel('Número de Fila', fontsize=10)
                    axes[idx].set_ylabel(metric, fontsize=11)
                    axes[idx].grid(True, alpha=0.3)
                
                # Añadir leyenda
                from matplotlib.patches import Patch
                legend_elements = [Patch(facecolor=color_map['FLAIR'], label='FLAIR'),
                                  Patch(facecolor=color_map['KeepFIT'], label='KeepFIT')]
                fig.legend(handles=legend_elements, loc='upper right', fontsize=12)
                
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            
            elif viz_option == "Top 5 experimentos":
                top5_df = df_viz.head(5)
                
                if not top5_df.empty:
                    # Centrar la gráfica usando columnas
                    col1, col2, col3 = st.columns([0.3, 3, 0.3])
                    
                    with col2:
                        fig, ax = plt.subplots(figsize=(9, 4.5))
                        
                        x = np.arange(len(top5_df))
                        width = 0.2
                        
                        # Una barra para cada métrica
                        metrics_to_plot = ['ACA', 'Kappa', 'F1', 'AUC']
                        colors_metrics = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
                        
                        for i, metric in enumerate(metrics_to_plot):
                            offset = width * (i - 1.5)
                            bars = ax.bar(x + offset, top5_df[metric], width, 
                                         label=metric, color=colors_metrics[i])
                            
                            # Añadir valores en las barras
                            for bar in bars:
                                height = bar.get_height()
                                ax.text(bar.get_x() + bar.get_width()/2., height,
                                       f'{height:.3f}',
                                       ha='center', va='bottom', fontsize=8)
                        
                        # Crear etiquetas que incluyan modelo y dataset
                        labels = []
                        for idx, row in top5_df.iterrows():
                            labels.append(f"Fila {row['idx_original']}\n{row['Modelo']}\n{row['Dataset'].replace('DATASET', 'DS')}")
                        
                        ax.set_xlabel('Experimento', fontsize=12, fontweight='bold')
                        ax.set_ylabel('Valor', fontsize=12, fontweight='bold')
                        ax.set_title(f'Top 5 Experimentos - {exp_type}', fontsize=16, fontweight='bold')
                        ax.set_xticks(x)
                        ax.set_xticklabels(labels, fontsize=9)
                        ax.legend(loc='upper right', fontsize=11)
                        ax.set_ylim([0, 1.1])
                        ax.grid(True, alpha=0.3, axis='y')
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                    
                    # Mostrar detalles de configuraciones del top 5
                    st.markdown("**Detalles de Configuraciones Top 5:**")
                    for i, (idx, row) in enumerate(top5_df.iterrows(), 1):
                        # Buscar el experimento original para obtener más detalles
                        exp_detail = exps[idx]
                        with st.expander(f"#{i} - {row['Modelo']} ({row['Dataset'].replace('DATASET', 'DS')}) - AUC: {row['AUC']:.4f} | F1: {row['F1']:.4f}"):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("ACA", f"{row['ACA']:.4f}")
                                st.metric("Kappa", f"{row['Kappa']:.4f}")
                            with col2:
                                st.metric("F1", f"{row['F1']:.4f}")
                                st.metric("AUC", f"{row['AUC']:.4f}")
                            
                            st.markdown("**Información del Experimento:**")
                            st.text(f"Carpeta: {exp_detail.get('folder', 'N/A')}")
                            st.text(f"Tipo: {exp_detail.get('experiment_type', 'N/A')}")
                            st.text(f"Train: {exp_detail.get('shots_train', 'N/A')}")
                            st.text(f"Test: {exp_detail.get('shots_test', 'N/A')}")
                            
                            # Mostrar configuración si está disponible en metrics
                            if exp_detail.get('metrics_raw') and 'config' in exp_detail['metrics_raw']:
                                st.markdown("**Configuración:**")
                                config = exp_detail['metrics_raw']['config']
                                for key, val in config.items():
                                    st.text(f"{key}: {val}")
                else:
                    st.warning("No hay suficientes resultados para mostrar top 5")
            
            elif viz_option == "Comparación por Modelo":
                st.markdown("**Comparación de rendimiento entre FLAIR y KeepFIT**")
                st.caption("Esta visualización muestra la distribución de resultados de ambos modelos mediante boxplots")
                
                # Crear gráficas con boxplots
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))
                fig.suptitle(f'Comparación por Modelo - {exp_type}', fontsize=16, fontweight='bold')
                
                metrics = ['ACA', 'Kappa', 'F1', 'AUC']
                positions = [(0,0), (0,1), (1,0), (1,1)]
                
                for metric, (row, col) in zip(metrics, positions):
                    ax = axes[row, col]
                    
                    # Datos por modelo
                    modelos = sorted(df_viz['Modelo'].unique())
                    data_by_model = [df_viz[df_viz['Modelo'] == m][metric].values for m in modelos]
                    
                    # Crear boxplot
                    bp = ax.boxplot(data_by_model, labels=modelos, patch_artist=True,
                                   showmeans=True, meanline=True,
                                   meanprops=dict(linestyle='--', linewidth=2, color='red'),
                                   medianprops=dict(linestyle='-', linewidth=2, color='black'))
                    
                    # Colorear cajas según el modelo
                    for patch, modelo in zip(bp['boxes'], modelos):
                        patch.set_facecolor(color_map.get(modelo, 'gray'))
                        patch.set_alpha(0.7)
                        patch.set_edgecolor('black')
                        patch.set_linewidth(1.5)
                    
                    # Añadir puntos individuales con jitter
                    for i, modelo in enumerate(modelos):
                        valores = df_viz[df_viz['Modelo'] == modelo][metric]
                        # Añadir jitter para evitar superposición
                        x_jitter = np.random.normal(i+1, 0.04, size=len(valores))
                        ax.scatter(x_jitter, valores, color='darkred', 
                                  alpha=0.5, s=40, zorder=3)
                    
                    ax.set_ylabel(metric, fontsize=12, fontweight='bold')
                    ax.set_title(f'{metric}', fontsize=13, fontweight='bold')
                    ax.grid(True, alpha=0.3, axis='y')
                    ax.set_ylim([0, 1.1])
                
                # Añadir leyenda
                from matplotlib.lines import Line2D
                legend_elements = [
                    Line2D([0], [0], color='black', linewidth=2, label='Mediana'),
                    Line2D([0], [0], color='red', linewidth=2, linestyle='--', label='Media'),
                    Line2D([0], [0], marker='o', color='w', markerfacecolor='darkred', 
                           markersize=8, label='Experimentos individuales')
                ]
                fig.legend(handles=legend_elements, loc='upper right', fontsize=10, 
                          bbox_to_anchor=(0.98, 0.98))
                
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                
                # Tabla resumen
                st.markdown("**Estadísticas por Modelo:**")
                summary_data = []
                for modelo in df_viz['Modelo'].unique():
                    modelo_data = df_viz[df_viz['Modelo'] == modelo]
                    summary_data.append({
                        'Modelo': modelo,
                        'N° Experimentos': len(modelo_data),
                        'AUC Medio': f"{modelo_data['AUC'].mean():.4f} ± {modelo_data['AUC'].std():.4f}",
                        'F1 Medio': f"{modelo_data['F1'].mean():.4f} ± {modelo_data['F1'].std():.4f}",
                        'ACA Medio': f"{modelo_data['ACA'].mean():.4f} ± {modelo_data['ACA'].std():.4f}",
                        'Kappa Medio': f"{modelo_data['Kappa'].mean():.4f} ± {modelo_data['Kappa'].std():.4f}"
                    })
                st.table(pd.DataFrame(summary_data))
            
            elif viz_option == "Comparación de Tiempos":
                st.markdown("**Comparación de Tiempo de Ejecución: FLAIR vs KeepFIT**")
                st.caption("Esta visualización muestra el tiempo medio de computación de ambos modelos")
                
                # Recolectar tiempos de computación de los experimentos
                tiempos_data = []
                for e in exps:
                    metrics_raw = e.get('metrics_raw', {})
                    comp_time = metrics_raw.get('computation_time')
                    if comp_time and comp_time > 0:
                        tiempos_data.append({
                            'Modelo': e['model'],
                            'Dataset': e['dataset'],
                            'Tiempo_segundos': comp_time,
                            'Tiempo_horas': comp_time / 3600
                        })
                
                if not tiempos_data:
                    st.warning("No hay datos de tiempo de computación disponibles para los experimentos seleccionados")
                else:
                    df_tiempos = pd.DataFrame(tiempos_data)
                    
                    # Crear figura centrada
                    col1, col2, col3 = st.columns([0.5, 2, 0.5])
                    
                    with col2:
                        fig, ax = plt.subplots(figsize=(10, 6))
                        
                        # Calcular medias por modelo
                        modelos = sorted(df_tiempos['Modelo'].unique())
                        medias_horas = []
                        
                        for modelo in modelos:
                            tiempo_medio = df_tiempos[df_tiempos['Modelo'] == modelo]['Tiempo_horas'].mean()
                            medias_horas.append(tiempo_medio)
                        
                        # Crear gráfica de barras
                        x = np.arange(len(modelos))
                        bars = ax.bar(x, medias_horas,
                                     color=[color_map.get(m, 'gray') for m in modelos],
                                     alpha=0.8, edgecolor='black', linewidth=2,
                                     width=0.6)
                        
                        # Añadir valores sobre las barras
                        for i, (modelo, media) in enumerate(zip(modelos, medias_horas)):
                            ax.text(i, media + 0.05, f'{media:.2f}h',
                                   ha='center', va='bottom', fontsize=12, fontweight='bold')
                        
                        ax.set_ylabel('Tiempo Medio (horas)', fontsize=13, fontweight='bold')
                        ax.set_title('Tiempo Medio de Ejecución por Modelo', fontsize=15, fontweight='bold')
                        ax.set_xticks(x)
                        ax.set_xticklabels(modelos, fontsize=12, fontweight='bold')
                        ax.grid(True, alpha=0.3, axis='y')
                        ax.set_ylim([0, max(medias_horas) * 1.2])
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                    
                    # Tabla resumen detallada
                    st.markdown("**Estadísticas de Tiempo por Modelo:**")
                    summary_time = []
                    for modelo in modelos:
                        modelo_tiempos = df_tiempos[df_tiempos['Modelo'] == modelo]['Tiempo_horas']
                        summary_time.append({
                            'Modelo': modelo,
                            'N° Experimentos': len(modelo_tiempos),
                            'Tiempo Medio': f"{modelo_tiempos.mean():.2f}h",
                            'Desv. Est.': f"{modelo_tiempos.std():.2f}h",
                            'Mínimo': f"{modelo_tiempos.min():.2f}h",
                            'Máximo': f"{modelo_tiempos.max():.2f}h",
                            'Total Acumulado': f"{modelo_tiempos.sum():.2f}h"
                        })
                    st.table(pd.DataFrame(summary_time))
                    
                    # Comparación relativa si hay ambos modelos
                    if len(modelos) == 2:
                        flair_time = df_tiempos[df_tiempos['Modelo'] == 'FLAIR']['Tiempo_horas'].mean()
                        keepfit_time = df_tiempos[df_tiempos['Modelo'] == 'KeepFIT']['Tiempo_horas'].mean()
                        
                        if flair_time > keepfit_time:
                            diff_pct = ((flair_time - keepfit_time) / keepfit_time) * 100
                            st.info(f"📊 FLAIR tarda en promedio un **{diff_pct:.1f}%** más que KeepFIT")
                        else:
                            diff_pct = ((keepfit_time - flair_time) / flair_time) * 100
                            st.info(f"📊 KeepFIT tarda en promedio un **{diff_pct:.1f}%** más que FLAIR")
            
            elif viz_option == "Comparación por Dataset":
                st.markdown("**Comparación de rendimiento entre diferentes Datasets**")
                st.caption("Esta visualización muestra cómo cada dataset afecta el rendimiento (promedio de todos los modelos)")
                
                # Crear gráficas
                fig, axes = plt.subplots(2, 2, figsize=(16, 12))
                fig.suptitle(f'Comparación por Dataset - {exp_type}', fontsize=16, fontweight='bold')
                
                metrics = ['ACA', 'Kappa', 'F1', 'AUC']
                positions = [(0,0), (0,1), (1,0), (1,1)]
                
                datasets = df_viz['Dataset'].unique()
                dataset_colors = {'DATASET5': '#3498db', 'DATASET5_FC5_CALIDAD': '#e74c3c', 
                                 'DATASET_FINAL5_CLEAN': '#2ecc71', 'Desconocido': '#95a5a6'}
                
                for metric, (row, col) in zip(metrics, positions):
                    ax = axes[row, col]
                    
                    x = np.arange(len(datasets))
                    
                    # Una sola barra por dataset (promediando todos los modelos)
                    means = []
                    stds = []
                    colors = []
                    for dataset in datasets:
                        subset = df_viz[df_viz['Dataset'] == dataset]
                        if not subset.empty:
                            mean_val = subset[metric].mean()
                            std_val = subset[metric].std() if len(subset) > 1 else 0
                            means.append(mean_val if pd.notna(mean_val) else 0)
                            stds.append(std_val if pd.notna(std_val) else 0)
                            colors.append(dataset_colors.get(dataset, '#95a5a6'))
                        else:
                            means.append(0)
                            stds.append(0)
                            colors.append('#95a5a6')
                    
                    ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.7,
                          edgecolor='black', linewidth=1.5)
                    
                    ax.set_ylabel(metric, fontsize=12, fontweight='bold')
                    ax.set_title(f'{metric} por Dataset', fontsize=13, fontweight='bold')
                    ax.set_xticks(x)
                    ax.set_xticklabels([d.replace('DATASET', 'DS') for d in datasets], 
                                       rotation=15, ha='right', fontsize=9)
                    ax.grid(True, alpha=0.3, axis='y')
                    ax.set_ylim([0, 1.1])
                
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                
                # Tabla resumen
                st.markdown("**Estadísticas por Dataset:**")
                summary_data = []
                for dataset in datasets:
                    dataset_data = df_viz[df_viz['Dataset'] == dataset]
                    summary_data.append({
                        'Dataset': dataset,
                        'N° Experimentos': len(dataset_data),
                        'AUC Medio': f"{dataset_data['AUC'].mean():.4f} ± {dataset_data['AUC'].std():.4f}",
                        'F1 Medio': f"{dataset_data['F1'].mean():.4f} ± {dataset_data['F1'].std():.4f}",
                        'Mejor Modelo': dataset_data.loc[dataset_data['AUC'].idxmax(), 'Modelo'] if not dataset_data.empty else 'N/A'
                    })
                st.table(pd.DataFrame(summary_data))
            
            elif viz_option == "Análisis de Parámetros":
                st.markdown("**Análisis del impacto de los parámetros en el rendimiento**")
                st.caption("Visualización de cómo diferentes configuraciones afectan las métricas")
                
                # Obtener parámetros disponibles de los experimentos
                params_available = set()
                for exp in exps:
                    if exp.get('folds'):
                        params_available.add('folds')
                    if exp.get('lr'):
                        params_available.add('lr')
                    if exp.get('epochs'):
                        params_available.add('epochs')
                    if exp.get('method'):
                        params_available.add('method')
                    if exp.get('train_pct'):
                        params_available.add('train_pct')
                
                if params_available:
                    # Crear visualizaciones según parámetros disponibles
                    num_params = len(params_available)
                    cols = min(2, num_params)
                    rows = (num_params + 1) // 2
                    
                    fig, axes = plt.subplots(rows, cols, figsize=(8*cols, 6*rows))
                    if num_params == 1:
                        axes = [axes]
                    else:
                        axes = axes.flatten() if num_params > 2 else axes
                    
                    fig.suptitle(f'Impacto de Parámetros - {exp_type}', fontsize=16, fontweight='bold')
                    
                    for idx, param in enumerate(sorted(params_available)):
                        ax = axes[idx] if num_params > 1 else axes[0]
                        
                        # Extraer valores del parámetro
                        param_values = []
                        auc_values = []
                        for exp in exps:
                            val = exp.get(param)
                            if val is not None:
                                param_values.append(val)
                                auc_values.append(exp['auc'])
                        
                        if param_values:
                            # Agrupar por valor de parámetro
                            unique_vals = sorted(set(param_values))
                            means = []
                            stds = []
                            counts = []
                            
                            for val in unique_vals:
                                aucs = [auc_values[i] for i, pv in enumerate(param_values) if pv == val]
                                means.append(np.mean(aucs))
                                stds.append(np.std(aucs))
                                counts.append(len(aucs))
                            
                            x = np.arange(len(unique_vals))
                            bars = ax.bar(x, means, yerr=stds, capsize=5, 
                                         color='#3498db', alpha=0.7, edgecolor='black')
                            
                            # Añadir scatter de puntos individuales
                            for i, val in enumerate(unique_vals):
                                aucs = [auc_values[j] for j, pv in enumerate(param_values) if pv == val]
                                ax.scatter([i]*len(aucs), aucs, color='red', alpha=0.5, s=30, zorder=3)
                            
                            ax.set_xlabel(param.upper(), fontsize=12, fontweight='bold')
                            ax.set_ylabel('AUC', fontsize=12, fontweight='bold')
                            ax.set_title(f'Impacto de {param.upper()}\n({sum(counts)} experimentos)', 
                                        fontsize=12, fontweight='bold')
                            ax.set_xticks(x)
                            
                            # Formato especial para LR
                            if param == 'lr':
                                ax.set_xticklabels([f'{v:.1e}' for v in unique_vals], rotation=45)
                            else:
                                ax.set_xticklabels(unique_vals)
                            
                            ax.grid(True, alpha=0.3, axis='y')
                            ax.set_ylim([0, 1.1])
                            
                            # Añadir conteo de experimentos
                            for i, (mean, count) in enumerate(zip(means, counts)):
                                ax.text(i, mean + (stds[i] if stds[i] > 0 else 0.02), 
                                       f'{mean:.3f}\n(n={count})', 
                                       ha='center', fontsize=9, fontweight='bold')
                    
                    # Ocultar ejes no usados
                    for idx in range(len(params_available), len(axes)):
                        axes[idx].set_visible(False)
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
                    
                    # Tabla de correlaciones
                    st.markdown("**Mejores configuraciones de parámetros:**")
                    top_configs = []
                    for exp in sorted(exps, key=lambda x: x.get('auc', 0), reverse=True)[:5]:
                        config_str = []
                        for param in sorted(params_available):
                            val = exp.get(param)
                            if val is not None:
                                if param == 'lr':
                                    config_str.append(f"{param}={val:.1e}")
                                else:
                                    config_str.append(f"{param}={val}")
                        
                        top_configs.append({
                            'Configuración': ', '.join(config_str),
                            'AUC': f"{exp['auc']:.4f}",
                            'F1': f"{exp['f1']:.4f}",
                            'Modelo': exp['model'],
                            'Dataset': exp['dataset']
                        })
                    
                    st.table(pd.DataFrame(top_configs))
                else:
                    st.info("No hay parámetros disponibles para analizar en estos experimentos")
    
    st.markdown("---")
    
    # Mostrar detalles del experimento seleccionado
    # Solo mostrar detalles si se selecciona una fila válida
    if sel == "--":
        return
    
    sel_row = all_rows[sel]

    # Obtener métricas primero
    metrics = sel_row.get("metrics_raw")

    # Mostrar metadatos de forma concisa (sin la tabla 'Valor')
    st.markdown("---")
    st.markdown("<h3 style='color: #1f77b4;'>Detalle de la carpeta seleccionada</h3>", unsafe_allow_html=True)
    
    # Calcular tiempo de cómputo si está disponible
    comp_time_str = "N/A"
    if metrics and 'computation_time' in metrics:
        comp_time = metrics['computation_time']
        hours = int(comp_time // 3600)
        minutes = int((comp_time % 3600) // 60)
        seconds = int(comp_time % 60)
        if hours > 0:
            comp_time_str = f"{hours}h {minutes}m {seconds}s"
        elif minutes > 0:
            comp_time_str = f"{minutes}m {seconds}s"
        else:
            comp_time_str = f"{seconds}s"
    
    st.markdown(
        f"<div style='background-color: #e3f2fd; padding: 12px; border-radius: 6px; border-left: 4px solid #1f77b4;'>"
        f"<b>Carpeta:</b> <code style='color: #1f77b4;'>{sel_row.get('folder')}</code><br>"
        f"<b>Modelo:</b> {sel_row.get('model')} | "
        f"<b>Dataset:</b> {sel_row.get('dataset')} | "
        f"<b>Tipo:</b> <span style='background-color: #e3f2fd; padding: 2px 6px; border-radius: 3px;'>{sel_row.get('experiment_type')}</span><br>"
        f"<b>Train %:</b> {sel_row.get('shots_train')} | <b>Test %:</b> {sel_row.get('shots_test')} | "
        f"<b>Tiempo:</b> {comp_time_str}"
        f"</div>", unsafe_allow_html=True)

    if not metrics:
        st.info("No hay métricas disponibles para esta carpeta.")
        return

    # === SECCIÓN DESTACADA: MATRIZ DE CONFUSIÓN ===
    st.markdown("---")
    st.markdown("<h4 style='color: #1f77b4;'>Matriz de Confusión</h4>", unsafe_allow_html=True)
    
    # Buscar matriz de confusión (priorizar normalizada promedio)
    confusion_matrices = {}
    for cm_name in ['cm_norm_avg', 'cm_avg', 'cm_norm_std', 'cm_std']:
        if cm_name in metrics:
            confusion_matrices[cm_name] = metrics[cm_name]
    
    if confusion_matrices:
        class_names = ['NORMAL', 'GLAUCOMA']
        
        try:
            # Agrupar matrices normalizadas
            if 'cm_norm_avg' in confusion_matrices or 'cm_norm_std' in confusion_matrices:
                with st.expander("Matriz de Confusión Normalizada"):
                    import matplotlib.pyplot as plt
                    import seaborn as sns
                    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
                    # Promedio (AVG)
                    if 'cm_norm_avg' in confusion_matrices:
                        df_cm_avg = pd.DataFrame(confusion_matrices['cm_norm_avg'], index=class_names, columns=class_names)
                        sns.heatmap(df_cm_avg, annot=True, fmt='.3f', cmap='Blues', cbar=True, ax=axes[0], square=True)
                        axes[0].set_title('Promedio (AVG)')
                        axes[0].set_xlabel('Predicción')
                        axes[0].set_ylabel('Real')
                    else:
                        axes[0].axis('off')
                    # Desviación Estándar (STD)
                    if 'cm_norm_std' in confusion_matrices:
                        df_cm_std = pd.DataFrame(confusion_matrices['cm_norm_std'], index=class_names, columns=class_names)
                        sns.heatmap(df_cm_std, annot=True, fmt='.3f', cmap='Oranges', cbar=True, ax=axes[1], square=True)
                        axes[1].set_title('Desviación Estándar (STD)')
                        axes[1].set_xlabel('Predicción')
                        axes[1].set_ylabel('Real')
                    else:
                        axes[1].axis('off')
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
            
            # Agrupar matrices no normalizadas
            if 'cm_avg' in confusion_matrices or 'cm_std' in confusion_matrices:
                with st.expander("Matriz de Confusión"):
                    import matplotlib.pyplot as plt
                    import seaborn as sns
                    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
                    # Promedio (AVG)
                    if 'cm_avg' in confusion_matrices:
                        df_cm_avg = pd.DataFrame(confusion_matrices['cm_avg'], index=class_names, columns=class_names)
                        sns.heatmap(df_cm_avg, annot=True, fmt='.1f', cmap='Blues', cbar=True, ax=axes[0], square=True)
                        axes[0].set_title('Promedio (AVG)')
                        axes[0].set_xlabel('Predicción')
                        axes[0].set_ylabel('Real')
                    else:
                        axes[0].axis('off')
                    # Desviación Estándar (STD)
                    if 'cm_std' in confusion_matrices:
                        df_cm_std = pd.DataFrame(confusion_matrices['cm_std'], index=class_names, columns=class_names)
                        sns.heatmap(df_cm_std, annot=True, fmt='.1f', cmap='Oranges', cbar=True, ax=axes[1], square=True)
                        axes[1].set_title('Desviación Estándar (STD)')
                        axes[1].set_xlabel('Predicción')
                        axes[1].set_ylabel('Real')
                    else:
                        axes[1].axis('off')
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                        
        except Exception as e:
            st.warning(f"No se pudo renderizar la matriz de confusión: {e}")
            # Fallback: mostrar como tabla
            for cm_name, cm_value in confusion_matrices.items():
                st.markdown(f"**{cm_name}**")
                try:
                    df_cm = pd.DataFrame(cm_value, index=class_names, columns=class_names)
                    st.table(df_cm)
                except:
                    st.write(cm_value)
    else:
        st.info("No hay matriz de confusión disponible para este experimento.")
    
    st.markdown("---")
    st.markdown("<h4 style='color: #1f77b4;'>Métricas Detalladas</h4>", unsafe_allow_html=True)
    
    # Diccionario de nombres descriptivos en español
    metric_names = {
        # Métricas escalares promedio
        "aca_avg": "Precisión Balanceada Promedio (aca_avg)",
        "aca_std": "Desviación Estándar - Precisión Balanceada (aca_std)",
        "kappa_avg": "Coeficiente Kappa Promedio (kappa_avg)",
        "kappa_std": "Desviación Estándar - Kappa (kappa_std)",
        "f1_avg_avg": "F1-Score Promedio (f1_avg_avg)",
        "f1_avg_std": "Desviación Estándar - F1-Score (f1_avg_std)",
        "auc_avg_avg": "AUC Promedio (auc_avg_avg)",
        "auc_avg_std": "Desviación Estándar - AUC (auc_avg_std)",
        "sensitivity_avg_avg": "Sensibilidad Promedio (sensitivity_avg_avg)",
        "sensitivity_avg_std": "Desviación Estándar - Sensibilidad (sensitivity_avg_std)",
        "specificity_avg_avg": "Especificidad Promedio (specificity_avg_avg)",
        "specificity_avg_std": "Desviación Estándar - Especificidad (specificity_avg_std)",
        "computation_time": "Tiempo de Cómputo (computation_time)",
        
        # Métricas por clase
        "acc_class_avg": "Precisión por Clase - Promedio (acc_class_avg)",
        "acc_class_std": "Precisión por Clase - Desviación Estándar (acc_class_std)",
        "auc_class_avg": "AUC por Clase - Promedio (auc_class_avg)",
        "auc_class_std": "AUC por Clase - Desviación Estándar (auc_class_std)",
        "f1_class_avg": "F1-Score por Clase - Promedio (f1_class_avg)",
        "f1_class_std": "F1-Score por Clase - Desviación Estándar (f1_class_std)",
        "sensitivity_class_avg": "Sensibilidad por Clase - Promedio (sensitivity_class_avg)",
        "sensitivity_class_std": "Sensibilidad por Clase - Desviación Estándar (sensitivity_class_std)",
        "specificity_class_avg": "Especificidad por Clase - Promedio (specificity_class_avg)",
        "specificity_class_std": "Especificidad por Clase - Desviación Estándar (specificity_class_std)",
        
        # Matrices de confusión
        "cm_avg": "Matriz de Confusión - Promedio (cm_avg)",
        "cm_std": "Matriz de Confusión - Desviación Estándar (cm_std)",
        "cm_norm_avg": "Matriz de Confusión Normalizada - Promedio (cm_norm_avg)",
        "cm_norm_std": "Matriz de Confusión Normalizada - Desviación Estándar (cm_norm_std)",
    }
    
    # Separate scalar metrics from nested structures
    scalar = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str)) or v is None}
    nested = {k: v for k, v in metrics.items() if k not in scalar}
    
    # Excluir matrices de confusión de nested (ya se mostraron arriba)
    nested = {k: v for k, v in nested.items() if not k.startswith('cm_')}

    # Mostrar métricas escalares principales en expander
    if scalar:
        # Filtrar computation_time si ya se mostró arriba
        scalar_filtered = {k: v for k, v in scalar.items() if k != 'computation_time'}
        
        with st.expander("Resumen de Métricas Principales", expanded=True):
            df_scalar = pd.DataFrame([
                {"Métrica": metric_names.get(k, k), "Valor": f"{v:.4f}" if isinstance(v, float) else v}
                for k, v in scalar_filtered.items()
            ])
            st.table(df_scalar)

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

    # Agrupar métricas por clase (avg y std juntas)
    class_metric_groups = {}
    other_metrics = {}
    
    for name, value in nested.items():
        if is_confusion_matrix(name, value):
            render_confusion_matrix(name, value)
        elif is_class_metric(name):
            # Extraer base name (sin _avg o _std)
            if name.endswith('_avg'):
                base = name[:-4]  # quitar '_avg'
            elif name.endswith('_std'):
                base = name[:-4]  # quitar '_std'
            else:
                base = name
            
            if base not in class_metric_groups:
                class_metric_groups[base] = {}
            
            if name.endswith('_avg'):
                class_metric_groups[base]['avg'] = value
            elif name.endswith('_std'):
                class_metric_groups[base]['std'] = value
        else:
            other_metrics[name] = value
    
    # Mostrar métricas por clase agrupadas
    for base_name, metrics_dict in class_metric_groups.items():
        # Obtener nombre descriptivo base (sin avg/std)
        # Mapeo de nombres base a español
        base_names_map = {
            "acc_class": "Precisión por Clase",
            "auc_class": "AUC por Clase",
            "f1_class": "F1-Score por Clase",
            "sensitivity_class": "Sensibilidad por Clase",
            "specificity_class": "Especificidad por Clase",
        }
        display_name = base_names_map.get(base_name, base_name)
        
        with st.expander(f"{display_name}"):
            if 'avg' in metrics_dict:
                st.markdown("**Promedio**")
                try:
                    value = metrics_dict['avg']
                    if isinstance(value, dict):
                        df = pd.DataFrame(list(value.items()), columns=['Clase', 'Valor'])
                        df['Clase'] = df['Clase'].map(lambda x: class_map.get(x, x))
                        st.table(df)
                    elif isinstance(value, list):
                        df = pd.DataFrame(value, columns=['Valor'])
                        df.index = [class_map.get(str(i), str(i)) for i in df.index]
                        df.index.name = 'Clase'
                        st.table(df)
                    else:
                        st.write(value)
                except Exception:
                    st.write(metrics_dict['avg'])
            
            if 'std' in metrics_dict:
                st.markdown("**Desviación Estándar**")
                try:
                    value = metrics_dict['std']
                    if isinstance(value, dict):
                        df = pd.DataFrame(list(value.items()), columns=['Clase', 'Valor'])
                        df['Clase'] = df['Clase'].map(lambda x: class_map.get(x, x))
                        st.table(df)
                    elif isinstance(value, list):
                        df = pd.DataFrame(value, columns=['Valor'])
                        df.index = [class_map.get(str(i), str(i)) for i in df.index]
                        df.index.name = 'Clase'
                        st.table(df)
                    else:
                        st.write(value)
                except Exception:
                    st.write(metrics_dict['std'])
    
    # Mostrar otras métricas anidadas
    for name, value in other_metrics.items():
        display_name = metric_names.get(name, name)
        with st.expander(f"{display_name}"):
            try:
                if isinstance(value, dict):
                    if all(isinstance(x, (int, float, str)) or x is None for x in value.values()):
                        df = pd.DataFrame(list(value.items()), columns=['Métrica', 'Valor'])
                        if set([str(k) for k, _ in value.items()]) <= {"0", "1"}:
                            df = df.rename(columns={'Métrica': 'Clase'})
                            df['Clase'] = df['Clase'].map(lambda x: class_map.get(x, x))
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

    # Mostrar gráficas de entrenamiento si es fine-tuning
    st.markdown("---")
    plot_path = os.path.join(sel_row.get('path'), 'training_history.png')
    if os.path.exists(plot_path):
        st.markdown("<h4 style='color: #1f77b4;'>Curvas de Entrenamiento</h4>", unsafe_allow_html=True)
        st.image(plot_path, use_column_width=True)
    elif sel_row.get('experiment_type') and 'fine' in sel_row.get('experiment_type').lower():
        # Intentar generar las gráficas si hay datos de history en metrics
        if 'history' in metrics and metrics['history']:
            try:
                saved_path = plot_training_history(metrics['history'], 'fine-tuning', save_path=plot_path)
                if saved_path and os.path.exists(saved_path):
                    st.markdown("<h4 style='color: #1f77b4;'>Curvas de Entrenamiento</h4>", unsafe_allow_html=True)
                    st.image(saved_path, use_column_width=True)
            except Exception as e:
                st.info(f"No se pudieron generar las gráficas de entrenamiento: {e}")


def exploration_compare_view():
    """Vista de comparación de dos modelos/experimentos"""
    st.markdown("<h3 style='color: #1f77b4;'>Comparación de Experimentos</h3>", unsafe_allow_html=True)
    st.info("Selecciona dos experimentos para comparar sus métricas y visualizar las diferencias.")
    
    base_dir = os.path.dirname(__file__)
    base_workspace = os.path.dirname(base_dir)
    
    # Paths a los CSVs de cada dataset
    csv_dataset5 = os.path.join(base_dir, "Datasets_generados", "DATASET5", "labels.csv")
    csv_dataset5_calidad = os.path.join(base_dir, "Datasets_generados", "DATASET5_FC5_CALIDAD", "labels.csv")
    csv_final5_clean = os.path.join(base_dir, "Datasets_generados", "DATASET_FINAL5_CLEAN", "labels.csv")
    
    # Calcular hashes
    hash_dataset5 = calculate_csv_hash(csv_dataset5)
    hash_dataset5_calidad = calculate_csv_hash(csv_dataset5_calidad)
    hash_final5_clean = calculate_csv_hash(csv_final5_clean)

    def parse_experiment_from_name(folder_name):
        import re
        info = {"type": "unknown", "shots_train": None, "shots_test": None}
        name = folder_name.lower()

        if "zero" in name and ("shot" in name or "zero_shot" in name or "method_zero_shot" in name):
            info["type"] = "zero-shot"
            info["shots_train"] = "0%"
            info["shots_test"] = "100%"
            return info

        # detect ClipAdapter / few-shot
        if "clipadapter" in name or "method_clipadapter" in name:
            info["type"] = "Few-Shot (ClipAdapter)"
            
            # For few-shot, shots_train is absolute number, not percentage
            m = re.search(r"shots[_-]?train[_-]?(\d{1,3})", name)
            if m:
                info["shots_train"] = f"{m.group(1)} shots/class"
            else:
                info["shots_train"] = "10 shots/class"  # default
            
            info["shots_test"] = "100%"
            return info

        if "lp" in name or "linear" in name or "shots_train" in name or "method_lp" in name:
            info["type"] = "Linear Probing"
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

            try:
                if info["shots_train"] and not info["shots_test"]:
                    t = int(info["shots_train"].rstrip("%"))
                    info["shots_test"] = f"{100 - t}%"
            except Exception:
                pass

        return info

    def list_results_for_model(model_name):
        if model_name == "FLAIR":
            root = os.path.join(base_dir, "Implementación_modificada_modelos", "FLAIR_MODEL", "local_data", "results", "transferability")
        else:
            root = os.path.join(base_dir, "Implementación_modificada_modelos", "MM-Retinal", "KeepFIT", "KeepFIT-CFP", "results", "transferability")

        rows = []
        if not os.path.isdir(root):
            return rows
        for d in sorted(os.listdir(root), reverse=True):
            p = os.path.join(root, d)
            if not os.path.isdir(p):
                continue
            
            import re
            ds = "Desconocido"
            m = re.search(r"dataset_(DATASET_\w+)", d)
            if m:
                ds_token = m.group(1)
                if "FINAL5_CLEAN" in ds_token:
                    ds = "DATASET_FINAL5_CLEAN"
                elif "5_FC5_CALIDAD" in ds_token:
                    ds = "DATASET5_FC5_CALIDAD"
                elif ds_token == "DATASET5":
                    ds = "DATASET5"
                else:
                    ds = ds_token
            elif f"csv_{hash_final5_clean}" in d:
                ds = "DATASET_FINAL5_CLEAN"
            elif f"csv_{hash_dataset5_calidad}" in d:
                ds = "DATASET5_FC5_CALIDAD"
            elif f"csv_{hash_dataset5}" in d:
                ds = "DATASET5"
            else:
                lname = d.lower()
                if "final5_clean" in lname:
                    ds = "DATASET_FINAL5_CLEAN"
                elif "5_fc5_calidad" in lname:
                    ds = "DATASET5_FC5_CALIDAD"
                elif lname.endswith("dataset5") or "dataset5" in lname:
                    ds = "DATASET5"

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
                "computation_time": None,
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

    # Obtener todos los experimentos
    all_rows = []
    all_rows += list_results_for_model("FLAIR")
    all_rows += list_results_for_model("KeepFIT")

    if not all_rows:
        st.warning("No se encontraron experimentos para comparar.")
        return

    # Selector único de experimentos
    options = [f"{r['model']} | {r['dataset'].replace('DATASET', 'DS')} | {r['experiment_type']} | {os.path.basename(r['path'])}" for r in all_rows]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Experimento 1")
        idx1 = st.selectbox("Selecciona el primer experimento:", range(len(options)), 
                           format_func=lambda x: options[x], key="exp1")
    
    with col2:
        st.markdown("#### Experimento 2")
        idx2 = st.selectbox("Selecciona el segundo experimento:", range(len(options)), 
                           format_func=lambda x: options[x], key="exp2")
    
    if idx1 == idx2:
        st.warning("Has seleccionado el mismo experimento dos veces. Por favor, selecciona experimentos diferentes para comparar.")
        return
    
    exp1 = all_rows[idx1]
    exp2 = all_rows[idx2]
    
    # Detectar automáticamente el tipo de comparación
    same_model = exp1['model'] == exp2['model']
    same_exp_type = exp1['experiment_type'] == exp2['experiment_type']
    same_dataset = exp1['dataset'] == exp2['dataset']
    
    # Determinar etiquetas y modo según lo que está cambiando
    if same_model and same_exp_type and not same_dataset:
        # Comparando mismo modelo y experimento, diferentes datasets
        comparison_mode = "datasets"
        label1 = exp1['dataset']
        label2 = exp2['dataset']
        comparison_title = f"Comparación: {exp1['model']} - {exp1['experiment_type']}"
        st.info(f"Comparando mismo modelo ({exp1['model']}) y experimento ({exp1['experiment_type']}) en diferentes datasets")
    elif not same_model:
        # Comparando diferentes modelos
        comparison_mode = "models"
        label1 = f"{exp1['model']}"
        label2 = f"{exp2['model']}"
        comparison_title = "Comparación de Modelos"
        st.info(f"🤖 Comparando diferentes modelos: {exp1['model']} vs {exp2['model']}")
    else:
        # Otros casos (puede ser útil para debugging)
        comparison_mode = "general"
        label1 = f"{exp1['model']} - {exp1['dataset'].replace('DATASET', 'DS')}"
        label2 = f"{exp2['model']} - {exp2['dataset'].replace('DATASET', 'DS')}"
        comparison_title = "Comparación de Experimentos"
        st.info(f"🔬 Comparación general de experimentos")

    
    st.markdown("---")
    st.markdown(f"<h3 style='color: #1f77b4;'>{comparison_title}</h3>", unsafe_allow_html=True)
    
    # Obtener métricas
    metrics1 = exp1.get("metrics_raw", {})
    metrics2 = exp2.get("metrics_raw", {})
    
    if not metrics1 or not metrics2:
        st.error("No se pudieron cargar las métricas de uno o ambos experimentos.")
        return
    
    # Tabla comparativa de métricas principales
    comparison_data = {
        "Métrica": [],
        label1: [],
        label2: [],
        "Diferencia": []
    }
    
    main_metrics = {
        "aca_avg": "Precisión Balanceada",
        "kappa_avg": "Kappa",
        "f1_avg_avg": "F1-Score",
        "auc_avg_avg": "AUC",
        "sensitivity_avg_avg": "Sensibilidad",
        "specificity_avg_avg": "Especificidad"
    }
    
    for key, label in main_metrics.items():
        val1 = metrics1.get(key)
        val2 = metrics2.get(key)
        
        if val1 is not None and val2 is not None:
            comparison_data["Métrica"].append(label)
            comparison_data[label1].append(f"{val1:.4f}")
            comparison_data[label2].append(f"{val2:.4f}")
            diff = val2 - val1
            diff_str = f"{diff:+.4f}" if diff != 0 else "0.0000"
            comparison_data["Diferencia"].append(diff_str)
    
    df_comparison = pd.DataFrame(comparison_data)
    st.dataframe(df_comparison, use_container_width=True)
    
    import matplotlib.pyplot as plt
    
    # Preparar datos para gráfico
    metrics_to_plot = []
    values1 = []
    values2 = []
    labels_plot = []
    
    for key, label in main_metrics.items():
        val1 = metrics1.get(key)
        val2 = metrics2.get(key)
        if val1 is not None and val2 is not None:
            labels_plot.append(label)
            values1.append(val1)
            values2.append(val2)
    
    # Gráfico de diferencias
    st.markdown("---")
    st.markdown("<h4 style='color: #1f77b4;'>Diferencias Relativas</h4>", unsafe_allow_html=True)
    
    if labels_plot and values1 and values2:
        differences = [(v2 - v1) for v1, v2 in zip(values1, values2)]
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        colors = ['green' if d > 0 else 'red' for d in differences]
        bars = ax.barh(labels_plot, differences, color=colors, alpha=0.7)
        
        ax.set_xlabel(f'Diferencia ({label2} - {label1})', fontweight='bold')
        ax.set_title(f'Ventaja de {label2} sobre {label1}', fontweight='bold', pad=15)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        
        # Añadir valores dentro de las barras
        for i, (bar, diff) in enumerate(zip(bars, differences)):
            width = bar.get_width()
            # Colocar texto siempre dentro de la barra
            if diff > 0:
                x_pos = width * 0.95  # 95% del ancho para valores positivos
                ha = 'right'
            else:
                x_pos = width * 0.95  # 95% del ancho (hacia la izquierda para negativos)
                ha = 'left'
            
            ax.text(x_pos, bar.get_y() + bar.get_height()/2.,
                   f'{diff:+.4f}',
                   ha=ha,
                   va='center', fontsize=9, fontweight='bold', color='white')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    
    # Gráfico de barras comparativo
    st.markdown("---")
    st.markdown("<h4 style='color: #1f77b4;'>Visualización Comparativa</h4>", unsafe_allow_html=True)
    
    if labels_plot:
        # Determinar alpha según el dataset
        def get_alpha_for_dataset(dataset_name):
            ds_lower = dataset_name.lower()
            if "dataset5_fc5_calidad" in ds_lower or "fc5_calidad" in ds_lower:
                return 1.0  # Totalmente opaco
            elif "final5_clean" in ds_lower:
                return 0.7  # Opacidad media
            elif "dataset5" in ds_lower:
                return 0.4  # Más transparente
            return 0.8  # Por defecto
        
        alpha1 = get_alpha_for_dataset(label1)
        alpha2 = get_alpha_for_dataset(label2)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = range(len(labels_plot))
        width = 0.35
        
        bars1 = ax.bar([i - width/2 for i in x], values1, width, label=f"{exp1['model']}\n{label1}", alpha=alpha1, color='#1f77b4')
        bars2 = ax.bar([i + width/2 for i in x], values2, width, label=f"{exp2['model']}\n{label2}", alpha=alpha2, color='#ff7f0e')
        
        ax.set_xlabel('Configuración', fontweight='bold')
        ax.set_ylabel('Valor', fontweight='bold')
        if comparison_mode == "datasets":
            title = f'Comparación: {label1} vs {label2}'
        elif comparison_mode == "models":
            title = 'Comparación de Métricas entre Modelos'
        else:
            title = 'Comparación de Experimentos'
        ax.set_title(title, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_plot, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Añadir valores sobre las barras
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    
    # Comparación de métricas por clase
    st.markdown("---")
    st.markdown("<h4 style='color: #1f77b4;'>Métricas por Clase</h4>", unsafe_allow_html=True)
    
    class_metrics = ["acc_class_avg", "f1_class_avg", "auc_class_avg", "sensitivity_class_avg", "specificity_class_avg"]
    class_names_map = {"0": "NORMAL", "1": "GLAUCOMA"}
    
    # Recopilar datos para gráfico
    class_comparison_data = {}
    metric_labels = {
        "acc_class_avg": "Precisión",
        "f1_class_avg": "F1-Score",
        "auc_class_avg": "AUC",
        "sensitivity_class_avg": "Sensibilidad",
        "specificity_class_avg": "Especificidad"
    }
    
    for metric_key in class_metrics:
        val1 = metrics1.get(metric_key)
        val2 = metrics2.get(metric_key)
        
        # Manejar tanto diccionarios como listas
        if val1 and val2:
            if isinstance(val1, list) and isinstance(val2, list) and len(val1) >= 2 and len(val2) >= 2:
                # Las métricas son listas [valor_clase_0, valor_clase_1]
                class_comparison_data[metric_key] = {
                    "label": metric_labels.get(metric_key, metric_key),
                    "normal": {"exp1": val1[0], "exp2": val2[0]},
                    "glaucoma": {"exp1": val1[1], "exp2": val2[1]},
                    "keys": (0, 1)
                }
            elif isinstance(val1, dict) and isinstance(val2, dict):
                # Las métricas son diccionarios
                keys_to_try = [("0", "1"), (0, 1), ("NORMAL", "GLAUCOMA")]
                for key0, key1 in keys_to_try:
                    if key0 in val1 and key0 in val2 and key1 in val1 and key1 in val2:
                        class_comparison_data[metric_key] = {
                            "label": metric_labels.get(metric_key, metric_key),
                            "normal": {"exp1": val1[key0], "exp2": val2[key0]},
                            "glaucoma": {"exp1": val1[key1], "exp2": val2[key1]},
                            "keys": (key0, key1)
                        }
                        break
    
    if class_comparison_data:
        # Crear gráfico de barras agrupadas por clase
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        metrics_list = list(class_comparison_data.keys())
        labels = [class_comparison_data[m]["label"] for m in metrics_list]
        
        # Datos para NORMAL
        normal_exp1 = [class_comparison_data[m]["normal"]["exp1"] for m in metrics_list]
        normal_exp2 = [class_comparison_data[m]["normal"]["exp2"] for m in metrics_list]
        
        # Datos para GLAUCOMA
        glaucoma_exp1 = [class_comparison_data[m]["glaucoma"]["exp1"] for m in metrics_list]
        glaucoma_exp2 = [class_comparison_data[m]["glaucoma"]["exp2"] for m in metrics_list]
        
        x = range(len(labels))
        width = 0.35
        
        # Subplot 1: NORMAL
        bars1 = ax1.bar([i - width/2 for i in x], normal_exp1, width, label=label1, alpha=0.8, color='#1f77b4')
        bars2 = ax1.bar([i + width/2 for i in x], normal_exp2, width, label=label2, alpha=0.8, color='#ff7f0e')
        
        ax1.set_xlabel('Métricas', fontweight='bold')
        ax1.set_ylabel('Valor', fontweight='bold')
        ax1.set_title('Clase: NORMAL', fontweight='bold', pad=15)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        ax1.set_ylim([0, 1.0])
        
        # Subplot 2: GLAUCOMA
        bars3 = ax2.bar([i - width/2 for i in x], glaucoma_exp1, width, label=label1, alpha=0.8, color='#1f77b4')
        bars4 = ax2.bar([i + width/2 for i in x], glaucoma_exp2, width, label=label2, alpha=0.8, color='#ff7f0e')
        
        ax2.set_xlabel('Métricas', fontweight='bold')
        ax2.set_ylabel('Valor', fontweight='bold')
        ax2.set_title('Clase: GLAUCOMA', fontweight='bold', pad=15)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
        ax2.set_ylim([0, 1.0])
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        
        # Tabla detallada en expander
        with st.expander("Ver Tabla Detallada por Clase"):
            for metric_key in metrics_list:
                val1 = metrics1.get(metric_key)
                val2 = metrics2.get(metric_key)
                metric_name = class_comparison_data[metric_key]["label"]
                key0, key1 = class_comparison_data[metric_key]["keys"]
                
                st.markdown(f"**{metric_name}**")
                comp_class = {
                    "Clase": [],
                    label1: [],
                    label2: [],
                    "Diferencia": []
                }
                
                # Manejar listas y diccionarios
                if isinstance(val1, list) and isinstance(val2, list):
                    # Son listas [valor_clase_0, valor_clase_1]
                    for idx, class_name in enumerate(["NORMAL", "GLAUCOMA"]):
                        comp_class["Clase"].append(class_name)
                        comp_class[label1].append(f"{val1[idx]:.4f}")
                        comp_class[label2].append(f"{val2[idx]:.4f}")
                        diff = val2[idx] - val1[idx]
                        comp_class["Diferencia"].append(f"{diff:+.4f}")
                else:
                    # Son diccionarios
                    for class_id in [key0, key1]:
                        if class_id in val1 and class_id in val2:
                            comp_class["Clase"].append(class_names_map.get(str(class_id), str(class_id)))
                            comp_class[label1].append(f"{val1[class_id]:.4f}")
                            comp_class[label2].append(f"{val2[class_id]:.4f}")
                            diff = val2[class_id] - val1[class_id]
                            comp_class["Diferencia"].append(f"{diff:+.4f}")
                
                df_class = pd.DataFrame(comp_class)
                st.table(df_class)
    else:
        st.info("No hay métricas por clase disponibles para comparar.")



# =============================
# Render tabs
# =============================

tab1, tab2, tab3 = st.tabs(["Clasificación", "Exploración", "Configuración"])
with tab1:
    classification_ui()
with tab2:
    exploration_ui()
with tab3:
    batch_experiments_ui()
