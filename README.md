# Glaucoma Classification using Deep Learning Models
## Bachelor's Thesis - FLAIR vs KeepFIT Comparison

---

## Description of the Project

This project is a **Bachelor's Thesis (TFG)** that compares two deep learning models specialized in analyzing ophthalmological images:

- **FLAIR**: Vision model based on transformers for zero-shot/few-shot classification
- **KeepFIT**: Multimodal model for retinal images (fundus photography)

The objective is to classify ophthalmological images into two categories:
- **Normal**: Patients without glaucoma
- **Glaucoma**: Patients diagnosed with glaucoma

### Main Features
- Robust preprocessing of medical images
- Multi-variant dataset generation with quality filtering
- Multi-fold cross-validation evaluation
- Interactive result visualization using Streamlit
- Model comparison with detailed metrics (AUC, F1, Accuracy, Kappa)  

---

## Requirements

### Recommended Hardware
- NVIDIA GPU with CUDA 11.8+ (to accelerate processing)
- Minimum 8GB RAM
- ~50GB disk space (for datasets + models)

### Required Software
- Python 3.9 or higher
- pip (Python package manager)

---

## Installation of Dependencies

### Step 1: Clone the Repository
```bash
git clone https://github.com/ALBALOZANOG/multimodal_dl_glaucoma_evaluation
```

### Step 2: Install Python Dependencies
```bash
pip install -r requirements.txt
```

### Main Dependencies
- **streamlit**: Interactive web interface
- **pandas**: Data analysis and manipulation
- **numpy, scipy**: Numerical computations
- **matplotlib, seaborn**: Visualizations
- **scikit-learn**: ML metrics and utilities
- **torch, torchvision**: Deep Learning
- **transformers**: Pre-trained models
- **pillow**: Image processing
- **optuna**: Hyperparameter optimization

---

## Project Structure

```
2025_TFG_AlbaLozano/
├── app.py                              # Main Streamlit interface
├── preprocessing.ipynb                 # Preprocessing notebook
├── dataset_generation.ipynb            # Dataset generation notebook
├── flair_model.py                      # FLAIR model module
├── keepfit_model.py                    # KeepFIT model module
├── requirements.txt                    # Python dependencies
├── Datasets_originales/                # Original RAW datasets (optional, for re-processing)
├── Datasets_generados/                 # Processed datasets (READY TO USE)
│   ├── DATASET5/                      # Raw unified dataset
│   ├── DATASET_FINAL5_CLEAN/          # Final clean dataset (MAIN - used by app)
│   ├── DATASET5_FC5_CALIDAD/          # Quality-filtered dataset
│   └── LOGS_CACHE/                    # Processing cache
├── Implementación_modificada_modelos/  # Modified models
│   ├── FLAIR_MODEL/                   # FLAIR implementation
│   └── MM-Retinal/                    # KeepFIT implementation
└── experiment_cache/                   # Experiment results cache
```

---

## Quick Start Guide

### Important: Pre-processed Datasets Ready

The repository already includes **pre-processed and unified datasets** in `Datasets_generados/`. You can use these datasets immediately to run experiments and predictions without any additional preprocessing:

- **DATASET_FINAL5_CLEAN**: Main dataset used by the application (recommended for most use cases)
- **DATASET5_FC5_CALIDAD**: Quality-filtered dataset (only images with Laplacian Variance >= 75)

### Optional: Re-processing Original Datasets

If you want to perform preprocessing again or use a different configuration, you will need to download the original datasets from the following links and save them in a `Datasets_originales/` folder.

#### Step 1: Create the Datasets Folder (Optional)
```bash
mkdir -p Datasets_originales
```

#### Step 2: Download the Datasets

Download the original datasets from the following links and extract them into `Datasets_originales/`:

**Important**: Replace the following placeholders with the actual dataset links:

**Dataset 1: RIM-ONE (Retinal Image Database for Glaucoma Assessment)**
```
Link: https://www.kaggle.com/datasets/orvile/rim-one-retinal-dataset-for-assessing-glaucoma
Instructions: Download from Kaggle and extract to Datasets_originales/
```

**Dataset 2: Chaksu (Glaucoma Specific Fundus Image Database)**
```
Link: https://figshare.com/articles/dataset/Ch_k_u_A_glaucoma_specific_fundus_image_database/20123135
Instructions: Download from Figshare and extract to Datasets_originales/
```

**Dataset 3: BrG (Brasil Glaucoma)**
```
Link: https://www.kaggle.com/datasets/clerimar/brasil-glaucoma-brg
Instructions: Download from Kaggle and extract to Datasets_originales/
```

**Dataset 4: HYGD (Hillel Yaffe Glaucoma Dataset)**
```
Link: https://physionet.org/content/hillel-yaffe-glaucoma-dataset/1.0.0/Images/#files-panel
Instructions: Download from PhysioNet and extract to Datasets_originales/
```

#### Step 3: Expected Structure of Datasets_originales
```
Datasets_originales/
├── RIM-ONE_DL_images/          # RIM-ONE Dataset
│   ├── NORMAL/
│   ├── GLAUCOMA/
│   └── ...
├── CHAKSU/                     # Chaksu Dataset
│   ├── 1.0_Original_Fundus_Images/
│   │   ├── Bosch/
│   │   ├── Forus/
│   │   └── Remidio/
│   ├── 6.0_Glaucoma_Decision/
│   └── ...
├── BrG_Dataset/                # BrG Dataset
│   ├── NORMAL/
│   ├── GLAUCOMA/
│   └── ...
└── HYGD_Dataset/               # HYGD Dataset
    ├── Images/
    ├── Labels.csv
Preprocessing reads the original datasets and performs:
- Detection and removal of corrupted images
- Resolution normalization
- Contrast enhancement (CLAHE)
- Intensity normalization
- Resizing to 512x512

#### Open the notebook:
```bash
jupyter notebook preprocessing.ipynb
```

Or if using VS Code, open the file `preprocessing.ipynb` directly and run all cells.

**Estimated time**: 30-60 minutes (depends on data volume)

**Expected output**:
```
Datasets_generados/
├── DATASET_PREP4/              # Preprocessed images
├── DATASET_PREP4_desc/         # Images with descriptor analysis
└── DATASET_FINAL4_CLEAN/       # Final clean dataset
```

---

### Step 5: Generate Final Datasets (Optional)

Dataset generation applies advanced techniques:
- Automatic outlier removal (Laplacian Variance)
- Image quality analysis
- Data augmentation (if applicable)
- Train/validation/test split
- LAB and RGB statistics calculation

#### Open the notebook:
```bash
jupyter notebook dataset_generation.ipynb
```

Or run all cells in VS Code.

**Estimated time**: 20-40 minutes

**Expected output**:
```
Datasets_generados/
├── DATASET_FINAL5_CLEAN/       # Final clean dataset (USED BY THE APP)
│   ├── images/                 # Processed images
│   ├── labels.csv              # Labels
│   └── labels_for_flair.csv    # FLAIR format labels
└── DATASET5_FC5_CALIDAD/       # Quality analysis
```

---

## Dataset Generation Pipeline

The dataset generation process creates multiple datasets with different filtering strategies:

### Dataset Variants Generated

```
DATASET_FINAL4_CLEAN (Input from preprocessing)
    |
    +--- DATASET5 (Raw unified dataset)
    |    Contains all images from all datasets combined
    |    Files: images/ and labels.csv
    |
    +--- DATASET_FINAL5_CLEAN (Main dataset - NO outlier removal)
    |    Applies quality analysis but keeps all images above LV threshold
    |    Statistics: LAB and RGB color values calculated
    |    Train/Val/Test split created
    |    Files: 
    |      - images/
    |      - labels.csv
    |      - labels_for_flair.csv
    |    Recommended for: General experiments and model training
    |
    +--- DATASET5_FC5_CALIDAD (Quality-filtered dataset)
         Strict quality filtering using Laplacian Variance threshold
         Only includes images with LV >= 75 (high sharpness)
         Removes approximately 69% of images (keeps ~30%)
         Generates two CSVs:
         - labels.csv: Only high-quality images
         - rejected_low_quality.csv: Images excluded due to low quality
         Files:
           - images/
           - labels.csv
           - rejected_low_quality.csv
         Recommended for: Experiments requiring high image quality
```

### Quality Filtering Details

**Laplacian Variance (LV) Metric:**
- Measures image sharpness and focus quality
- Higher values = sharper, better-focused images
- LV >= 75: High-quality images (accepted)
- LV < 75: Low-quality/blurry images (rejected)

**Process Flow in dataset_generation.ipynb:**

1. Load DATASET_FINAL4_CLEAN images
2. Calculate LAB and RGB statistics for each image
3. Calculate Laplacian Variance for each image
4. Detect outliers using IQR method (factor = 1.5)
5. Generate DATASET5 with all images + statistics
6. Create DATASET_FINAL5_CLEAN by removing extreme outliers only
7. Create DATASET5_FC5_CALIDAD by applying strict LV threshold

**Output statistics example:**
```
Total images processed: 3039
Outliers detected (IQR method): 308 (10.13%)
After outlier removal: 2731 images

Quality filter (LV >= 75):
- High quality images: 931 (30.65%)
- Low quality images: 1800 (69.35%)

DATASET5_FC5_CALIDAD contains: 931 high-quality images
```

---

### Step 6: Run the Main Application

The application is an interactive interface (Streamlit) that allows:
- Select models (FLAIR / KeepFIT)
- View experiment results
- Compare metrics between models
- Make predictions on new images
- Analyze cross-fold stability

#### Launch the application:
```bash
streamlit run app.py
```

**Expected output**:
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Open `http://localhost:8501` in your browser.

---

## Workflow Explanation

### Phase 1: Preprocessing (`preprocessing.ipynb`)

```
Original Datasets (RAW)
    |
    [Detect and remove corrupted images]
    |
    [Normalize resolutions]
    |
    [Enhance contrast - CLAHE]
    |
    [Normalize intensity]
    |
    [Resize to 512x512]
    |
DATASET_FINAL4_CLEAN (preprocessed)
```

**Main functions:**
- `traverse_directories_and_get_paths()`: Locates all images
- `get_unique_resolution_data()`: Analyzes resolutions
- `preprocess_image()`: Applies transformations
- `save_cache()`: Saves results to cache for quick recovery

---

### Phase 2: Dataset Generation (`dataset_generation.ipynb`)

```
DATASET_FINAL4_CLEAN
    |
    [Calculate Laplacian Variance for each image]
    |
    [Calculate LAB and RGB color statistics]
    |
    [Detect outliers using IQR method]
    |
    [Generate DATASET5 - all images with stats]
    |
    +-> DATASET_FINAL5_CLEAN
    |   (removes only extreme outliers)
    |   ALL IMAGES (except extreme outliers)
    |   Recommended for general use
    |
    +-> DATASET5_FC5_CALIDAD
        (applies strict quality filter: LV >= 75)
        ONLY HIGH-QUALITY IMAGES (~30%)
        Recommended for quality-critical experiments
```

**Main functions:**
- `calculate_laplacian_variance()`: Measures image sharpness
- `calculate_lab_rgb_stats_global()`: Calculates color statistics
- `find_extreme_outliers()`: Detects anomalous images using IQR
- `get_label_for_image()`: Maps images to labels from CSVs

---

### Phase 3: Training and Evaluation (modules)

#### **FLAIR Model (`flair_model.py`)**
- Loads pre-trained model from HuggingFace
- Supports: Zero-shot, Linear-probe, Fine-tuning
- Output: Classification probabilities
- GitHub: https://github.com/jusiro/FLAIR

#### **KeepFIT Model (`keepfit_model.py`)**
- Loads pre-trained model specialized for retina
- Multimodal architecture for medical images
- Output: Predictions + confidence scores
- GitHub: https://github.com/lxirich/MM-Retinal/tree/main/KeepFIT

---

### Phase 4: Visualization and Interaction (Streamlit `app.py`)

```
Streamlit App
├── Model Selection
├── Dataset Loading
├── Results Visualization
│   ├── Metrics per fold
│   ├── Stability boxplots
│   ├── ROC curves
│   ├── Confusion matrices
│   └── Model comparisons
├── Individual Prediction
└── Experiment Analysis
```

---

## Evaluated Metrics

The application calculates and visualizes:

| Metric | Description | Range |
|--------|-------------|-------|
| **AUC** | Area Under Curve (ROC) | 0-1 |
| **F1-Score** | Harmonic mean of Precision/Recall | 0-1 |
| **Accuracy (ACA)** | Percentage of correct predictions | 0-100% |
| **Kappa** | Agreement beyond chance (Cohen's Kappa) | -1 to 1 |
| **Sensitivity** | True Positive Rate | 0-1 |
| **Specificity** | True Negative Rate | 0-1 |

---

## Data Structure

### Labels CSV Format

**DATASET_FINAL5_CLEAN/labels.csv:**
```csv
image_name,label,dataset_source,mean_l,mean_a,mean_b,mean_r,mean_g,mean_b_rgb,laplacian_variance
image_001.jpg,NORMAL,RIM-ONE,80.5,128.2,130.1,200.3,180.2,150.1,500.3
image_002.jpg,GLAUCOMA,CHAKSU,75.2,127.8,129.5,195.1,175.5,145.2,600.1
...
```

**DATASET5_FC5_CALIDAD/labels.csv:**
```csv
image_name,label,dataset_source,mean_l,mean_a,mean_b,mean_r,mean_g,mean_b_rgb,laplacian_variance
image_001.jpg,NORMAL,RIM-ONE,80.5,128.2,130.1,200.3,180.2,150.1,650.3
image_005.jpg,GLAUCOMA,CHAKSU,78.2,128.5,131.2,198.1,178.5,148.2,710.1
...
```

**DATASET5_FC5_CALIDAD/rejected_low_quality.csv:**
```csv
image_name,label,dataset_source,laplacian_variance,reason
image_003.jpg,NORMAL,RIM-ONE,45.2,Low sharpness (LV < 75)
image_004.jpg,GLAUCOMA,CHAKSU,62.1,Low sharpness (LV < 75)
...
```

### Results JSON (experiment_cache/)

```json
{
  "model": "FLAIR",
  "dataset": "DATASET_FINAL5_CLEAN",
  "auc_avg_avg": 0.87,
  "f1_avg_avg": 0.85,
  "aca_avg": 0.83,
  "kappa_avg": 0.78,
  "auc_fold_0": 0.88,
  "f1_fold_0": 0.86,
  "sensitivity_avg": 0.82,
  "specificity_avg": 0.84,
  "timestamp": "2025-04-26T10:30:00"
}
```

---

## Configuration and Customization

### Preprocessing Parameters (in `preprocessing.ipynb`)

```python
TARGET_SIZE = (512, 512)              # Final image size
MU_TARGET = 80.0                      # Target intensity mean
SIGMA_TARGET = 50.0                   # Target standard deviation
CLAHE_DETAIL_CLIP = 1.2               # CLAHE contrast factor
MIN_DIMENSION_FILTER = 500            # Minimum image dimension
OUTLIER_THRESHOLD_FACTOR = 3.0        # IQR factor for preprocessing outliers

# Dataset-specific crop factors
PRECROP_FACTOR_BOSCH = 0.7           # RIM-ONE preprocessing
CROP_FACTOR_CHAKSU = 0.4             # Chaksu preprocessing
CROP_FACTOR_BRG = 0.5                # BrG preprocessing
CROP_FACTOR_HYGD = 0.45              # HYGD preprocessing
```

### Dataset Generation Parameters (in `dataset_generation.ipynb`)

```python
LV_QUALITY_THRESHOLD = 75             # Laplacian Variance threshold for quality filter
OUTLIER_THRESHOLD_FACTOR = 1.5        # IQR factor for outlier detection

# Output directories
OUTPUT_DIR_DATASET5 = 'Datasets_generados/DATASET5'
OUTPUT_DIR_FINAL5_CLEAN = 'Datasets_generados/DATASET_FINAL5_CLEAN'
OUTPUT_DIR_FINAL5_NO_OUTLIERS = 'Datasets_generados/DATASET_FINAL5_CLEAN'
OUTPUT_DIR_CALIDAD = 'Datasets_generados/DATASET5_FC5_CALIDAD'
```

---

## Choosing the Right Dataset

**Use DATASET_FINAL5_CLEAN if:**
- You want to use all available images
- Training with more data is preferred
- You're doing general model evaluation
- You want maximum dataset diversity

**Use DATASET5_FC5_CALIDAD if:**
- You only want high-quality, sharp fundus images
- Quality is critical for your application
- You're evaluating model performance on pristine data
- You want to reduce noise from blurry images
- You're doing quality-critical medical analysis

---

## Troubleshooting

### Error: "No such file or directory: Datasets_originales"
```bash
# Solution: Create the folder
mkdir -p Datasets_originales
```

### Error: "CUDA out of memory"
```python
# Use CPU instead of GPU (slower):
device = "cpu"  # in flair_model.py and keepfit_model.py
```

### Images not loading in Streamlit
- Check that `Datasets_generados/DATASET_FINAL5_CLEAN/images/` exists
- Check folder read permissions

### Module import error
```bash
# Reinstall dependencies:
pip install --upgrade -r requirements.txt
```

### Dataset files are empty or incomplete
- Run preprocessing notebook first (Step 4)
- Then run dataset generation notebook (Step 5)
- Ensure original datasets are properly extracted in Datasets_originales/

---

## Future Steps / Improvements

- [ ] Integrate more medical datasets
- [ ] Implement automatic hyperparameter fine-tuning
- [ ] Create REST API for predictions
- [ ] Add explainability methods (GradCAM, SHAP)
- [ ] Support for real-time image upload and analysis
- [ ] Export models to ONNX for edge deployment
- [ ] Multi-class classification (different glaucoma types)

---

## References

- **Repository**: https://github.com/ALBALOZANOG/multimodal_dl_glaucoma_evaluation
- **FLAIR Model**: https://github.com/jusiro/FLAIR
- **KeepFIT Model**: https://github.com/lxirich/MM-Retinal/tree/main/KeepFIT
- **RIM-ONE Dataset**: https://www.kaggle.com/datasets/orvile/rim-one-retinal-dataset-for-assessing-glaucoma
- **Chaksu Dataset**: https://figshare.com/articles/dataset/Ch_k_u_A_glaucoma_specific_fundus_image_database/20123135
- **BrG Dataset**: https://www.kaggle.com/datasets/clerimar/brasil-glaucoma-brg
- **HYGD Dataset**: https://physionet.org/content/hillel-yaffe-glaucoma-dataset/1.0.0/Images/

---

## License

This project is part of the Bachelor's Thesis of Alba Lozano.

---

## Contact

For questions or to report issues, contact the project developer.

---

## Changelog

### v1.0 (2025-04-26)
- Robust preprocessing with dataset-specific handling
- Multi-variant dataset generation (DATASET_FINAL5_CLEAN and DATASET5_FC5_CALIDAD)
- Advanced quality filtering using Laplacian Variance
- Complete Streamlit interface for model evaluation
- FLAIR vs KeepFIT comparison with detailed metrics
- Advanced visualizations and cross-fold stability analysis
- Comprehensive documentation and configuration options
