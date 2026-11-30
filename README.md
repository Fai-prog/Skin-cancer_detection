# 🔬 Skin Cancer Detection Using Random Forest and MobileNetV2

A machine learning project that classifies skin lesion images as **benign** (non-cancerous) or **malignant** (cancerous), and compares a classical machine learning model with a deep learning model.

> ⚠️ **Disclaimer:** This is an academic prototype built for learning purposes. It is **not** a medical tool and must **not** be used to diagnose anyone. Please consult a dermatologist for any skin concern.

---

## 👩‍💻 Project Team

| Name | Roll Number |
|---|---|
| Faiza Ashraf | 01-168262-012 |
| Fatima | 01-168252-010 |

**Supervisor:** Ms Afrah Naeem
**Department:** Computer Science, Bahria University, Islamabad
**GitHub:** [Insert repository URL]

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Objectives](#-objectives)
3. [Dataset](#-dataset)
4. [Models Used](#-models-used)
5. [Project Workflow](#-project-workflow)
6. [Folder and File Structure](#-folder-and-file-structure)
7. [Libraries Used](#-libraries-used)
8. [Installation and Setup](#-installation-and-setup)
9. [How to Run the Project](#-how-to-run-the-project)
10. [Results](#-results)
11. [Key Findings](#-key-findings)
12. [Limitations](#-limitations)
13. [Future Work](#-future-work)
14. [References](#-references)

---

## 📖 Project Overview

Skin cancer, especially melanoma, is a serious health problem, and early detection is very important. Doctors usually check skin lesions visually, but this needs expert knowledge and time.

In this project, we built a system that learns from labelled skin lesion images and predicts whether a new image is **benign (0)** or **malignant (1)**. This is a **binary image classification** problem.

We compare **two different approaches**:

- **Random Forest** – a classical machine learning model (baseline)
- **MobileNetV2** – a deep learning Convolutional Neural Network (CNN) using transfer learning

The main goal is to show that a CNN, which understands the shape and texture of an image, performs better than a classical model that only sees a flat list of pixel values. The project also shows why **accuracy alone is misleading** when the dataset is highly imbalanced.

---

## 🎯 Objectives

1. Prepare labelled skin lesion images for binary classification.
2. Train a **Random Forest** model using flattened 64×64 pixel features.
3. Train a **MobileNetV2** CNN model using 224×224 images.
4. Compare both models using accuracy, precision, recall, F1-score, confusion matrix and ROC-AUC.
5. Build a simple web app where a user can upload an image and get a prediction.

---

## 📂 Dataset

### Source

| Item | Details |
|---|---|
| Original dataset | ISIC 2020 Skin Lesion Analysis (International Skin Imaging Collaboration) |
| Version used | 224×224 resized JPEG version from Kaggle |
| Kaggle ID | `nischaydnk/isic-2020-jpg-224x224-resized` |
| Download method | `kagglehub` Python library |
| Image format | RGB JPEG, 224×224 pixels |
| Metadata file | `train-metadata.csv` |

### Metadata Columns

| Column | Meaning |
|---|---|
| `isic_id` | Unique image name (e.g. `ISIC_2637011`) |
| `patient_id` | ID of the patient the image belongs to |
| `target` | Label: `0` = benign, `1` = malignant |

### Class Distribution (Full Dataset)

| Class | Label | Number of Images | Percentage |
|---|---|---|---|
| Benign | 0 | 32,542 | 98.24% |
| Malignant | 1 | 584 | 1.76% |
| **Total** | | **33,126** | **100%** |

The dataset is **highly imbalanced**: for every malignant image there are about 56 benign images.

### Sample Used in This Project

Because of memory limits, we used a **stratified random sample of 2,000 images**. "Stratified" means the benign/malignant ratio in the sample stays the same as in the full dataset. The sample was split 80:20:

| Split | Total Images | Benign | Malignant |
|---|---|---|---|
| Training | 1,600 | 1,572 | 28 |
| Testing | 400 | 393 | 7 |
| **Total** | **2,000** | **1,965** | **35** |

The split is saved in `data/split.csv`, so **both models are trained and tested on exactly the same images**. This makes the comparison fair.

---

## 🤖 Models Used

### 1. Random Forest (Baseline Model)

Random Forest is an ensemble of many decision trees. Each tree makes a prediction, and the final answer is decided by majority vote.

| Setting | Value |
|---|---|
| Input | 64×64×3 image flattened into **12,288 features** |
| Number of trees | 100 |
| Class weight | `balanced` (gives more importance to the rare malignant class) |
| Random state | 42 |

**Weakness:** When an image is flattened, the model only sees a long list of numbers. It does not know which pixels are next to each other, so it cannot properly understand edges, borders, shapes or textures.

### 2. MobileNetV2 (Deep Learning Model – Transfer Learning)

MobileNetV2 is a lightweight Convolutional Neural Network designed by Google. It was **pretrained on ImageNet** (more than 1 million images), so it already knows how to detect general visual patterns like edges, colours and textures. We reuse this knowledge for skin lesions. This is called **transfer learning**.

**Architecture:**

```
Input image (224×224×3)
        ↓
Rescaling ([0, 1] → [-1, 1], the range MobileNetV2 expects)
        ↓
MobileNetV2 base (pretrained on ImageNet, FROZEN)
        ↓
GlobalAveragePooling2D
        ↓
Dense (128 neurons, ReLU)
        ↓
Dropout (0.5)
        ↓
Dense (1 neuron, Sigmoid) → probability of malignant
```

| Setting | Value |
|---|---|
| Input size | 224×224×3 |
| Pretrained weights | ImageNet |
| Base layers | Frozen (not retrained) |
| Optimizer | Adam |
| Loss function | Binary cross-entropy |
| Metrics | Accuracy, AUC |
| Epochs | 10 |
| Batch size | 32 |
| Class weight | `balanced` |
| Decision threshold | 0.5 |

**Why "frozen"?** Freezing the base keeps the pretrained ImageNet knowledge and only trains the small custom head on top. This is faster and works well with a small dataset.

---

## 🔄 Project Workflow

```
 ┌────────────────────┐
 │ 1. Download data   │  download_data.py
 └─────────┬──────────┘
           ↓
 ┌────────────────────┐
 │ 2. Load + split    │  data_loader.py  → data/split.csv
 └─────────┬──────────┘
           ↓
 ┌────────────────────┐
 │ 3. Preprocessing   │  preprocess.py
 └─────────┬──────────┘
           ↓
     ┌─────┴──────┐
     ↓            ↓
 ┌────────┐  ┌──────────────┐
 │ 4a. RF │  │ 4b. MobileNet│  train_rf.py / train_cnn.py
 └───┬────┘  └──────┬───────┘
     └──────┬───────┘
            ↓
 ┌────────────────────┐
 │ 5. Compare models  │  evaluate.py
 └─────────┬──────────┘
           ↓
 ┌────────────────────┐
 │ 6. Web app demo    │  app.py
 └────────────────────┘
```

### Preprocessing Steps

Every image goes through the same steps:

| Step | What it does | Why |
|---|---|---|
| 1. Load image | Read image with OpenCV | OpenCV is fast for image processing |
| 2. BGR → RGB | Convert colour order | OpenCV loads images as BGR by default |
| 3. Gaussian blur | 3×3 kernel, sigma 0 | Removes small noise |
| 4. Resize | 64×64 for RF, 224×224 for CNN | Each model needs a fixed input size |
| 5. Normalize | Divide pixels by 255 | Scales pixel values to the range [0, 1] |
| 6. Flatten (RF only) | 64×64×3 → 12,288 values | Random Forest needs a 1D feature vector |

Labels are encoded with `LabelEncoder` (benign = 0, malignant = 1).

---

## 🗂️ Folder and File Structure

```
Skin cancer detection/
│
├── data/
│   ├── dataset_path.txt          # location of the downloaded dataset (auto-created)
│   └── split.csv                 # 1600 train / 400 test image list (auto-created)
│
├── models/
│   ├── rf_model.joblib           # trained Random Forest
│   └── cnn_model.keras           # trained MobileNetV2
│
├── results/
│   ├── rf_confusion_matrix.png   # Random Forest confusion matrix
│   ├── rf_roc_curve.png          # Random Forest ROC curve
│   ├── rf_predictions.csv        # Random Forest test predictions
│   ├── cnn_confusion_matrix.png  # MobileNetV2 confusion matrix
│   ├── cnn_roc_curve.png         # MobileNetV2 ROC curve
│   ├── cnn_training_history.png  # accuracy and AUC per epoch
│   ├── cnn_predictions.csv       # MobileNetV2 test predictions
│   ├── roc_comparison.png        # both ROC curves in one graph
│   ├── metrics_comparison.png    # bar chart comparing both models
│   └── model_comparison.csv      # final comparison table
│
├── src/
│   ├── config.py                 # all settings and folder paths
│   ├── data_loader.py            # loads CSV, finds images, creates train/test split
│   ├── preprocess.py             # blur, resize, normalize, flatten
│   ├── train_rf.py               # trains and evaluates Random Forest
│   ├── train_cnn.py              # trains and evaluates MobileNetV2
│   └── evaluate.py               # compares both models
│
├── venv/                         # virtual environment (not uploaded to GitHub)
├── app.py                        # Streamlit web app
├── check_setup.py                # checks that all libraries are installed
├── download_data.py              # downloads the dataset from Kaggle
├── requirements.txt              # list of required libraries
└── README.md                     # project documentation
```

### What Each File Does

| File | Purpose |
|---|---|
| `check_setup.py` | Imports every library and prints its version to confirm the setup works. |
| `download_data.py` | Downloads the ISIC 2020 dataset using `kagglehub` and saves its location to `data/dataset_path.txt`. |
| `src/config.py` | Stores all settings in one place: paths, image sizes, sample size, epochs, batch size and random seed. |
| `src/data_loader.py` | Reads the metadata CSV, encodes labels, links each row to its image file, takes a stratified 2,000-image sample and saves an 80:20 split. |
| `src/preprocess.py` | Applies Gaussian blur, resizing and normalization. Also flattens images for Random Forest. |
| `src/train_rf.py` | Trains Random Forest, prints the classification report and saves the model, plots and predictions. |
| `src/train_cnn.py` | Builds and trains MobileNetV2 with a batch generator, then saves the model, plots and predictions. |
| `src/evaluate.py` | Loads saved predictions of both models and creates a comparison table and graphs. No retraining needed. |
| `app.py` | Web interface: upload an image and see the prediction and malignant probability. |

---

## 📚 Libraries Used

| Library | Purpose in This Project |
|---|---|
| **Python 3.10+** | Programming language |
| **TensorFlow / Keras** | Building and training the MobileNetV2 CNN |
| **scikit-learn** | Random Forest, train/test split, label encoding, class weights and evaluation metrics |
| **OpenCV** (`opencv-python`) | Loading images, Gaussian blur, resizing and colour conversion |
| **NumPy** | Working with image arrays and numbers |
| **Pandas** | Reading and handling the metadata CSV and split files |
| **Matplotlib** | Drawing ROC curves, training history and bar charts |
| **Seaborn** | Drawing confusion matrix heatmaps |
| **kagglehub** | Downloading the dataset directly from Kaggle |
| **joblib** | Saving and loading the trained Random Forest model (comes with scikit-learn) |
| **Streamlit** | Building the simple web app |

---

## ⚙️ Installation and Setup

### Requirements

- Windows / macOS / Linux
- Python 3.10 or newer
- VS Code (with the **Python** and **Jupyter** extensions)
- A Kaggle account (for downloading the dataset)
- About 2–3 GB of free disk space

### Step 1: Open the project in VS Code

`File → Open Folder → Skin cancer detection`

Open a terminal with `Terminal → New Terminal`.

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

### Step 3: Activate the virtual environment

Windows:
```bash
venv\Scripts\activate
```

macOS / Linux:
```bash
source venv/bin/activate
```

You should now see `(venv)` at the start of the terminal line.

> If Windows shows *"running scripts is disabled"*, run this once and try again:
> ```bash
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

### Step 4: Install the libraries

```bash
pip install -r requirements.txt
```

`requirements.txt` contains:
```
tensorflow
scikit-learn
opencv-python
numpy
pandas
matplotlib
seaborn
kagglehub
streamlit
```

### Step 5: Check the setup

```bash
python check_setup.py
```

### Step 6: Set up the Kaggle API token

1. Log in to [kaggle.com](https://www.kaggle.com) → **Settings** → **API** → **Create New Token**.
2. A file named `kaggle.json` will download.
3. Place it in: `C:\Users\<your-username>\.kaggle\kaggle.json`

---

## ▶️ How to Run the Project

Always activate the virtual environment first (`venv\Scripts\activate`). Then run these commands **in order**:

| Step | Command | What it does | Approx. time |
|---|---|---|---|
| 1 | `python download_data.py` | Downloads the dataset | Depends on internet |
| 2 | `python src/data_loader.py` | Creates the 1600/400 split | A few seconds |
| 3 | `python src/train_rf.py` | Trains Random Forest | 1–3 minutes |
| 4 | `python src/train_cnn.py` | Trains MobileNetV2 | 10–30 minutes on CPU |
| 5 | `python src/evaluate.py` | Compares both models | A few seconds |
| 6 | `python -m streamlit run app.py` | Opens the web app | A few seconds |

The web app opens automatically in the browser at `http://localhost:8501`. Press `Ctrl + C` in the terminal to stop it.

---

## 📊 Results

All results below are on the **same 400-image test set** (393 benign, 7 malignant).

### Random Forest

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Benign (0) | 0.98 | 0.99 | 0.99 | 393 |
| Malignant (1) | 0.00 | 0.00 | 0.00 | 7 |
| **Accuracy** | | | **0.98** | 400 |
| Macro average | 0.49 | 0.50 | 0.49 | 400 |
| Weighted average | 0.97 | 0.98 | 0.97 | 400 |

- **Accuracy:** 97.75%
- **ROC-AUC:** 0.682

### MobileNetV2

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Benign (0) | 0.99 | 0.93 | 0.96 | 393 |
| Malignant (1) | 0.07 | 0.29 | 0.11 | 7 |
| **Accuracy** | | | **0.92** | 400 |
| Macro average | 0.53 | 0.61 | 0.53 | 400 |
| Weighted average | 0.97 | 0.92 | 0.94 | 400 |

- **Accuracy:** 91.75%
- **ROC-AUC:** 0.837
- **Final epoch:** training accuracy 96.69%, training AUC 0.998, validation AUC 0.835

### Confusion Matrices

| | RF: Predicted Benign | RF: Predicted Malignant | CNN: Predicted Benign | CNN: Predicted Malignant |
|---|---|---|---|---|
| **Actual Benign** | 391 | 2 | 365 | 28 |
| **Actual Malignant** | 7 | 0 | 5 | 2 |

### Model Comparison

| Measure | Random Forest | MobileNetV2 | Better |
|---|---|---|---|
| Accuracy | 97.75% | 91.75% | RF (but misleading) |
| Malignant recall | 0.00 (0 of 7) | 0.29 (2 of 7) | **MobileNetV2** |
| ROC-AUC | 0.682 | 0.837 | **MobileNetV2** |
| Macro F1-score | 0.49 | 0.53 | **MobileNetV2** |
| Input | 64×64 flattened pixels | 224×224 image | – |
| Understands image structure | No | Yes | **MobileNetV2** |

---

## 💡 Key Findings

1. **High accuracy can be misleading.** Random Forest got 97.75% accuracy but did **not detect a single malignant case**. Since 98% of the images are benign, a model that always says "benign" still gets very high accuracy.

2. **MobileNetV2 is more useful.** Its accuracy is lower, but it detected 2 of the 7 cancer cases and has a much higher ROC-AUC (0.837 vs 0.682), meaning it separates malignant and benign images better.

3. **Spatial information matters.** A CNN looks at nearby pixels together and can learn borders, colours and textures. Random Forest sees only a flat list of numbers and loses this information.

4. **Recall and AUC are more important than accuracy** in medical screening, because missing a cancer case (false negative) is more dangerous than a false alarm (false positive).

5. **Fair comparison.** Unlike the original report, both models were tested on exactly the same images, and the ROC-AUC values were calculated directly from the predictions.

### Evaluation Metrics Explained

| Metric | Simple meaning |
|---|---|
| **Accuracy** | Out of all images, how many were predicted correctly |
| **Precision** | Out of the images predicted as malignant, how many were really malignant |
| **Recall** | Out of all real malignant images, how many the model found |
| **F1-score** | Balance between precision and recall |
| **Confusion matrix** | Table showing correct and wrong predictions for each class |
| **ROC-AUC** | How well the model ranks malignant images above benign ones (0.5 = random guess, 1.0 = perfect) |

---

## ⚠️ Limitations

- Only **2,000 images** were used out of 33,126, because of memory limits.
- The test set has only **7 malignant images**, so recall is unstable: one more correct prediction changes recall by about 14%.
- The dataset is **highly imbalanced** (98% benign, 2% malignant).
- The split is random by image, not by patient, so images of the same patient may appear in both training and testing.
- MobileNetV2 shows **overfitting**: training AUC (0.998) is much higher than validation AUC (0.835).
- The Gaussian blur may remove some fine details that could be useful.
- The model was **not clinically validated** and must not be used for real diagnosis.

---

## 🚀 Future Work

- Use the **full dataset** or a much larger sample.
- Use a **patient-wise split** so the same patient never appears in both training and testing.
- Add **data augmentation** (flip, rotate, zoom) to reduce overfitting.
- Use a separate **validation set** and **early stopping**.
- **Fine-tune** the upper layers of MobileNetV2.
- Tune the **decision threshold** to catch more malignant cases.
- Test on an **external dataset** such as HAM10000.

---

## 📖 References

1. V. Rotemberg et al., "A patient-centric dataset of images and metadata for identifying melanomas using clinical context," *Scientific Data*, vol. 8, 2021.
2. International Skin Imaging Collaboration, "ISIC Challenge Datasets: 2020." https://challenge.isic-archive.com/data/
3. A. Esteva et al., "Dermatologist-level classification of skin cancer with deep neural networks," *Nature*, vol. 542, pp. 115–118, 2017.
4. H. A. Haenssle et al., "Man against machine: diagnostic performance of a deep learning convolutional neural network for dermoscopic melanoma recognition in comparison to 58 dermatologists," *Annals of Oncology*, vol. 29, no. 8, 2018.
5. T. J. Brinker et al., "Deep learning outperformed 136 of 157 dermatologists in a head-to-head dermoscopic melanoma image classification task," *European Journal of Cancer*, vol. 113, 2019.
6. P. Tschandl, C. Rosendahl and H. Kittler, "The HAM10000 dataset," *Scientific Data*, vol. 5, 2018.
7. M. Sandler et al., "MobileNetV2: Inverted residuals and linear bottlenecks," *CVPR*, 2018.
8. L. Breiman, "Random forests," *Machine Learning*, vol. 45, pp. 5–32, 2001.
9. H. He and E. A. Garcia, "Learning from imbalanced data," *IEEE TKDE*, vol. 21, no. 9, 2009.
10. Kaggle dataset: https://www.kaggle.com/datasets/nischaydnk/isic-2020-jpg-224x224-resized

---

*Developed by Fatima and Faiza Ashraf · Department of Computer Science, Bahria University, Islamabad · Supervised by Ms Afrah Naeem*