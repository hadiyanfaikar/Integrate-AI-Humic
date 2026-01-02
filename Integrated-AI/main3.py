import os
import sys
import json
import shutil
import warnings
import numpy as np
import joblib
import cv2
import torch
import uvicorn
import pandas as pd  # Tambahan untuk tabel
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from utils import (
    GradCAM, 
    extract_frequency_features, 
    preprocess_resnet,
    preprocess_densenet201_keras,
    preprocess_densenet121_pytorch,
    load_pytorch_densenet121,
    load_keras_model_feature_extractor
)

# Constants
PATH_MODEL_DN121 = 'model DL/model_densenet121_humic.pth'
PATH_MODEL_DN201 = 'model DL/DenseNet201_2.keras'
PATH_MODEL_RESNET = 'model DL/best_resnet50_medianfilter_fixed.keras'
PATH_ML_PIPELINE = 'model_lgbm_machinelearning.joblib'

OUTPUT_JSON_DIR = 'output_api'
OUTPUT_IMG_DIR = 'gambar_api'
OUTPUT_CSV_DIR = 'tabel_fitur_api' # Folder baru untuk CSV

CLASSES = ['Benign', 'Malignant', 'Normal'] 

models_dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[INFO] Loading Models...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dict['device'] = device
    
    models_dict['dn121'] = load_pytorch_densenet121(PATH_MODEL_DN121, device)
    models_dict['dn201'] = load_keras_model_feature_extractor(PATH_MODEL_DN201)
    models_dict['resnet'] = load_keras_model_feature_extractor(PATH_MODEL_RESNET)
    
    try:
        models_dict['ml_pipeline'] = joblib.load(PATH_ML_PIPELINE)
        print("[INFO] ML Pipeline loaded.")
    except Exception as e:
        print(f"[ERROR] Failed to load ML Pipeline: {e}")
        sys.exit(1)
    
    os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)
    os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
    os.makedirs(OUTPUT_CSV_DIR, exist_ok=True)
    yield
    models_dict.clear()

app = FastAPI(title="Integrated AI Inference API", lifespan=lifespan)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    temp_filename = f"temp_{file.filename}"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        img_path = temp_filename
        device = models_dict['device']
        model_dn121 = models_dict['dn121']
        model_dn201 = models_dict['dn201']
        model_resnet = models_dict['resnet']
        ml_pipeline = models_dict['ml_pipeline']

        # --- 1. Deep Features Extraction ---
        tensor_dn121, img_processed_dn121 = preprocess_densenet121_pytorch(img_path, device)
        with torch.no_grad():
            features_map = model_dn121.features(tensor_dn121)
            feat_dn121 = torch.nn.functional.adaptive_avg_pool2d(features_map, (1, 1))
            feat_dn121 = torch.flatten(feat_dn121, 1).cpu().numpy().flatten()
        
        feat_dn201 = model_dn201.predict(preprocess_densenet201_keras(img_path), verbose=0).flatten()
        feat_resnet = model_resnet.predict(preprocess_resnet(img_path), verbose=0).flatten()

        # --- 2. Grad-CAM & Frequency Features ---
        target_layer = model_dn121.features.denseblock4.denselayer16.conv2
        gradcam = GradCAM(model_dn121, target_layer)
        heatmap, _ = gradcam(tensor_dn121)
        
        img_bgr = cv2.imread(img_path)
        img_bgr_resized = cv2.resize(img_bgr, (224, 224))
        heatmap_resized = cv2.resize(heatmap, (img_bgr_resized.shape[1], img_bgr_resized.shape[0]))
        
        _, mask = cv2.threshold(np.uint8(255 * heatmap_resized), 127, 255, cv2.THRESH_BINARY)
        gray_image = cv2.cvtColor(img_bgr_resized, cv2.COLOR_BGR2GRAY)
        freq_feats_dict = extract_frequency_features(gray_image, mask)
        freq_feats = np.array([freq_feats_dict[k] for k in sorted(freq_feats_dict.keys())])

        # --- 3. PEMBUATAN TABEL (LOGIKA BARU) ---
        
        # Tabel Deep Features
        df_deep = pd.DataFrame({
            "Model": ["DenseNet121", "DenseNet201", "ResNet50"],
            "Feature_Count": [len(feat_dn121), len(feat_dn201), len(feat_resnet)],
            "First_5_Values": [feat_dn121[:5].tolist(), feat_dn201[:5].tolist(), feat_resnet[:5].tolist()]
        })
        df_deep.to_csv(os.path.join(OUTPUT_CSV_DIR, f"deep_features_{file.filename}.csv"), index=False)

        # Tabel Frequency (Radiomics dari GradCAM)
        df_freq = pd.DataFrame([freq_feats_dict])
        df_freq.to_csv(os.path.join(OUTPUT_CSV_DIR, f"radiomics_freq_{file.filename}.csv"), index=False)

        # --- 4. Fusion & ANOVA Selection ---
        fused_features = np.concatenate([freq_feats, feat_dn121, feat_dn201, feat_resnet])
        X_input = fused_features.reshape(1, -1)
        X_input = np.nan_to_num(X_input, nan=0.0)

        # Tambahkan nama kolom dummy untuk pelacakan ANOVA
        feature_names = [f"Freq_{i}" for i in range(len(freq_feats))] + \
                        [f"DN121_{i}" for i in range(len(feat_dn121))] + \
                        [f"DN201_{i}" for i in range(len(feat_dn201))] + \
                        [f"ResNet_{i}" for i in range(len(feat_resnet))]
        
        df_all_features = pd.DataFrame(X_input, columns=feature_names)

        if isinstance(ml_pipeline, dict):
            scaler = ml_pipeline.get('scaler')
            reducer = ml_pipeline.get('reducer')
            clf = ml_pipeline.get('classifier')
            
            if scaler: X_input = scaler.transform(X_input)
            
            # Tabel ANOVA 100
            if reducer and hasattr(reducer, 'get_support'):
                selected_indices = reducer.get_support(indices=True)
                df_anova = df_all_features.iloc[:, selected_indices]
                df_anova.to_csv(os.path.join(OUTPUT_CSV_DIR, f"anova_100_{file.filename}.csv"), index=False)
                X_input = reducer.transform(X_input)
            
            prediction = clf.predict(X_input)[0]
            proba = clf.predict_proba(X_input)[0]
        
        # --- 5. Return Result ---
        return {
            "prediction": int(prediction),
            "class": CLASSES[prediction],
            "confidence": float(np.max(proba)),
            "tables_saved": {
                "deep_features": f"deep_features_{file.filename}.csv",
                "radiomics": f"radiomics_freq_{file.filename}.csv",
                "anova_100": f"anova_100_{file.filename}.csv"
            }
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_filename): os.remove(temp_filename)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)