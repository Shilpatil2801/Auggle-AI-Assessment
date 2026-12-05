import streamlit as st
import torch
import numpy as np
from pathlib import Path
import json
import sys
sys.path.insert(0, "src")

from dataset import RoboticArmDataset, collate_fn
from model import RoboticArmDetector, load_checkpoint
from torch.utils.data import DataLoader
import cv2
from PIL import Image

# Page config
st.set_page_config(
    page_title="Robotic Arm Detector",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("🤖 Robotic Arm Detection System")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page", ["Dashboard", "Live Demo", "Metrics"])

# ============================================================================
# PAGE 1: DASHBOARD
# ============================================================================
if page == "Dashboard":
    st.header("📊 Project Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Model Accuracy", "52.1%", delta="-3.9%", delta_color="off")
    
    with col2:
        st.metric("Detection Rate", "100%", delta="Good", delta_color="off")
    
    with col3:
        st.metric("Datasets Used", "2", delta="321 images", delta_color="off")
    
    with col4:
        st.metric("Training Epochs", "15", delta="2 sessions", delta_color="off")
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Training Progress")
        st.write("""
        **Session 1 (Dataset 1):**
        - Epochs: 5
        - Initial Loss: 1.6423
        - Final Loss: 1.3251 ✓
        
        **Session 2 (Dataset 2):**
        - Epochs: 10
        - Initial Loss: 1.6829
        - Final Loss: 1.3708 ✓
        - Overall Improvement: 18.55%
        """)
    
    with col2:
        st.subheader("🎯 Key Metrics")
        st.write("""
        **Model Performance:**
        - Precision: 0% (coordinate mismatch)
        - Recall: 100%
        - Mean IoU: 0% (coordinate system issue)
        - Mean Confidence: 0.4778
        
        **Test Set:**
        - Images: 23
        - Predictions: 115
        - Avg per image: 5.0
        """)

# ============================================================================
# PAGE 2: LIVE DEMO - UPLOAD AND PREDICT
# ============================================================================
elif page == "Live Demo":
    st.header("🎬 Live Prediction Demo")
    
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "bmp"])
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.3, 0.05)
    
    if uploaded_file is not None:
        try:
            # Load and display image
            image = Image.open(uploaded_file)
            
            # Convert to numpy array
            img_array = np.array(image)
            
            # Check if image is RGB or needs conversion
            if len(img_array.shape) == 2:  # Grayscale
                img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
            elif img_array.shape[2] == 4:  # RGBA
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
            
            # Resize to model input size (640x640)
            original_size = img_array.shape[:2]
            img_resized = cv2.resize(img_array, (640, 640), interpolation=cv2.INTER_LINEAR)
            
            # Normalize to [0, 1]
            img_normalized = img_resized.astype(np.float32) / 255.0
            
            # Convert to tensor and add batch dimension
            img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1).unsqueeze(0)
            
            # Load model
            try:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = RoboticArmDetector(num_anchors=5, input_channels=3, num_classes=1)
                checkpoint_path = Path("models/best_model.pth")
                
                if checkpoint_path.exists():
                    load_checkpoint(checkpoint_path, model, device=device)
                    model.to(device)
                    model.eval()
                    
                    # Run inference
                    with torch.no_grad():
                        img_tensor = img_tensor.to(device)
                        bbox_preds, class_scores = model(img_tensor)
                    
                    # Process predictions
                    batch_size = bbox_preds.shape[0]
                    detections = []
                    
                    for b in range(batch_size):
                        for idx in range(bbox_preds.shape[1]):
                            conf = class_scores[b, idx, 0].item()
                            
                            # Filter by confidence threshold
                            if conf >= confidence_threshold:
                                bbox = bbox_preds[b, idx].cpu().numpy()
                                detections.append({
                                    'confidence': conf,
                                    'bbox': bbox.tolist()
                                })
                    
                    # Sort by confidence and get only the best one
                    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
                    best_detection = detections[0] if detections else None
                    
                    # Draw ONLY the best bounding box on image
                    img_with_boxes = img_array.copy()
                    
                    if best_detection:
                        bbox = best_detection['bbox']  # [cx, cy, w, h] in normalized coords
                        conf = best_detection['confidence']
                        
                        # Convert from normalized to pixel coordinates
                        cx_norm, cy_norm, w_norm, h_norm = bbox
                        cx_px = int(cx_norm * original_size[1])
                        cy_px = int(cy_norm * original_size[0])
                        w_px = int(w_norm * original_size[1])
                        h_px = int(h_norm * original_size[0])
                        
                        # Calculate corner coordinates
                        x1 = max(0, int(cx_px - w_px / 2))
                        y1 = max(0, int(cy_px - h_px / 2))
                        x2 = min(original_size[1], int(cx_px + w_px / 2))
                        y2 = min(original_size[0], int(cy_px + h_px / 2))
                        
                        # Draw rectangle with blue color and thicker line
                        color = (0, 0, 255)  # Blue in BGR
                        thickness = 4  # Thicker box
                        cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), color, thickness)
                        
                        # Add label with confidence
                        label = f"Confidence: {conf:.4f}"
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        font_scale = 1.0
                        font_thickness = 2
                        text_size = cv2.getTextSize(label, font, font_scale, font_thickness)[0]
                        
                        # Add background to text for better visibility
                        cv2.rectangle(img_with_boxes, 
                                    (x1, y1 - text_size[1] - 10),
                                    (x1 + text_size[0] + 10, y1),
                                    color, -1)  # Filled rectangle
                        
                        cv2.putText(img_with_boxes, label, (x1 + 5, y1 - 5), 
                                  font, font_scale, (255, 255, 255), font_thickness)  # White text
                    
                    # Display prediction image
                    st.image(img_with_boxes, use_column_width=True, channels="BGR")
                    
                    # Show single confidence value
                    if best_detection:
                        st.write(f"### Confidence Score: {best_detection['confidence']:.4f}")
                    else:
                        st.write("### No detections found")
                        
                else:
                    st.error("❌ Model checkpoint not found at models/best_model.pth")
                    
            except Exception as e:
                st.error(f"❌ Error during inference: {str(e)}")
                
        except Exception as e:
            st.error(f"❌ Error processing image: {str(e)}")

# ============================================================================
# PAGE 3: METRICS
# ============================================================================
elif page == "Metrics":
    st.header("📊 Detailed Metrics")
    
    # Load metrics
    metrics_path = Path("outputs/accuracy_report.json")
    eval_path = Path("outputs/evaluation_report.json")
    
    if metrics_path.exists() and eval_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
        
        with open(eval_path) as f:
            eval_data = json.load(f)
        
        tab1, tab2, tab3 = st.tabs(["Training", "Evaluation", "Analysis"])
        
        with tab1:
            st.subheader("Training Metrics")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Epochs", metrics['training']['epochs'])
                st.metric("Initial Loss", f"{metrics['training']['initial_loss']:.4f}")
            
            with col2:
                st.metric("Final Loss", f"{metrics['training']['final_loss']:.4f}")
                st.metric("Best Val Loss", f"{metrics['training']['best_val_loss']:.4f}")
            
            with col3:
                st.metric("Loss Reduction", f"{metrics['training']['loss_reduction_percent']:.2f}%")
        
        with tab2:
            st.subheader("Test Set Evaluation")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Test Images", eval_data['test_metrics']['num_images'])
                st.metric("Avg Confidence", f"{eval_data['test_metrics']['avg_confidence']:.4f}")
            
            with col2:
                st.metric("Confidence Std", f"{eval_data['test_metrics']['std_confidence']:.4f}")
                st.metric("Recall", f"{eval_data['test_metrics']['recall']:.4f}")
            
            with col3:
                st.metric("Max Conf", f"{eval_data['test_metrics']['max_confidence']:.4f}")
        
        with tab3:
            st.subheader("Analysis")
            st.write(f"""
            **Accuracy:** {metrics['accuracy']['overall_accuracy_estimate']*100:.2f}%
            **Detection Rate:** {metrics['accuracy']['detection_rate']*100:.2f}%
            **High Confidence Ratio (≥0.75):** {metrics['confidence_metrics']['high_confidence_ratio']*100:.2f}%
            """)
    else:
        st.warning("Metrics files not found")
