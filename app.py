import tkinter as tk
from tkinter import filedialog, Label
from PIL import Image, ImageTk
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# --- Configuration ---
MODEL_PATH = "brain_tumor_model.h5"
IMG_SIZE = 128
CLASS_NAMES = ['No Tumor', 'Tumor']

# --- Load Model ---
model = load_model(MODEL_PATH)

# --- Preprocess Image ---
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img
# --- Estimate Tumor Severity ---
def get_tumor_level(confidence):
    if confidence < 30:
        return "Low"
    elif 30 <= confidence < 60:
        return "Moderate"
    else:
        return "High"


# --- Prediction Function ---
def predict_image():
    file_path = filedialog.askopenfilename()
    if file_path:
        img = Image.open(file_path)
        img_resized = img.resize((200, 200))
        tk_img = ImageTk.PhotoImage(img_resized)
        image_label.configure(image=tk_img)
        image_label.image = tk_img

        processed_img = preprocess_image(file_path)
        prediction = model.predict(processed_img)
        class_index = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        if CLASS_NAMES[class_index] == "Tumor":
            level = get_tumor_level(confidence)
            result_text = f"⚠️ Tumor Detected\nConfidence: {confidence:.2f}%\nSeverity Level: {level}"
            result_label.config(fg="#ff4c4c")  # red
        else:
            result_text = f"✅ No Tumor Detected\nConfidence: {confidence:.2f}%"
            result_label.config(fg="#00ff99")  # green

        result_label.config(text=result_text)

# --- GUI Setup with Styling ---
root = tk.Tk()
root.title("Brain Tumor Detection")
root.geometry("460x550")
root.config(bg="#80bfca")  # dark background

# Header
header = Label(
    root, text="🧠 Brain Tumor Detector",
    font=("Helvetica", 18, "bold"),
    bg="#6060b7", fg="#f4f4f9"
)
header.pack(pady=20)

# Button
upload_btn = tk.Button(
    root, text="Upload MRI Image", command=predict_image,
    font=("Helvetica", 12, "bold"),
    bg="#dee1e8", fg="white",
    activebackground="#a6cc35",
    padx=15, pady=8, relief="ridge", bd=2
)
upload_btn.pack(pady=15)

# Image Area
image_label = Label(root, bg="#1e1e2f", bd=2, relief="groove")
image_label.pack(pady=10)

# Result Text
result_label = Label(
    root, text="", font=("Helvetica", 14, "bold"),
    bg="#b3d08f", wraplength=400, justify="center"
)
result_label.pack(pady=30)

root.mainloop()
