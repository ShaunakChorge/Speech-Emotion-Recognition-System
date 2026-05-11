# Speech Emotion Recognition System

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Accuracy](https://img.shields.io/badge/Accuracy-97.25%25-success.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📌 Project Overview
The **Speech Emotion Recognition System** is a Deep Learning-based project designed to identify and classify human emotions from speech signals. Utilizing a Convolutional Neural Network (CNN), the model processes audio recordings and detects emotions with an impressive **97.25% accuracy**. It also supports **real-time emotion detection** using a microphone.

The model classifies speech into 8 distinct emotions:
1. **Neutral** 😐
2. **Calm** 😌
3. **Happy** 😄
4. **Sad** 😢
5. **Angry** 😡
6. **Fear** 😨
7. **Disgust** 🤢
8. **Surprise** 😲

---

## 🚀 Key Features
- **Real-Time Detection:** Live emotion recognition through the system's microphone.
- **Audio Feature Extraction:** Computes MFCC (Mel-frequency cepstral coefficients), ZCR (Zero Crossing Rate), and RMSE (Root Mean Square Energy) using `librosa`.
- **Pre-trained CNN Model:** Uses serialized JSON architecture (`CNN_model.json`) and H5 weights (`CNN_model.weights.h5`).
- **Data Scaling & Encoding:** Custom robust scaler and label encoders (`scaler2.pickle`, `encoder2.pickle`) for accurate predictions.

---

## 🗂️ Datasets Used
The model was trained and evaluated on three widely recognized emotional speech datasets:
1. **[RAVDESS](https://zenodo.org/record/1188976)** (Ryerson Audio-Visual Database of Emotional Speech and Song)
2. **[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D)** (Crowd-sourced Emotional Multimodal Actors Dataset)
3. **[TESS](https://tspace.library.utoronto.ca/handle/1807/24487)** (Toronto emotional speech set data)

---

## 🛠️ Requirements & Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/ShaunakChorge/Speech-Emotion-Recognition-System.git
   cd Speech-Emotion-Recognition-System
   ```

2. Install the required dependencies. It is recommended to use a virtual environment:
   ```bash
   pip install numpy librosa tensorflow sounddevice
   ```
   *(Note: Ensure you have Keras and Scikit-learn installed as well)*

---

## 💻 Usage

### 1. File Prediction
You can test the model on any `.wav` file by providing its path to the prediction function:
```python
# Assuming the setup code in speech.ipynb is executed
prediction("path/to/your/audio/file.wav")
```

### 2. Real-Time Emotion Detection
To start the real-time emotion recognition using your microphone, simply run the corresponding cell in `speech.ipynb` or execute the live detection script:
```python
# Starts listening from microphone
live_emotion_recognition()
```

---

## 📁 Repository Structure
- `speech.ipynb` - Main Jupyter Notebook containing the inference code and real-time detection script.
- `speech-emotion-recognition-97-25-accuracy-final (1).ipynb` - Notebook detailing model training and evaluation (97.25% accuracy).
- `CNN_model.json` - CNN model architecture.
- `CNN_model.weights.h5` - Saved weights for the CNN model.
- `best_model1_weights.keras` / `trained_model.h5` - Additional trained model files.
- `scaler2.pickle` & `encoder2.pickle` - Preprocessing objects.

---

## 🤝 Contributing
Contributions are welcome! If you'd like to improve the model accuracy, optimize feature extraction, or create a GUI/Web interface, feel free to fork the repository and submit a pull request.

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).
