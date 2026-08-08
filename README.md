# CODA — ASL Sign Language Recognition

CODA is a local-first AI prototype that recognizes American Sign Language (ASL) alphabet hand signs through a webcam and converts recognized signs into text.

**CODA v1** focuses on ASL alphabet/fingerspelling recognition rather than full continuous ASL translation.

## ✨ Features

- 📷 Real-time webcam input
- ✋ Hand detection using MediaPipe
- 🧠 Machine-learning-based sign classification
- 🔤 ASL alphabet recognition
- 📊 Prediction confidence display
- 🔄 Prediction smoothing for stable results
- 📝 Sentence building
- ⌫ Delete last character
- ␣ Add spaces
- 🗑️ Clear sentence
- 🔊 Text-to-speech
- 🌐 Flask web interface
- 💻 Local-first processing
- ☁️ No external cloud AI service required for the current prototype

## 🧠 How CODA Works

```text
Webcam
   ↓
OpenCV
   ↓
MediaPipe Hands
   ↓
Hand Landmarks
   ↓
Landmark Normalization
   ↓
Random Forest Classifier
   ↓
ASL Letter
   ↓
Prediction Smoothing
   ↓
Sentence Builder
   ↓
Text-to-Speech
```

### Hand Landmark Processing

CODA uses MediaPipe Hands to extract hand landmarks.

The landmarks are normalized relative to the wrist before being passed to the machine-learning model. This makes the model less dependent on the hand's position inside the camera frame.

## 🤖 Machine Learning Model

CODA v1 uses a **Random Forest Classifier** trained on extracted hand-landmark data.

Current model configuration:

```text
Algorithm: Random Forest
Estimators: 300
Train/Test split: 80/20
Random state: 42
```

### Model Accuracy

The final validation accuracy achieved during development was approximately:

**99.10%**

This is validation accuracy on the prepared dataset. It should not be interpreted as 99.10% accuracy under every real-world lighting condition, camera angle, hand position, or user.

## 🔤 ASL Alphabet

CODA v1 is designed for ASL alphabet/fingerspelling recognition.

The system recognizes individual alphabet signs and combines recognized signs into text.

For example:

```text
H → E → L → L → O
```

can become:

```text
HELLO
```

The generated text can then be spoken using the built-in text-to-speech function.

## 📝 Sentence Building

CODA provides controls for building sentences from recognized signs.

| Control | Function |
|---|---|
| SPACE | Adds a space |
| DELETE | Removes the last character |
| CLEAR | Clears the current sentence |
| SPEAK | Reads the sentence aloud |

Keyboard shortcuts:

```text
Space      → Add space
Backspace  → Delete
C          → Clear
```

## 🌐 Web Interface

CODA uses Flask to provide a local web interface containing:

- Live webcam feed
- Current prediction
- Confidence
- Current sentence
- Recognition controls
- Text-to-speech

## 📁 Project Structure

```text
CODA/
│
├── app.py
│
├── models/
│   └── coda_model.pkl
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── script.js
│
├── templates/
│   ├── index.html
│   └── recognition.html
│
├── vision/
│   ├── camera.py
│   ├── data_collector.py
│   ├── hand_detector.py
│   ├── predict.py
│   ├── smart_data_collector.py
│   ├── train_model.py
│   │
│   ├── processors/
│   │   └── extract_landmarks.py
│   │
│   └── utils/
│       ├── normalizer.py
│       └── sentence_builder.py
│
├── .gitignore
├── .gitattributes
└── README.md
```

> The training dataset and Python virtual environment are intentionally excluded from this repository.

## 💻 Requirements

CODA v1 was developed and tested on Windows.

Recommended:

- Windows 10/11
- Python 3.12+
- Webcam
- Modern web browser

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/ptlharsh17/CODA.git
cd CODA
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```cmd
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install flask opencv-python mediapipe joblib pandas scikit-learn numpy
```

## ▶️ Running CODA

Start the Flask application:

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000/
```

The recognition interface is available at:

```text
http://127.0.0.1:5000/recognition
```

Allow webcam access when prompted.

## 🔐 Privacy

CODA v1 is designed as a local-first prototype.

The current recognition pipeline does not require a cloud AI service or external AI API. The webcam feed is processed through the local application.

The training dataset is not included in the public repository.

## ⚠️ Current Limitations

### 1. Alphabet recognition only

CODA currently focuses on individual ASL alphabet signs. It is **not a complete ASL translation system**.

### 2. Fingerspelling

The current system converts:

```text
Sign → Letter → Text
```

rather than understanding complete ASL grammar.

### 3. Camera conditions

Recognition can be affected by:

- Poor lighting
- Extreme camera angles
- Hand position
- Occlusion
- Distance from the camera
- Unusual hand orientation

### 4. User handshape

The model expects the ASL handshapes represented in its training data. Using a different or incorrect handshape can result in an incorrect prediction.

### 5. Validation accuracy vs. real-world performance

The reported accuracy comes from the development dataset and should not be treated as universal real-world accuracy.

## 🛠️ Development

CODA was developed incrementally through these stages:

```text
Dataset
   ↓
Landmark Extraction
   ↓
Data Collection
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Live Prediction
   ↓
Prediction Smoothing
   ↓
Sentence Building
   ↓
Flask Interface
   ↓
Text-to-Speech
```

## 🚀 Future Development

Possible future versions may include:

- Continuous sign recognition
- ASL word recognition
- ASL phrase recognition
- Temporal/gesture recognition
- Better handling of different users
- Improved robustness to lighting and camera angle
- Browser-based AI inference
- Android application
- Windows application
- Improved offline/local AI capabilities
- More advanced sentence understanding

## 📌 Version

**CODA v1.0**

Current focus:

> Real-time ASL alphabet recognition and text generation.

## 📜 License

License information will be added in a future release.

## 👤 Project

CODA is an experimental AI/computer-vision project developed as a learning and research prototype.

The project explores how computer vision and machine learning can be used to make sign-language communication more accessible.
