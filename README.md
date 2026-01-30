# Real-Time Face Mask Detection (C++ & TensorFlow Lite)

A high-performance C++ application that detects face masks in real-time using OpenCV and a custom TensorFlow Lite model (MobileNetV2).

## 🚀 Features
- **Real-time Inference:** Runs at high FPS on CPU using TFLite XNNPACK/Ruy delegates.
- **Custom Model:** Trained on a dataset of 3,000+ images (Mask vs. No Mask).
- **C++ Native:** No Python runtime required for inference; pure C++ implementation.
- **Computer Vision:** Uses OpenCV for face detection (Haar Cascades) and image preprocessing.

## 🛠️ Tech Stack
- **Language:** C++17
- **Inference Engine:** TensorFlow Lite (Built from source)
- **Vision Library:** OpenCV 4.x
- **Build System:** CMake

## 📦 Dependencies
To build this project, you need the following libraries linked:
- TensorFlow Lite (libtensorflow-lite.a)
- FlatBuffers
- Abseil C++ (absl)
- Ruy (Matrix Multiplication Library)
- XNNPACK / PthreadPool / CPUInfo
- OpenCV (libopencv_core, libopencv_highgui, etc.)

## ⚙️ Build Instructions

### 1. Prerequisites
Ensure you have CMake, GCC/G++, and OpenCV installed:
```bash
sudo apt-get install cmake g++ libopencv-dev
```

### 2. Build the Project
```bash
mkdir build && cd build
cmake ..
make
```

### 3. Run the Application
```bash
./FaceMaskApp
```
*Ensure your webcam is connected.*

## 📂 Project Structure
```
├── src/
│   ├── main.cpp              # Entry point & OpenCV loop
│   ├── InferenceEngine.cpp   # TFLite Interpreter wrapper
│   └── Utils.cpp             # Image preprocessing
├── include/                  # Header files
├── assets/                   # TFLite model & Haar Cascade XML
├── CMakeLists.txt            # Build configuration
└── README.md
```

## 🧠 Model Details
- **Architecture:** MobileNetV2 (Quantized/Float32)
- **Input Size:** 224x224x3
- **Output:** Binary Classification (Mask / No Mask)

## 🤝 Acknowledgements
- TensorFlow Team for TFLite
- OpenCV Community
