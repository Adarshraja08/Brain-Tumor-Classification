# Brain Tumor Classification using Deep Learning

This project implements a Convolutional Neural Network (CNN) to classify brain MRI images into **Tumor** and **No Tumor** categories.
The model is built using **TensorFlow/Keras** and performs image preprocessing, training, and prediction.

---

## Project Overview

Early detection of brain tumors from MRI scans is critical for medical diagnosis.
This project uses a deep learning–based image classification approach to automatically detect the presence of a tumor.

The system:

* Reads MRI images
* Preprocesses and resizes them
* Trains a CNN model
* Predicts tumor presence for new images

---

## Technologies Used

* Python
* TensorFlow / Keras
* OpenCV (cv2)
* NumPy
* PIL (Python Imaging Library)
* Scikit-learn
* VS Code

---

## Project Structure

```
Brain-Tumor-Classification
│
├── mainTrain.py                     # Training script
├── mainTest.py                      # Prediction script
├── pred/                            # Images for testing/prediction
├── DATASETS/                        # Training dataset
│   ├── yes/                         # Tumor images
│   └── no/                          # No-tumor images
├── BrainTumor10Epochs.h5            # Trained model (binary)
├── BrainTumor10EpochsCategorical.h5 # Trained model (categorical)
├── README.md
├── .gitignore
```

---

## Dataset

The dataset contains two classes:

* **yes** → Brain tumor images
* **no** → Normal brain images

Directory format:

```
DATASETS/
   yes/
   no/
```

*Note: Dataset is not included in this repository due to size limitations.*

---

## Image Preprocessing

* Images resized to **64 × 64**
* Converted into NumPy arrays
* Normalized for training
* Labels encoded for classification

---

## Model Architecture

The CNN includes:

* Convolutional layers
* MaxPooling layers
* Activation functions (ReLU)
* Dropout for regularization
* Fully connected (Dense) layers
* Output layer for classification

---

## How to Run the Project

### 1. Install Dependencies

```
pip install tensorflow opencv-python numpy pillow scikit-learn
```

---

### 2. Train the Model

```
python mainTrain.py
```

This will:

* Load images from `DATASETS/`
* Train the CNN
* Save the model as `.h5`

---

### 3. Test / Predict

Place test images inside the `pred/` folder.

Then run:

```
python mainTest.py
```

The script will:

* Load the trained model
* Predict whether the image has a tumor or not

---

## Output

The prediction result will display:

* **Tumor**
  or
* **No Tumor**

---

## GitHub Notes

The following files/folders are excluded using `.gitignore`:

* DATASETS (large)
* `.h5` model files
* `.vscode`
* `__pycache__`

---

## Future Improvements

* Increase dataset size for better accuracy
* Add data augmentation
* Implement multi-class tumor classification
* Build a web interface using Flask or Streamlit
* Deploy the model for real-time prediction

---

## Author

Adarsh Raja
M.Tech (Information Security) | GATE CSE Aspirant

---

## License

This project is for educational and research purposes.
