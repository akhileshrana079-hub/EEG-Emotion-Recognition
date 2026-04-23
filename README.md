# EEG-Based Emotion Recognition using CNN

## 📌 Project Overview

This project focuses on recognizing human emotions using EEG (Electroencephalogram) brain signals.
EEG signals from 62 electrodes are converted into a 9×9 spatial grid and used as input to a Convolutional Neural Network (CNN) for emotion classification.

---

## 🧠 Idea

EEG data is not naturally in image format.
To use CNN, we:

* Map EEG channels to a 9×9 grid (like an image)
* Preserve spatial relationships between brain regions
* Feed this grid into a CNN model

---

## ⚙️ Workflow

1. Load EEG data from dataset
2. Extract Differential Entropy (DE) features
3. Convert 62 channels → 9×9 grid
4. Create input tensor (time, bands, 9, 9)
5. Train CNN model
6. Predict emotion labels

---

## 📊 Data Shape

* Input: `(18, 5, 9, 9)`

  * 18 → time steps
  * 5 → frequency bands
  * 9×9 → spatial grid

---

## 🧩 Model Architecture

* Conv2D (5 → 16)
* Conv2D (16 → 32)
* Fully Connected Layer
* Output Layer (Emotion Classes)

---

## 📉 Training

* Loss decreases over epochs
* Model learns patterns from EEG signals

Example:

```
Epoch 1 → Loss: 1.83
Epoch 5 → Loss: 0.005
Epoch 10 → Loss: 0.000
```

---

## 🎯 Results

* Predictions match actual labels
* Model successfully learns emotion patterns (on sample data)

---

## ⚠️ Limitations

* Trained on a single trial (not full dataset)
* No train-test split
* Model may overfit
* Accuracy not generalized

---

## 🚀 Future Improvements

* Train on full dataset
* Add train/test split
* Improve CNN architecture
* Add accuracy and evaluation metrics
* Combine EEG + Eye-tracking data

---

## 💻 Technologies Used

* Python
* NumPy
* PyTorch
* VS Code

---

## 🎤 Conclusion

This project demonstrates how EEG brain signals can be converted into image-like representations and used with CNN for emotion recognition.

---

