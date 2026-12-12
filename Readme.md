# PlantHealth AI – Plant Disease Detection

## 1. Project Overview
PlantHealth AI is an image classification project that identifies plant diseases from leaf images using deep learning.

## 2. Dataset
- Dataset: PlantVillage
- Total images: 54,305
- Number of classes: 38
- Image type: RGB leaf images

## 3. Technologies Used
- Python
- TensorFlow and Keras
- NumPy
- Matplotlib
- Streamlit
- Pillow
- Scikit-learn

## 4. Models Developed
Two models were developed and evaluated:

- Custom Convolutional Neural Network (CNN)
- MobileNetV2 using Transfer Learning

## 5. Model Performance

| Model | Accuracy |
|---|---:|
| Custom CNN | 90.50% |
| MobileNetV2 | 97.38% |

MobileNetV2 achieved better performance on the held-out evaluation dataset.

## 6. Application Features
- Upload a plant leaf image
- Predict the plant disease
- Display top 3 predictions
- Show confidence scores
- Provide disease descriptions
- Display prevention tips

## 7. Project Structure
- dataset – PlantVillage images
- models – Trained model files
- notebooks – Model development and evaluation
- script – Python application and utility scripts
- outputs – Evaluation reports, graphs and results

## 8. Conclusion
The project demonstrates how deep learning and transfer learning can be used for plant disease classification. MobileNetV2 achieved 97.38% accuracy and performed better than the Custom CNN.

**Note:** Results are based on the PlantVillage evaluation dataset. Performance on real-world field images may differ.