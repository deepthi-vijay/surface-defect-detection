# AI-Based Intelligent Image Processing and Analysis System

## Simplest way to run (Windows)

1. Extract this ZIP file to your Desktop.
2. Open the extracted `AI_Surface_Defect_Detection_Project` folder.
3. Double-click **`RUN_APP.bat`**.
4. Wait. On the first run it installs the required Python packages, downloads the NEU-CLS dataset, extracts image features, compares an SVM and Random Forest classifier, and saves the best model.
5. Streamlit opens the project website in your browser. Upload a steel-surface image and use the six tabs.

Do not close the black terminal window while using the website. Later launches reuse the downloaded dataset and trained model; they do not train again.

## Dataset selected

**NEU surface defect database (NEU-CLS)**, published by Northeastern University researchers. It contains 1,800 grayscale images (200 × 200 pixels), with 300 images in each of six hot-rolled steel defect categories:

- crazing
- inclusion
- patches
- pitted_surface
- rolled-in_scale
- scratches

Official dataset description and download page: https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm

For this project, the image-only NEU-CLS classification set is used. NEU-DET is the annotated object-detection version. This application performs image-level classification, not bounding-box object detection.

## What the app includes

1. Image input, RGB/grayscale conversion, CLAHE and histogram equalization, intensity histogram.
2. Mean, Gaussian, median, bilateral and sharpening filters.
3. 2-D Fourier transform, low-pass/high-pass frequency filtering and JPEG compression demonstration.
4. Otsu/adaptive/manual threshold segmentation, Sobel/Canny edges, erosion, dilation, opening and closing.
5. Feature extraction: intensity statistics, HSV colour histogram, GLCM texture, HOG shape/gradient descriptors and simple contour descriptors.
6. Machine-learning classification: compares SVM (RBF) and Random Forest using a stratified 80:20 train/test split, then saves the model with the higher macro-F1 score.

## Model training and evaluation

The app performs training automatically the first time it starts. The trained model is saved in `models/defect_classifier.joblib`. Evaluation files are saved in `results/`:

- `model_comparison.csv`
- `classification_report.csv`
- `confusion_matrix.csv`
- `extracted_features.csv`
- `image_index.csv`

The test split is held out from training. Report the measured results from these files; do not assume an accuracy value before training.

## Important scope

This is an academic demonstration for the six NEU hot-rolled steel defect categories. It is not a certified industrial inspection tool and should not be described as a universal detector for every material or defect type. The model predicts one category for the uploaded image; it does not draw a defect bounding box.

## Troubleshooting

- If Windows says Python is not found, install Python 3.11 or newer from https://www.python.org/downloads/ and tick **Add Python to PATH**, then double-click `RUN_APP.bat` again.
- First-time setup requires internet access to download the dataset and packages.
- If the dataset download is temporarily unavailable, close the app and run `RUN_APP.bat` again later. The app displays the setup log at the top of the page.
- Keep the terminal window open while Streamlit is running. Press `Ctrl+C` in that window to stop it.

## Dataset reference

K. Song and Y. Yan, “A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects,” *Applied Surface Science*, vol. 285, pp. 858–864, 2013.

Official NEU database page: https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm
