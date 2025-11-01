import cv2
import numpy as np
from doctr.io import DocumentFile
from doctr.models import ocr_predictor

def preprocess_image(path = "image.png"):
    img = cv2.imread(path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    gray = cv2.fastNlMeansDenoising(gray, None, h=10)

    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    #_, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    #return thresh

    return enhanced

processed = preprocess_image("image.png")
cv2.imwrite("processed_image.jpg", processed)

doc_img = DocumentFile.from_images("processed_image.jpg")
#doc_img = DocumentFile.from_images("image.png");

model =  ocr_predictor(pretrained=True);

result = model(doc_img);

results_info = result.export();

min_confidence = 0.1
high_conf_words = []
for page in results_info['pages']:
    for block in page['blocks']:
        for line in block['lines']:
            high_conf_words = [
                w['value'] for w in line['words'] if w['confidence'] >= min_confidence
            ]
            if high_conf_words:
                print(" ".join(high_conf_words))
