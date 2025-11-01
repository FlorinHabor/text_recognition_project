import cv2
from doctr.io import DocumentFile
from doctr.models import ocr_predictor

img = cv2.imread("image.png")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Optional: threshold for better contrast (depends on image)
# _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

cv2.imwrite("processed_image.jpg", gray)

doc_img = DocumentFile.from_images("processed_image.jpg")
#doc_img = DocumentFile.from_images("image.png");

model =  ocr_predictor(pretrained=True);

result = model(doc_img);

results_info = result.export();

min_confidence = 0.8
high_conf_words = []
for page in results_info['pages']:
    for block in page['blocks']:
        for line in block['lines']:
            high_conf_words = [
                w['value'] for w in line['words'] if w['confidence'] >= min_confidence
            ]
            if high_conf_words:
                print(" ".join(high_conf_words))
