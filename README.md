# Experiment 12: Face Detection with Haar Cascades

### Name: Parani Bala M
### Reg.no: 212224230192

## Aim
To perform image segmentation, handwriting detection, and object detection using OpenCV techniques.

## Objectives
- To extract and display a Region of Interest (ROI) from an image.
- To detect handwriting regions using Canny edge detection and contours.
- To perform object detection and display object labels using MobileNet-SSD.

## Algorithm

1. Import the required Python libraries.
2. Load the input image using OpenCV.
3. Extract the required Region of Interest and create a mask.
4. Apply image segmentation using bitwise operations.
5. Convert the image into grayscale for handwriting detection.
6. Apply Gaussian Blur and Canny edge detection.
7. Find contours and draw bounding boxes around detected regions.
8. Load the MobileNet-SSD configuration and weights.
9. Generate an image blob and perform object detection.
10. Display the detected objects with their labels.

## Program

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('My_Image.png')  # Replace with your image path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

roi = image[100:420, 100:450]  # ROI coordinates (adjust as needed)

# Create a blank mask of the same size as the original image
mask = np.zeros_like(image)

# Place the ROI on the mask
mask[100:420, 100:450] = roi

segmented_roi = cv2.bitwise_and(image, mask)
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()

import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('your_image_1.jpg')  # Replace with your actual image file path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)  # Apply Gaussian blur (5x5 kernel)
edges = cv2.Canny(blurred_image, 50, 150)  # Detect edges using Canny (thresholds 50 and 150)

plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
result_image = image.copy()  # Create a copy of the original image to draw bounding boxes
for contour in contours:
    if cv2.contourArea(contour) > 50:  # Filter out small areas
        x, y, w, h = cv2.boundingRect(contour)  # Get the bounding box for the contour
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Draw the rectangle

plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')

import cv2
import numpy as np
import matplotlib.pyplot as plt

config_file = 'deploy.prototxt'  # Path to the config file
weights = 'mobilenet_iter_73000.caffemodel'  # Path to the weights file

net = cv2.dnn.readNetFromCaffe(config_file, weights)
class_labels = {0: 'background', 1: 'aeroplane', 2: 'bicycle', 3: 'bird', 4: 'boat',
                5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat', 9: 'chair', 10: 'cow', 11: 'diningtable',
                12: 'dog', 13: 'horse', 14: 'motorbike', 15: 'person', 16: 'pottedplant', 17: 'sheep',
                18: 'sofa', 19: 'train', 20: 'tvmonitor'}

image = cv2.imread('My_Image.png')  # Replace with your image path
(h, w) = image.shape[:2]

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)
net.setInput(blob)
detections = net.forward()

for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:  # Confidence threshold
        index = int(detections[0, 0, i, 1])  # Get class index
        label = class_labels[index]  # Get label name
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        cv2.rectangle(image_rgb, (startX, startY), (endX, endY), (0, 255, 0), 2)
        cv2.putText(image_rgb, label, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```

## Output:
<img width="1367" height="542" alt="image" src="https://github.com/user-attachments/assets/6716f75b-086d-45d0-bb21-d1cd10c57adb" />
<img width="1372" height="512" alt="image" src="https://github.com/user-attachments/assets/0eafedca-90d4-47fc-b367-a26275689aa0" />
<img width="1370" height="360" alt="image" src="https://github.com/user-attachments/assets/3fb52851-f520-4530-9ea0-73e312a42231" />
<img width="1371" height="363" alt="image" src="https://github.com/user-attachments/assets/3ca1213b-7968-45bf-9871-2068b0ce16aa" />
<img width="1370" height="362" alt="image" src="https://github.com/user-attachments/assets/1f1b6775-fb2a-4df9-8591-3de0c5eb1aa4" />
<img width="1367" height="517" alt="image" src="https://github.com/user-attachments/assets/a972ef01-e760-42fd-b0dd-6c2854d6b3c0" />

## Result
Image ROI segmentation, handwriting detection using Canny edge detection and contours, and object detection using MobileNet-SSD were implemented using OpenCV.
