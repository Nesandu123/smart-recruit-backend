# =========================
# Import required libraries
# =========================
import tensorflow as tf                 # Deep learning framework
import cv2                              # OpenCV for video and face detection
import numpy as np                      # Numerical operations
from tensorflow.keras.applications.mobilenet import preprocess_input
from time import time                   # To control frame capture timing


# =========================
# Load trained attention model
# =========================
# This model classifies whether a face is "attention" or "not_attention"
loaded_model = tf.keras.models.load_model("save_model/")


# =========================
# Function: Predict attention state
# =========================
def predict_attention(img):
    """
    Takes a face image as input and returns attention prediction.
    """

    # Mapping model output index to readable labels
    label_mapping = {
        0: "attention",
        1: "not_attention"
    }

    # Convert image to float32 numpy array
    img_array = np.array(img, dtype=np.float32)

    # Add batch dimension (required by Keras models)
    img_array = np.expand_dims(img_array, axis=0)

    # Preprocess image as required by MobileNet
    preprocessed_img = preprocess_input(img_array)

    # Make prediction using trained model
    predictions = loaded_model.predict(preprocessed_img, verbose=0)

    # Get index of highest probability class
    output = np.argmax(predictions, axis=-1)

    # Convert index to label
    output_categories = [label_mapping[label] for label in output]

    return output_categories


# =========================
# Load face detection model (OpenCV DNN)
# =========================
# Pre-trained Caffe model for face detection
face_net = cv2.dnn.readNetFromCaffe(
    'deploy.prototxt',
    'res10_300x300_ssd_iter_140000.caffemodel'
)


# =========================
# Initialize video capture
# =========================
cap = cv2.VideoCapture(0)   # 0 = default webcam

start_time = time()         # Start time for frame capture
capture_interval = 0        # Capture every frame (can increase to reduce FPS)


# =========================
# Main video processing loop
# =========================
while cap.isOpened():

    # Capture frame based on time interval
    if time() - start_time >= capture_interval:
        start_time = time()

        # Read frame from webcam
        ret, frame = cap.read()

        if not ret or frame is None:
            print("Error: Failed to capture frame.")
            break

        try:
            # Get frame dimensions
            height, width = frame.shape[:2]

            # Convert frame to blob for face detection
            blob = cv2.dnn.blobFromImage(
                frame,
                scalefactor=1.0,
                size=(300, 300),
                mean=(104.0, 177.0, 123.0),
                swapRB=False,
                crop=False
            )

            # Pass blob to face detection network
            face_net.setInput(blob)
            detections = face_net.forward()

            # Loop through detected faces
            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]

                # Consider only strong detections
                if confidence > 0.5:

                    # Get bounding box coordinates
                    box = detections[0, 0, i, 3:7] * np.array(
                        [width, height, width, height]
                    )
                    (x1, y1, x2, y2) = box.astype("int")

                    # Crop face region
                    only_face = frame[y1:y2, x1:x2]

                    # Resize face to model input size
                    resized = cv2.resize(
                        only_face,
                        (224, 224),
                        interpolation=cv2.INTER_AREA
                    )

                    # Predict attention state
                    result = predict_attention(resized)

                    # Draw bounding box and label
                    cv2.rectangle(frame, (x1, y1), (x2, y2),
                                  (255, 0, 0), 2)

                    cv2.putText(
                        frame,
                        result[0],
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA
                    )

        except Exception as e:
            print("Error occurred:", e)

        # Display output window
        cv2.imshow("Attention Detector", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# =========================
# Release resources
# =========================
cap.release()
cv2.destroyAllWindows()
