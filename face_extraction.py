import cv2
import os


# Configuration for the Caffe-based Face Detection Model
PROTOTXT = "deploy.prototxt"
MODEL = "res10_300x300_ssd_iter_140000.caffemodel"

# Initialize the DNN network
net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)

def face_detector(image_path, new_img_path, conf_thresh=0.5, pad=20):
    """Detects the most prominent face in an image, crops it to a square, and saves it."""
    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not read the image {image_path}")
            return None

        # Prepare the image for the neural network (blob)
        h, w = img.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(img, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0),
        )
        net.setInput(blob)
        detections = net.forward()

        if detections.shape[2] == 0:
            print(f"No face detected in the image: {image_path}")
            return None

        # Find the detection with the highest confidence score
        best = None
        best_conf = 0.0
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf > best_conf:
                best_conf = conf
                best = detections[0, 0, i, 3:7]

        if best_conf < conf_thresh:
            print(f"No face above threshold in: {image_path}")
            return None

        # Calculate bounding box coordinates
        x1 = int(best[0] * w)
        y1 = int(best[1] * h)
        x2 = int(best[2] * w)
        y2 = int(best[3] * h)

        # Logic to create a square crop around the face center
        bw = x2 - x1
        bh = y2 - y1
        side = max(bw, bh) // 2

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Apply padding and ensure coordinates are within image boundaries
        x1 = max(0, cx - side - pad)
        y1 = max(0, cy - side - pad)
        x2 = min(w, cx + side + pad)
        y2 = min(h, cy + side + pad)

        only_face = img[y1:y2, x1:x2]

        # Save the processed face image
        os.makedirs(new_img_path, exist_ok=True)
        image_name = os.path.basename(image_path)
        output_path = os.path.join(new_img_path, image_name)
        cv2.imwrite(output_path, only_face)
        print(f"Saved cropped face to: {output_path}")
        return only_face

    except Exception as e:
        print(f"Error occurred while processing {image_path}: {e}")
        return None


def get_image_names(folder_path):
    """Retrieves all image file paths from a specified directory."""
    try:
        return [
            os.path.join(folder_path, file)
            for file in os.listdir(folder_path)
            if file.lower().endswith((".jpg", ".jpeg", ".png", ".gif"))
        ]
    except Exception as e:
        print(f"Error accessing folder {folder_path}: {e}")
        return []


def main():
    """CLI interface to process a folder of images for face extraction."""
    input_folder_path = input("Enter the folder path where the images are: ").strip()
    output_folder_path = input("Enter the folder path where you want to save the new images: ").strip()

    if not os.path.isdir(input_folder_path):
        print(f"Error: The input folder does not exist: {input_folder_path}")
        return

    if not output_folder_path:
        print("Error: Output folder path cannot be empty.")
        return

    image_list = get_image_names(input_folder_path)
    if not image_list:
        print("No valid images to process.")
        return

    # Process each image found in the input directory
    for image_path in image_list:
        face_detector(image_path, output_folder_path)


if __name__ == "__main__":
    main()
