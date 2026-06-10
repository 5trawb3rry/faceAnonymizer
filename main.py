import cv2
import mediapipe as mp
import os
import argparse

def process_image(img, face_detection):
    H, W = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = face_detection.process(img_rgb)
    
    if results.detections:
        for detection in results.detections:
            location_data = detection.location_data
            bbox = location_data.relative_bounding_box
            
            x1 = int(bbox.xmin * W)
            y1 = int(bbox.ymin * H)
            w = int(bbox.width * W)
            h = int(bbox.height * H)
            
            x2 = x1 + w
            y2 = y1 + h
            
            # Ensure coordinates are within image bounds
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(W, x2)
            y2 = min(H, y2)
            
            img[y1:y1 + h, x1:x1 + w] = cv2.blur(img[y1:y1 + h, x1:x1 + w], (99,99))

    return img


args = argparse.ArgumentParser()
args.add_argument("--mode", default='video', choices=['image', 'video', 'webcam'])
args.add_argument("--imagePath", default='') # add image path here
args.add_argument("--videoPath", default='') # add video path here

args = args.parse_args()


output_dir = "./output"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)


mp_face_detection = mp.solutions.face_detection

with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
    if args.mode == 'image':
        img = cv2.imread(args.imagePath)
        H, W = img.shape[:2]
        img = process_image(img, face_detection)

        cv2.imwrite(os.path.join(output_dir, "output.png"), img)

    elif args.mode == 'webcam':
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        output_video = None
        if ret:
            output_video = cv2.VideoWriter("./output/output.mp4", cv2.VideoWriter_fourcc(*'mp4v'), 30, (frame.shape[1], frame.shape[0]))
            while ret:
                frame = process_image(frame, face_detection)
                cv2.imshow("Output", frame)
                output_video.write(frame)
                ret, frame = cap.read()
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        cap.release()
        if output_video is not None:
            output_video.release()
        cv2.destroyAllWindows()

    elif args.mode == 'video':
        cap = cv2.VideoCapture(args.videoPath)
        ret, frame = cap.read()
        output_video = None
        if ret:
            output_video = cv2.VideoWriter("./output/output.mp4", cv2.VideoWriter_fourcc(*'mp4v'), 30, (frame.shape[1], frame.shape[0]))
            while ret:
                frame = process_image(frame, face_detection)
                cv2.imshow("Output", frame)
                output_video.write(frame)
                ret, frame = cap.read()
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        cap.release()
        if output_video is not None:
            output_video.release()
        cv2.destroyAllWindows()