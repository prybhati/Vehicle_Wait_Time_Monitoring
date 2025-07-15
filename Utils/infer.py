import cv2, time
import numpy as np
from openvino.runtime import Core

class OpenVINOYOLO:
    def __init__(self, model_path, conf_th=0.3, iou_th=0.5):
        """
        Initialize OpenVINO YOLO model.
        :param model_path: Path to OpenVINO IR model (.xml, .bin)
        :param conf_th: Confidence threshold
        :param iou_th: IoU threshold for NMS
        """
        self.conf_th = conf_th
        self.iou_th = iou_th

        # Load OpenVINO Model
        self.ie = Core()
        self.net = self.ie.read_model(model_path + ".xml")
        self.exec_net = self.ie.compile_model(self.net, "CPU")  
        self.input_blob = next(iter(self.net.inputs))
        self.input_shape = self.input_blob.get_shape()
        print("shape : ",self.input_shape)

    def preprocess(self, img):
        """
        Preprocess input image for OpenVINO.
        :param img: Input image (BGR)
        :return: Preprocessed tensor
        """
        img_resized = cv2.resize(img, (self.input_shape[2], self.input_shape[3]), cv2.INTER_AREA)
        img_transposed = np.transpose(img_resized, (2, 0, 1)).astype(np.float32) / 255.0
        return np.expand_dims(img_transposed, axis=0)  

    def postprocess_v1(self, outputs, img_shape, orig_shape):
        """
        Postprocess the outputs for YOLOv4 Darknet model.
        :param outputs: YOLO predictions
        :param img_shape: Processed image shape
        :param orig_shape: Original image shape
        :return: Final detections
        """
        print(outputs[0])
        preds = np.squeeze(outputs)
        boxes, confidences, class_ids = [], [], []

        for pred in preds:
            box = pred[:4]
            score = pred[4]
            class_id = np.argmax(pred[5:])
            class_score = pred[5:][class_id]

            print(f"Score: {score}, Class ID: {class_id}, Class Score: {class_score}, Combined: {score * class_score}")

            if score * class_score > self.conf_th:
                print("yes")
                break
                x, y, w, h = box
                x1, y1 = int(x - w / 2), int(y - h / 2)
                x2, y2 = int(x1 + w), int(y1 + h)
                boxes.append([x1, y1, x2, y2])
                confidences.append(float(score * class_score))
                class_ids.append(class_id)
        print(boxes)
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_th, self.iou_th)
        final_detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                final_detections.append([*boxes[i], confidences[i], class_ids[i]])

        return np.array(final_detections)

    def postprocess(self, outputs, img_shape, orig_shape):
        """
        Apply NMS & scale bounding boxes.
        :param outputs: YOLO predictions
        :param img_shape: Processed image shape
        :param orig_shape: Original image shape
        :return: Final detections
        """
        preds = np.squeeze(outputs).T  # Transpose the output

        # Extract boxes & scores
        boxes = preds[:, :4]  # xc, yc, w, h
        scores = np.max(preds[:, 4:], axis=1)
        class_ids = np.argmax(preds[:, 4:], axis=1)
        
        # Confidence filter
        mask = scores > self.conf_th
        boxes, scores, class_ids = boxes[mask], scores[mask], class_ids[mask]

        if len(boxes) == 0:
            return np.array([])

        # Convert (xc, yc, w, h) → (x1, y1, x2, y2)
        boxes[:, 0] = boxes[:, 0] - (boxes[:, 2] / 2)  # x1 = xc - w/2
        boxes[:, 1] = boxes[:, 1] - (boxes[:, 3] / 2)  # y1 = yc - h/2
        boxes[:, 2] = boxes[:, 0] + boxes[:, 2]     # x2 = x1 + w
        boxes[:, 3] = boxes[:, 1] + boxes[:, 3]     # y2 = y1 + h

        # Scale boxes to original image size
        scale_x = orig_shape[1] / img_shape[1]
        scale_y = orig_shape[0] / img_shape[0]
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y

        # Apply OpenCV NMS
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.conf_th, self.iou_th)
        #print(indices)
        
        if len(indices) > 0:
            #print("yes")
            final_detections = []
            for i in indices:
                final_detections.append([*boxes[i], scores[i], class_ids[i]])
            #print(final_detections)
            return np.array(final_detections)
        
        return np.array([])

    def detect(self, img):
        """
        Run inference on an image.
        :param img: Input image
        :return: List of detected objects
        """
        img_input = self.preprocess(img)
        output_blob = self.exec_net.output(0)  
        results = self.exec_net([img_input])[output_blob]
        #print(results.shape)

        return self.postprocess(results, img_input.shape[2:], img.shape[:2])

if __name__ == "__main__":
    detector = OpenVINOYOLO("yolo11s_int8_openvino_model_320/yolo11s")

    cap = cv2.VideoCapture("video1.mp4")
    fps_start_time = time.time()
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        detections = detector.detect(frame)
        for box in detections:
            #if box[-1]:
            x1, y1, x2, y2, conf, cls = box
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 4)
            cv2.putText(frame, f"ID {int(cls)} ({conf:.2f})", (int(x1), int(y1) - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            #print("yes")
        
        # Calculate FPS
        elapsed_time = time.time() - fps_start_time
        fps = frame_count / elapsed_time
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 10)
        
        cv2.imshow("OpenVINO YOLOv8", cv2.resize(frame, (1280, 720)))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()