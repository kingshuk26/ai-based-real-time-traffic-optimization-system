import cv2
import numpy as np

video_path = "Road_traffic_video_for_object_recognition.mp4"

cap = cv2.VideoCapture(video_path)

bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=500, varThreshold=50, detectShadows=True
)

vehicle_count = 0
line_position = 400
min_width = 40
min_height = 40

def center(x, y, w, h):
    return x + w // 2, y + h // 2

detected = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 5)

    fg_mask = bg_subtractor.apply(blur)
    _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    cv2.line(frame, (0, line_position), (frame.shape[1], line_position), (255, 0, 0), 2)

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w >= min_width and h >= min_height:
            cx, cy = center(x, y, w, h)
            detected.append((cx, cy))

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

    for (cx, cy) in detected:
        if cy > line_position:
            vehicle_count += 1
            detected.remove((cx, cy))

    cv2.putText(
        frame,
        f"Vehicle Count: {vehicle_count}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2,
    )

    cv2.imshow("Vehicle Detection and Counting", frame)

    if cv2.waitKey(30) == 27:
        break

cap.release()
cv2.destroyAllWindows()
