import cv2

# bright colors in BGR order (OpenCV), readable on the dark asphalt
COLORS = [
    (255, 160, 60),  # Light blue
    (0, 255, 0),     # Green
    (80, 80, 255),   # Light red
    (255, 255, 0),   # Cyan
    (255, 0, 255),   # Magenta
    (0, 255, 255),   # Yellow
    (0, 165, 255),   # Orange
    (255, 150, 200), # Light violet
    (180, 255, 180), # Mint
    (200, 180, 255), # Pink
]

# WŁASNE: detected objects - bounding boxes and centroids
def draw_detections(frame, detections):
    image = frame.copy()

    for detection_index, detection in enumerate(detections):
        color = COLORS[detection_index % len(COLORS)]

        x, y, w, h = detection['bounding_box']
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        cv2.circle(image, detection['centroid'], 4, color, -1)

    return image

# WŁASNE: tracked objects - box, centroid, id and trajectory
def draw_tracks(frame, objects):
    image = frame.copy()

    for object_id, object_data in objects.items():
        if object_data['disappeared'] > 0:
            continue

        color = COLORS[object_id % len(COLORS)]
        x, y, w, h = object_data['bounding_box']
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        cv2.circle(image, object_data['centroid'], 4, color, -1)

        cv2.putText(image, f"ID {object_id}", (x, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        trail = object_data['trail']
        for start, end in zip(trail, trail[1:]):
            cv2.line(image, start, end, color, 2)

    return image