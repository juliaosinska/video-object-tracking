import cv2

# WŁASNE: opening removes small noise, closing fills small gaps
def clean_mask(mask, open_size=3, close_size=9):
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close)
    
    return cleaned

# WŁASNE: moving objects - centroid, bounding box and area
def detect_objects(mask, min_area=300):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    objects = []
    for contour in contours:
        area = cv2.contourArea(contour)

        if area >= min_area:
            x, y, w, h = cv2.boundingRect(contour)

            M = cv2.moments(contour)

            if M["m00"] == 0:
                continue
            
            centroid_x = int(M["m10"] / M["m00"])
            centroid_y = int(M["m01"] / M["m00"])

            objects.append({
                'centroid': (centroid_x, centroid_y),
                'bounding_box': (x, y, w, h),
                'area': area
            })
    
    return objects