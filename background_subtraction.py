import cv2

from video import VIDEO_PATH, get_video_info, load_video, resize_frame

# WŁASNE: MOG2 background subtraction
def background_subtraction(video):
    model = create_background_model(var_threshold=40, detect_shadows=True)

    while True:
        _, frame = video.read()
        if frame is None:
            break

        frame = resize_frame(frame)

        mask = get_motion_mask(model, frame)

        cv2.imshow('Oryginal', frame)
        cv2.imshow('Maska MOG2', mask)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

# WŁASNE: MOG2 background model
def create_background_model(var_threshold=40, detect_shadows=True):
    return cv2.createBackgroundSubtractorMOG2(detectShadows=detect_shadows, varThreshold=var_threshold)

# WŁASNE: binary mask of the moving pixels
def get_motion_mask(model, frame):
    mask = model.apply(frame)
    _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

    return mask
