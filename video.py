import cv2
import os

# video file in the data folder, next to this file
VIDEO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "crossing.mp4")

# WŁASNE: loading the video
def load_video(path):
    video = cv2.VideoCapture(path)

    if not video.isOpened():
        print("Error: Could not open video file.")
        return None
    else:
        print("Video file opened successfully")
        return video

# WŁASNE: retriving video information
def get_video_info(video):
    fps = video.get(cv2.CAP_PROP_FPS)

    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    return fps, total_frames, width, height

# WŁASNE: helper to display a video frame
def display_video_frame(video):
    successfully_captured, frame = video.read()
 
    if successfully_captured:
        frame = resize_frame(frame)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        cv2.imshow("First Frame", frame)
        cv2.imshow("First Frame (Grayscale)", gray_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Error: Could not read the frame.")

# WŁASNE: helper to resize a video frame
def resize_frame(frame, width=960):
    if frame.shape[1] <= width:
        return frame
    
    scale = width / frame.shape[1]
    height = int(frame.shape[0] * scale)

    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)