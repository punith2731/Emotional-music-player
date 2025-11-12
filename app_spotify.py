import cv2
import numpy as np
import onnxruntime as ort
import webbrowser
import time
import config as cfg

EMOTION_LABELS = ["neutral", "happy", "sad", "surprise", "anger", "disgust", "fear", "contempt"]

EMOTION_TO_BUCKET = {
    "happy": "happy",
    "sad": "sad",
    "anger": "energetic",
    "surprise": "energetic",
    "fear": "calm",
    "disgust": "energetic",
    "neutral": "calm",
    "contempt": "calm"
}

face_detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

session = ort.InferenceSession("emotion.onnx")
input_name = session.get_inputs()[0].name

ANALYZE_EVERY_SEC = 1.5
SMOOTH_WINDOW = 6

def majority(arr):
    vals, counts = np.unique(arr, return_counts=True)
    return vals[np.argmax(counts)]

def main():
    cap = cv2.VideoCapture(0)
    last = 0
    history = []
    current_playlist = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=4, minSize=(100, 100))

        if len(faces) > 0:
            (x, y, w, h) = faces[0]

            # ✅ draw face box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            face = gray_frame[y:y+h, x:x+w]

            face_resized = cv2.resize(face, (64, 64)).astype(np.float32)
            face_resized = (face_resized - 128) / 128
            face_input = face_resized[np.newaxis, np.newaxis, :, :]

            output = session.run(None, {input_name: face_input})[0]
            emotion = EMOTION_LABELS[np.argmax(output)]

            history.append(emotion)
            if len(history) > SMOOTH_WINDOW:
                history.pop(0)

            final_emotion = majority(history)
            emotion_bucket = EMOTION_TO_BUCKET[final_emotion]
            playlist = cfg.PLAYLISTS[emotion_bucket]

            cv2.putText(frame, f"Emotion: {final_emotion}", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)

            if playlist != current_playlist and time.time() - last > 2:
                current_playlist = playlist
                webbrowser.open(playlist)
                print(f"🎵 Switching to {emotion_bucket} playlist ({final_emotion} detected)")
                last = time.time()

        cv2.imshow("Emotion-Based YouTube Music Player (Press Q to Quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
