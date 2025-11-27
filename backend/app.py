from flask import Flask, render_template, Response, send_from_directory
import cv2
import sys
import os

# Add current directory to path to find modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.hand_tracking import HandTracker
from utils.board_writer import BoardWriter
from recognition_model.model import RecognitionModel

app = Flask(__name__, template_folder="../frontend", static_folder="../frontend")

# Initialize components
tracker = HandTracker()
board = BoardWriter()
model = RecognitionModel()

# Ensure dummy model exists if not trained
if not os.path.exists("backend/recognition_model/weights.h5"):
    import recognition_model.create_dummy as dummy_gen
    dummy_gen.main()
    model.load_model() # Reload

cap = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # 1. Track Hand
        landmarks_list = tracker.find_hands(frame)
        
        gesture = "IDLE"
        tip = None
        
        if landmarks_list:
            # Assume one hand
            landmarks = landmarks_list[0]
            gesture = tracker.recognize_gesture(landmarks)
            tip = tracker.get_finger_tip(landmarks, (h, w, 3))
            
            # Draw landmarks
            tracker.mp_draw.draw_landmarks(frame, landmarks, tracker.mp_hands.HAND_CONNECTIONS)
            
            # Visual feedback for gesture
            cv2.putText(frame, f"Gesture: {gesture}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 2. Update Board
        board_img, char_img = board.update(tip, gesture)
        
        # 3. Recognition
        if char_img is not None:
            prediction = model.predict(char_img)
            print(f"Predicted: {prediction}")
            # Draw prediction on board (simple overlay for now)
            cv2.putText(board.canvas, prediction, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

        # 4. Encode Frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

def generate_board():
    while True:
        # Encode board canvas
        ret, buffer = cv2.imencode('.jpg', board.canvas)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/board_feed')
def board_feed():
    return Response(generate_board(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True, port=5000)
