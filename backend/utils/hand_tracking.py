import cv2
import mediapipe as mp
import math

class HandTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

    def find_hands(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(frame_rgb)
        return self.results.multi_hand_landmarks

    def get_finger_tip(self, landmarks, frame_shape):
        """Returns the (x, y) coordinates of the index finger tip."""
        h, w, _ = frame_shape
        if landmarks:
            # Index Finger Tip is landmark 8
            lm = landmarks.landmark[8]
            return int(lm.x * w), int(lm.y * h)
        return None

    def recognize_gesture(self, landmarks):
        """
        Recognizes gestures based on finger states.
        Returns: "WRITING", "THUMB_UP", "FIST", "TWO_FINGERS", or "IDLE"
        """
        if not landmarks:
            return "IDLE"

        lm = landmarks.landmark
        
        # Finger states (1 = Open, 0 = Closed)
        # Thumb: Check x relative to IP joint (approximate)
        # For right hand, thumb tip x < ip x means open (if palm facing camera)
        # Let's use a simpler distance check or just skip thumb for "Writing" check
        
        fingers = []
        
        # Tips: 8, 12, 16, 20. PIPs: 6, 10, 14, 18
        # Index
        fingers.append(1 if lm[8].y < lm[6].y else 0)
        # Middle
        fingers.append(1 if lm[12].y < lm[10].y else 0)
        # Ring
        fingers.append(1 if lm[16].y < lm[14].y else 0)
        # Pinky
        fingers.append(1 if lm[20].y < lm[18].y else 0)

        # Thumb (Tip 4, IP 3) - Check if tip is above IP (y-axis) for "Thumb Up"
        thumb_up = lm[4].y < lm[3].y
        
        # Logic
        if fingers == [0, 0, 0, 0]:
            # Fist? Check thumb. If thumb is tucked, it's fist.
            # If thumb is up, it's Thumb Up.
            if thumb_up:
                return "THUMB_UP"
            else:
                return "FIST"
        
        if fingers == [1, 0, 0, 0]:
            return "WRITING" # Index only
            
        if fingers == [1, 1, 0, 0]:
            return "TWO_FINGERS" # Peace/Two fingers
            
        return "IDLE"
