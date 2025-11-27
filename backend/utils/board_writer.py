import cv2
import numpy as np
import time

class BoardWriter:
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.last_point = None
        self.stroke_start_time = 0
        self.last_draw_time = time.time()
        self.is_writing = False
        self.stroke_buffer = [] # Store points for current stroke
        
        # Settings
        self.draw_color = (255, 255, 255) # White
        self.thickness = 8
        self.timeout = 0.8 # Seconds to wait before segmenting

    def update(self, point, gesture):
        """
        Updates the board state based on finger position and gesture.
        Returns: (canvas_image, pending_character_image_if_ready)
        """
        current_time = time.time()
        char_image = None

        if gesture == "FIST":
            self.clear()
            self.last_point = None
            return self.canvas, None

        if gesture == "WRITING" and point:
            if self.last_point:
                cv2.line(self.canvas, self.last_point, point, self.draw_color, self.thickness)
            
            self.stroke_buffer.append(point)
            self.last_point = point
            self.last_draw_time = current_time
            self.is_writing = True
        else:
            # Not writing
            self.last_point = None
            
            # Check for timeout to segment
            if self.is_writing and (current_time - self.last_draw_time > self.timeout):
                # Segment the stroke!
                char_image = self.segment_stroke()
                self.is_writing = False
                self.stroke_buffer = [] # Clear buffer after segmentation? 
                # Actually, for a whiteboard, we usually keep the ink.
                # But for "recognition", we need to know WHAT was just written.
                # If we want to recognize continuous writing, we might need to clear 
                # the buffer but keep the ink on canvas.
                # Let's return the cropped image of the *new* ink.
                # BUT, capturing "just the new ink" from a full canvas is hard if they overlap.
                # Simplified approach: We recognize what was drawn in the stroke_buffer.
                pass

        return self.canvas, char_image

    def segment_stroke(self):
        """
        Creates a 28x28 image from the stroke buffer.
        """
        if not self.stroke_buffer:
            return None

        # 1. Create a temporary black canvas
        temp_canvas = np.zeros((self.height, self.width), dtype=np.uint8)
        
        # 2. Draw the stroke on it
        if len(self.stroke_buffer) > 1:
            for i in range(len(self.stroke_buffer) - 1):
                cv2.line(temp_canvas, self.stroke_buffer[i], self.stroke_buffer[i+1], 255, self.thickness)
        else:
            # Single point
            cv2.circle(temp_canvas, self.stroke_buffer[0], self.thickness, 255, -1)

        # 3. Find bounding box
        coords = cv2.findNonZero(temp_canvas)
        if coords is None:
            return None
            
        x, y, w, h = cv2.boundingRect(coords)
        
        # 4. Crop and Resize with padding
        # Add padding to maintain aspect ratio
        pad = 20
        roi = temp_canvas[max(0, y-pad):min(self.height, y+h+pad), 
                          max(0, x-pad):min(self.width, x+w+pad)]
        
        if roi.size == 0:
            return None
            
        # Resize to 28x28
        resized = cv2.resize(roi, (28, 28), interpolation=cv2.INTER_AREA)
        return resized

    def clear(self):
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
