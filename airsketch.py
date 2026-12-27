"""AirSketch - draw without touch.

Setup (Python 3.9 to 3.12):
    pip install mediapipe==0.10.21 opencv-contrib-python==4.10.0.84
Run:
    python airsketch.py

Gestures:
    Index finger up            -> draw
    Index + middle fingers up  -> move / pick a colour from the top bar
    All four fingers up        -> clear the canvas
Keys: s = save drawing, q = quit
"""
import time

import cv2
import mediapipe as mp
import numpy as np

# Colours are in BGR order
TOOLS = [("Red", (0, 0, 255)), ("Green", (0, 255, 0)), ("Blue", (255, 0, 0)),
         ("Yellow", (0, 255, 255)), ("Eraser", (0, 0, 0))]
BAR_HEIGHT = 80


def fingers_up(points):
    """True/False for index, middle, ring, pinky (tip above its middle joint)."""
    return [points[tip][1] < points[tip - 2][1] for tip in (8, 12, 16, 20)]


def draw_bar(frame, selected):
    width = frame.shape[1] // len(TOOLS)
    for i, (name, colour) in enumerate(TOOLS):
        x = i * width
        cv2.rectangle(frame, (x, 0), (x + width, BAR_HEIGHT), colour, -1)
        text_colour = (0, 0, 0) if name in ("Green", "Yellow") else (255, 255, 255)
        cv2.putText(frame, name, (x + 15, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, text_colour, 2)
        if i == selected:
            cv2.rectangle(frame, (x + 3, 3), (x + width - 3, BAR_HEIGHT - 3),
                          (255, 255, 255), 4)


def main():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Could not open the webcam.")
        return

    hands = mp.solutions.hands.Hands(max_num_hands=1,
                                     min_detection_confidence=0.7,
                                     min_tracking_confidence=0.7)
    canvas = None
    selected = 0
    previous = None

    while True:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view
        h, w = frame.shape[:2]
        if canvas is None:
            canvas = np.zeros_like(frame)

        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if result.multi_hand_landmarks:
            marks = result.multi_hand_landmarks[0].landmark
            points = [(int(m.x * w), int(m.y * h)) for m in marks]
            index, middle, ring, pinky = fingers_up(points)
            tip = points[8]
            name, colour = TOOLS[selected]
            thickness = 40 if name == "Eraser" else 7

            if index and middle and ring and pinky:  # clear
                canvas[:] = 0
                previous = None
            elif index and middle:  # select
                previous = None
                if tip[1] < BAR_HEIGHT:
                    selected = min(tip[0] * len(TOOLS) // w, len(TOOLS) - 1)
                    selected = max(selected, 0)
                cv2.circle(frame, tip, 12, (255, 255, 255), 2)
            elif index:  # draw
                if previous is not None:
                    cv2.line(canvas, previous, tip, colour, thickness)
                previous = tip
                cv2.circle(frame, tip, thickness // 2 + 3, (255, 255, 255), 2)
            else:
                previous = None
        else:
            previous = None

        # Put the drawing on top of the camera image
        mask = canvas.any(axis=2)
        frame[mask] = canvas[mask]
        draw_bar(frame, selected)
        cv2.imshow("AirSketch", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            filename = f"airsketch_{int(time.time())}.png"
            cv2.imwrite(filename, canvas)
            print("Saved", filename)

    hands.close()
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
