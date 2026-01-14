import cv2
import mediapipe as mp
from pynput.keyboard import Controller, Key

keyboard = Controller()
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.8, min_tracking_confidence=0.8)
mp_draw = mp.solutions.drawing_utils

# Use this to style the lines on your hand
hand_style = mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
conn_style = mp_draw.DrawingSpec(color=(255, 255, 255), thickness=2)

cap = cv2.VideoCapture(0)

# MAPPING
white_names = ['Sa', 'Re', 'Ga', 'Ma', 'Pa', 'Dha', 'Ni', 'Sa^']
white_keys = ['s', 'd', 'f', 'g', 'h', 'j', 'k', 'l'] 
black_info = [
    ('Re(k)', 's', 0), ('Ga(k)', 'd', 1), ('Ma(t)', 'g', 3), 
    ('Dha(k)','h', 4), ('Ni(k)', 'j', 5)  
]

active_keys = {n: False for n in white_names}
for b in black_info: active_keys[b[0]] = False

finger_tips = [4, 8, 12, 16, 20]

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    current_frame_pressed = {n: False for n in active_keys}
    key_w = w // 8

    # 1. DRAW PIANO INTERFACE
    for i, name in enumerate(white_names):
        color = (200, 255, 200) if active_keys[name] else (255, 255, 255)
        cv2.rectangle(frame, (i * key_w, 0), ((i + 1) * key_w, 200), color, -1)
        cv2.rectangle(frame, (i * key_w, 0), ((i + 1) * key_w, 200), (0, 0, 0), 1)
        cv2.putText(frame, name, (i * key_w + 10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    for name, kb_key, idx in black_info:
        start_x = (idx * key_w) + int(key_w * 0.7)
        end_x = start_x + int(key_w * 0.6)
        color = (50, 50, 50) if active_keys[name] else (0, 0, 0)
        cv2.rectangle(frame, (start_x, 0), (end_x, 120), color, -1)
        cv2.putText(frame, name, (start_x + 2, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # 2. HAND TRACKING & DRAWING LINES
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # THIS LINE DRAWS THE SKELETON (LINES)
            mp_draw.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                hand_style,
                conn_style
            )

            for tip_id in finger_tips:
                lm = hand_landmarks.landmark[tip_id]
                x, y = int(lm.x * w), int(lm.y * h)
                
                if y < 200:
                    hit_black = False
                    for name, kb_key, idx in black_info:
                        start_x = (idx * key_w) + int(key_w * 0.7)
                        end_x = start_x + int(key_w * 0.6)
                        if start_x < x < end_x and y < 120:
                            current_frame_pressed[name] = True
                            if not active_keys[name]:
                                keyboard.press(Key.shift)
                                keyboard.press(kb_key)
                            hit_black = True
                            break
                    
                    if not hit_black:
                        key_idx = x // key_w
                        if 0 <= key_idx < 8:
                            name = white_names[key_idx]
                            current_frame_pressed[name] = True
                            if not active_keys[name]: 
                                keyboard.press(white_keys[key_idx])

    # 3. RELEASE LOGIC
    for name in active_keys:
        if active_keys[name] and not current_frame_pressed[name]:
            for bn, bk, bi in black_info:
                if bn == name:
                    keyboard.release(bk)
                    keyboard.release(Key.shift)
            for wn, wk in zip(white_names, white_keys):
                if wn == name:
                    keyboard.release(wk)
    
    active_keys = current_frame_pressed
    cv2.imshow("AI Piano - Hand Skeleton Visible", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()