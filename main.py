import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import keyboard

cam = cv2.VideoCapture(0)
face_mesh = mp.solutions.face_mesh.FaceMesh(
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

screen_w, screen_h = pyautogui.size()

click_enabled = True
click_cooldown = 0
blink_counter = 0
eye_closed_frames = 0

calibrating = True
open_eye_values = []
closed_eye_values = []
threshold = 0.0

prev_screen_x, prev_screen_y = screen_w // 2, screen_h // 2
smoothing = 0.7
position_buffer = []
buffer_size = 3

while True:

    if keyboard.is_pressed('q'):
        print("TrackEye detenido desde cualquier ventana")
        break

    _, frame = cam.read()
    if frame is None:
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = face_mesh.process(rgb_frame)
    landmark_points = output.multi_face_landmarks
    frame_h, frame_w, _ = frame.shape

    if click_cooldown > 0:
        click_cooldown -= 1

    if landmark_points:
        landmarks = landmark_points[0].landmark

        iris_right = landmarks[473]
        pupil_right = landmarks[468]

        eye_x = (iris_right.x + pupil_right.x) / 2
        eye_y = (iris_right.y + pupil_right.y) / 2

        x = int(eye_x * frame_w)
        y = int(eye_y * frame_h)
        cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

        screen_x = eye_x * screen_w
        screen_y = eye_y * screen_h

        position_buffer.append((screen_x, screen_y))
        if len(position_buffer) > buffer_size:
            position_buffer.pop(0)

        if len(position_buffer) > 0:
            avg_x = sum(p[0] for p in position_buffer) / len(position_buffer)
            avg_y = sum(p[1] for p in position_buffer) / len(position_buffer)
        else:
            avg_x, avg_y = screen_x, screen_y

        smoothed_x = prev_screen_x * smoothing + avg_x * (1 - smoothing)
        smoothed_y = prev_screen_y * smoothing + avg_y * (1 - smoothing)

        prev_screen_x, prev_screen_y = smoothed_x, smoothed_y

        pyautogui.moveTo(int(smoothed_x), int(smoothed_y), _pause=False)

        left_eye_top = landmarks[159]
        left_eye_bottom = landmarks[145]
        left_eye_left = landmarks[33]
        left_eye_right = landmarks[133]

        for landmark in [left_eye_top, left_eye_bottom, left_eye_left, left_eye_right]:
            x_eye = int(landmark.x * frame_w)
            y_eye = int(landmark.y * frame_h)
            cv2.circle(frame, (x_eye, y_eye), 2, (0, 255, 0), -1)

        top_x = int(left_eye_top.x * frame_w)
        top_y = int(left_eye_top.y * frame_h)
        bottom_x = int(left_eye_bottom.x * frame_w)
        bottom_y = int(left_eye_bottom.y * frame_h)

        cv2.line(frame, (top_x, top_y), (bottom_x, bottom_y), (255, 0, 0), 1)

        A = np.linalg.norm(
            np.array([left_eye_top.x, left_eye_top.y]) -
            np.array([left_eye_bottom.x, left_eye_bottom.y])
        )

        B = np.linalg.norm(
            np.array([left_eye_left.x, left_eye_left.y]) -
            np.array([left_eye_right.x, left_eye_right.y])
        )

        ear = A / B if B > 0 else 0

        if calibrating:
            key = cv2.waitKey(1) & 0xFF

            if key == ord('o'):
                open_eye_values.append(ear)
                cv2.putText(frame, "Ojo IZQUIERDO ABIERTO registrado",
                            (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2)

            elif key == ord('c'):
                closed_eye_values.append(ear)
                cv2.putText(frame, "Ojo IZQUIERDO CERRADO registrado",
                            (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2)

            elif key == ord('s'):
                if open_eye_values and closed_eye_values:
                    avg_open = np.mean(open_eye_values)
                    avg_closed = np.mean(closed_eye_values)
                    threshold = (avg_open + avg_closed) / 2
                    calibrating = False
                    print(f"Calibracion completada. Umbral: {threshold}")
                else:
                    print("Necesitas registrar valores primero")

            cv2.putText(frame,
                        "CALIBRACION OJO IZQUIERDO: 'o'=Abierto, 'c'=Cerrado, 's'=Salir",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2)

        else:
            cv2.putText(frame,
                        f"EAR Ojo Izquierdo: {ear:.3f} | Umbral: {threshold:.3f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 0),
                        2)

            if ear < threshold:
                eye_closed_frames += 1
                cv2.putText(frame, "OJO IZQUIERDO CERRADO",
                            (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2)

                if eye_closed_frames > 3 and click_enabled and click_cooldown == 0:
                    pyautogui.click()
                    blink_counter += 1
                    click_cooldown = 30
                    cv2.putText(frame, "CLICK!",
                                (10, 90),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1,
                                (0, 255, 255),
                                3)
            else:
                eye_closed_frames = 0

            cv2.putText(frame,
                        f"Clicks Ojo Izquierdo: {blink_counter}",
                        (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2)

    cv2.imshow("Eye Controlled Mouse - Calibracion" if calibrating else "Eye Controlled Mouse", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('r'):
        calibrating = True
        open_eye_values = []
        closed_eye_values = []
        threshold = 0.0
        print("Calibracion reiniciada")

cam.release()
cv2.destroyAllWindows()