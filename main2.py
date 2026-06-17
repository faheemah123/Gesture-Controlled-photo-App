import cv2
import numpy as np
import time

MAIN, POP = "Gesture-Controlled Photo App", "Captured (ESC / Close to resume)"
paused = False
freeze = None
cur = "SEPIA"

SEPIA_M = np.array([[0.272,0.534,0.131],
                    [0.349,0.686,0.168],
                    [0.393,0.769,0.189]])

def apply(img, t):
    if t == "SEPIA":
        return np.clip(cv2.transform(img, SEPIA_M), 0, 255).astype(np.uint8)
    if t == "NEGATIVE":
        return cv2.bitwise_not(img)
    if t == "BLUR":
        return cv2.GaussianBlur(img, (15, 15), 0)
    if t == "EDGE":
        return cv2.cvtColor(cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 80, 160), cv2.COLOR_GRAY2BGR)
    return img

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not access the webcam.")
    exit()

cv2.namedWindow(MAIN, cv2.WINDOW_NORMAL)

while True:
    if paused:
        cv2.imshow(MAIN, freeze)
        k = cv2.waitKey(50) & 0xFF
        if k == ord("q"): break
        if k == 27:
            paused = False
            try: cv2.destroyWindow(POP)
            except: pass
            continue
        continue

    ok, img = cap.read()
    if not ok: break
    img = cv2.flip(img, 1)

    # Detect a red object (simulate fingertip)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0,120,70), (10,255,255)) | cv2.inRange(hsv, (170,120,70), (180,255,255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    capture = False
    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 500:
            x,y,w,h = cv2.boundingRect(c)
            cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)
            # Simple rule: left side = SEPIA, right side = NEGATIVE
            if x < img.shape[1]//2:
                cur = "SEPIA"
            else:
                cur = "NEGATIVE"
            # If object is near top, trigger capture
            if y < 100:
                capture = True

    out = apply(img, cur)

    if capture:
        name = f"picture_{int(time.time())}.jpg"
        cv2.imwrite(name, out)
        print("Saved:", name)
        paused, freeze = True, out.copy()
        cv2.imshow(POP, freeze)

    cv2.imshow(MAIN, out)
    if cv2.waitKey(1) & 0xFF == ord("q"): break

cap.release()
cv2.destroyAllWindows()
