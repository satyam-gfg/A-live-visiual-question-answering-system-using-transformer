import cv2

print("Attempting to force open camera using Mac AVFoundation...")

# 0 is usually the built-in webcam
# cv2.CAP_AVFOUNDATION is the specific backend for macOS
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if cap.isOpened():
    print("SUCCESS: Camera opened!")
    ret, frame = cap.read()
    if ret:
        cv2.imwrite("camera_test.jpg", frame)
        print("Saved 'camera_test.jpg'. Open it to see if it worked.")
    else:
        print("Camera opened, but failed to grab frame.")
    cap.release()
else:
    print("FAILED: Camera is still blocked.")
    print("REASON: macOS Security Block.")
    print("ACTION: You MUST restart your computer to clear the security cache.")