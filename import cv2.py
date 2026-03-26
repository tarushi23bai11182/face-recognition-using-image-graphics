import cv2

# 1. Load the pre-trained face detection model (Haar Cascade)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. Open the default webcam (usually index 0)
cap = cv2.VideoCapture(0)

print("Press 'q' to quit the application.")

while True:
    # 3. Read the video frame-by-frame
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Check your webcam.")
        break

    # 4. Convert the frame to grayscale 
    # (Computer vision algorithms are much faster on grayscale images)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 5. Detect faces in the image
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.1, 
        minNeighbors=5, 
        minSize=(30, 30)
    )

    # 6. Draw a blue rectangle around each detected face
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

    # 7. Display the resulting frame
    cv2.imshow('Simple Face Detector', frame)

    # 8. Wait for the 'q' key to be pressed to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 9. Clean up and release the webcam
cap.release()
cv2.destroyAllWindows()