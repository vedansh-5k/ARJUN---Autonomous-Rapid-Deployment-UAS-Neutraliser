import cv2

# This tests your webcam
# cv2 is OpenCV - it handles cameras and images
# Lines starting with # are comments - Python ignores them

# Open webcam number 0 (first camera found on laptop)
camera = cv2.VideoCapture(0)

# Check if camera opened
if not camera.isOpened():
    print("ERROR: Cannot open camera")
    print("Try changing VideoCapture(0) to VideoCapture(1)")
    exit()

print("Camera works! You should see a window.")
print("Press the Q key to close the window.")

# Loop forever until Q is pressed
while True:
    # Read one frame from camera
    # ret = True if frame read successfully
    # frame = the image itself
    ret, frame = camera.read()

    if not ret:
        print("Failed to read frame")
        break

    # Show the frame in a window
    cv2.imshow("ARJUN Camera Test", frame)

    # Wait 1ms then check if Q was pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Closing...")
        break

# Clean up
camera.release()
cv2.destroyAllWindows()
print("Camera test done.")
