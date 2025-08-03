import torch
import cv2
import numpy as np
import RPi.GPIO as GPIO
import time
import sys
sys.path.append('./yolov5')  # Add YOLOv5 to path

# GPIO pin setup
LEFT_FORWARD = 17
LEFT_BACKWARD = 18
RIGHT_FORWARD = 22
RIGHT_BACKWARD = 23
TRIG = 5
ECHO = 6

GPIO.setmode(GPIO.BCM)
GPIO.setup([LEFT_FORWARD, LEFT_BACKWARD, RIGHT_FORWARD, RIGHT_BACKWARD], GPIO.OUT)
GPIO.setup(TRIG, GPIO.OUT)
GPIO.setup(ECHO, GPIO.IN)

# Load YOLOv5 model (nano version)
model = torch.hub.load('ultralytics/yolov5', 'yolov5n', pretrained=True)
model.conf = 0.4
model.classes = [0]  # Only detect 'person'

def measure_distance():
    GPIO.output(TRIG, True)
    time.sleep(0.00001)
    GPIO.output(TRIG, False)
    while GPIO.input(ECHO) == 0:
        start = time.time()
    while GPIO.input(ECHO) == 1:
        end = time.time()
    duration = end - start
    distance = (duration * 34300) / 2
    return distance

def stop():
    GPIO.output(LEFT_FORWARD, False)
    GPIO.output(LEFT_BACKWARD, False)
    GPIO.output(RIGHT_FORWARD, False)
    GPIO.output(RIGHT_BACKWARD, False)

def forward():
    GPIO.output(LEFT_FORWARD, True)
    GPIO.output(RIGHT_FORWARD, True)
    GPIO.output(LEFT_BACKWARD, False)
    GPIO.output(RIGHT_BACKWARD, False)

def turn_left():
    GPIO.output(LEFT_FORWARD, False)
    GPIO.output(RIGHT_FORWARD, True)

def turn_right():
    GPIO.output(LEFT_FORWARD, True)
    GPIO.output(RIGHT_FORWARD, False)

def main():
    cam = cv2.VideoCapture(0)

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                continue

            # Run YOLOv5 detection
            results = model(frame)
            detections = results.pandas().xyxy[0]

            person_detected = False
            for _, row in detections.iterrows():
                if row['name'] == 'person' and row['confidence'] > 0.4:
                    person_detected = True
                    x_center = (row['xmin'] + row['xmax']) / 2

                    frame_center = frame.shape[1] / 2
                    margin = 50

                    if x_center < frame_center - margin:
                        turn_left()
                    elif x_center > frame_center + margin:
                        turn_right()
                    else:
                        forward()
                    break

            if not person_detected:
                stop()

            # Obstacle avoidance
            dist = measure_distance()
            print(f"Distance: {dist:.2f} cm")
            if dist < 20:
                stop()
                time.sleep(0.5)
                turn_right()
                time.sleep(0.5)
                stop()

            # Optional: Show live feed
            # cv2.imshow("YOLOv5 Robot", np.squeeze(results.render()))
            if cv2.waitKey(1) & 0xFF == 27:
                break

    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        cam.release()
        cv2.destroyAllWindows()
        GPIO.cleanup()

if __name__ == "__main__":
    main()
