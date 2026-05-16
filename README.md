import cv2
import numpy as np
import math

WINDOW_NAME = "Hand Gesture Detection"

# Detect gesture based on finger count
def detect_gesture(defect_count):

    if defect_count == 0:
        return "ONE"

    elif defect_count == 1:
        return "TWO"

    elif defect_count == 2:
        return "THREE"

    elif defect_count == 3:
        return "FOUR"

    elif defect_count == 4:
        return "FIVE"

    else:
        return "UNKNOWN"


def main():

    # Open webcam
    cap = cv2.VideoCapture(0)

    # Change camera index if needed
    # cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print("Error: Cannot open webcam")
        return

    while True:

        success, frame = cap.read()

        if not success:
            break

        # Flip frame horizontally
        frame = cv2.flip(frame, 1)

        # Draw ROI rectangle
        cv2.rectangle(frame, (100, 100), (300, 300), (0, 255, 0), 2)

        # Region of Interest
        roi = frame[100:300, 100:300]

        # Convert BGR to HSV
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Skin color range
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)

        # Create skin mask
        mask = cv2.inRange(hsv, lower_skin, upper_skin)

        # Blur mask
        mask = cv2.GaussianBlur(mask, (5, 5), 0)

        # Morphological operations
        kernel = np.ones((3, 3), np.uint8)

        mask = cv2.dilate(mask, kernel, iterations=2)

        # Find contours
        contours, hierarchy = cv2.findContours(
            mask,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE
        )

        label = "No Hand Detected"

        if len(contours) > 0:

            # Largest contour
            cnt = max(contours, key=cv2.contourArea)

            area = cv2.contourArea(cnt)

            # Ignore small contours
            if area > 3000:

                # Draw contour
                cv2.drawContours(roi, [cnt], -1, (0, 255, 0), 2)

                # Convex hull
                hull = cv2.convexHull(cnt)

                cv2.drawContours(roi, [hull], -1, (0, 0, 255), 2)

                # Convexity defects
                hull_points = cv2.convexHull(cnt, returnPoints=False)

                if hull_points is not None and len(hull_points) > 3:

                    defects = cv2.convexityDefects(cnt, hull_points)

                    if defects is not None:

                        defect_count = 0

                        for i in range(defects.shape[0]):

                            s, e, f, d = defects[i, 0]

                            start = tuple(cnt[s][0])
                            end = tuple(cnt[e][0])
                            far = tuple(cnt[f][0])

                            # Distance calculations
                            a = np.linalg.norm(
                                np.array(end) - np.array(start)
                            )

                            b = np.linalg.norm(
                                np.array(far) - np.array(start)
                            )

                            c = np.linalg.norm(
                                np.array(end) - np.array(far)
                            )

                            # Angle calculation
                            angle = math.degrees(
                                math.acos(
                                    (b**2 + c**2 - a**2) /
                                    (2 * b * c + 0.0001)
                                )
                            )

                            # Count fingers
                            if angle <= 90:

                                defect_count += 1

                                # Draw dots
                                cv2.circle(
                                    roi,
                                    start,
                                    8,
                                    (0, 255, 0),
                                    -1
                                )

                                cv2.circle(
                                    roi,
                                    end,
                                    8,
                                    (255, 0, 0),
                                    -1
                                )

                                cv2.circle(
                                    roi,
                                    far,
                                    8,
                                    (0, 0, 255),
                                    -1
                                )

                            # Draw line
                            cv2.line(
                                roi,
                                start,
                                end,
                                (255, 255, 0),
                                2
                            )

                        # Detect gesture
                        label = detect_gesture(defect_count)

        # Display gesture text
        cv2.putText(
            frame,
            f"Gesture: {label}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Place hand inside green box",
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Press q to quit",
            (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1
        )

        # Show windows
        cv2.imshow("Mask", mask)

        cv2.imshow(WINDOW_NAME, frame)

        # Exit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
