import cv2
import numpy as np

__all__ = ["select_roi"]  # for clean import

def draw_polygon(img, pts):
    """Draw polygon or line based on selected points."""
    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts, np.int32)], isClosed=(len(pts) == 4), color=(0, 255, 0), thickness=2)
    for i, (x, y) in enumerate(pts):
        cv2.putText(img, f"{i+1}: ({x},{y})", (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)

def find_closest_point(x, y, points):
    for i, (px, py) in enumerate(points):
        if abs(px - x) < 10 and abs(py - y) < 10:
            return i
    return -1

def select_roi(frame):
    """
    Display a frame and allow user to select or drag ROI points.
    Returns the selected list of points (max 4).
    """
    points = []
    dragging = False
    selected_point = -1

    window_name = "ROI Selector"
    cv2.namedWindow(window_name)

    def mouse_callback(event, x, y, flags, param):
        nonlocal points, dragging, selected_point

        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) < 4:
                points.append((x, y))
            else:
                selected_point = find_closest_point(x, y, points)
                if selected_point != -1:
                    dragging = True

        elif event == cv2.EVENT_MOUSEMOVE:
            if dragging and selected_point != -1:
                points[selected_point] = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            dragging = False

    cv2.setMouseCallback(window_name, mouse_callback)

    def draw_highlighted_text(img, text, pos, font, scale, thickness, text_color, bg_color):
        (tw, th), bl = cv2.getTextSize(text, font, scale, thickness)
        x, y = pos
        cv2.rectangle(img, (x, y - th - 5), (x + tw, y + bl), bg_color, -1)
        cv2.putText(img, text, pos, font, scale, text_color, thickness)



    while True:
        temp_frame = frame.copy()
        draw_polygon(temp_frame, points)
        font = cv2.FONT_HERSHEY_SIMPLEX
        draw_highlighted_text(temp_frame, "1)Select ROI (by clicking in clockwise direction)", (100, 100), font, 1, 2, (0,0,0), (0,255,0))
        draw_highlighted_text(temp_frame, "2)When ROI created, press key 'q' to start", (100, 140), font, 1, 2, (0,0,0), (0,255,0))
                            
        cv2.imshow(window_name, temp_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") and len(points) > 1:
            break

    cv2.destroyWindow(window_name)
    return points
