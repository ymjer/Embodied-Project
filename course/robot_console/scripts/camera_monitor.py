"""Display the three local robot cameras side by side."""

import threading
import time

import cv2
import numpy as np

CAMERAS = (
    ("/dev/video2", "Left wrist", "YUYV"),
    ("/dev/video4", "Front", "MJPG"),
    ("/dev/video0", "Right wrist", "YUYV"),
)
WINDOW = "Camera Monitor"
WIDTH, HEIGHT = 480, 360
HEADER = 34
STALE_AFTER = 1.0


def capture(path, pixel_format, latest, stop):
    while not stop.is_set():
        camera = cv2.VideoCapture(path, cv2.CAP_V4L2)
        try:
            if camera.isOpened():
                camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*pixel_format))
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_FPS, 30)
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                while not stop.is_set():
                    ok, frame = camera.read()
                    if not ok:
                        break
                    # Overwrite the previous frame so the display never queues frames.
                    latest[path] = (time.monotonic(), frame)
        finally:
            latest.pop(path, None)
            camera.release()

        stop.wait(1)


def draw_tile(tile, path, name, sample):
    tile[:] = (30, 27, 25)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(tile, f"{name}   {path}", (12, 23), font, 0.55,
                (240, 240, 240), 1, cv2.LINE_AA)
    color = (100, 220, 130) if sample else (80, 165, 245)
    cv2.circle(tile, (WIDTH - 16, 17), 4, color, -1)

    if sample is None:
        cv2.putText(tile, "Waiting for camera", (12, HEADER + HEIGHT // 2),
                    font, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
        return

    frame = sample[1]
    source_height, source_width = frame.shape[:2]
    scale = min(WIDTH / source_width, HEIGHT / source_height)
    width = max(1, round(source_width * scale))
    height = max(1, round(source_height * scale))
    x = (WIDTH - width) // 2
    y = HEADER + (HEIGHT - height) // 2
    tile[y:y + height, x:x + width] = cv2.resize(frame, (width, height))


def main():
    latest = {}
    stop = threading.Event()
    workers = []
    canvas = np.empty((HEIGHT + HEADER, WIDTH * len(CAMERAS), 3), np.uint8)
    displayed = {}
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, 1200, 328)

    try:
        for path, _, pixel_format in CAMERAS:
            worker = threading.Thread(
                target=capture, args=(path, pixel_format, latest, stop), daemon=True
            )
            worker.start()
            workers.append(worker)

        while True:
            now = time.monotonic()
            changed = False
            for column, (path, name, _) in enumerate(CAMERAS):
                sample = latest.get(path)
                if sample and now - sample[0] >= STALE_AFTER:
                    sample = None
                timestamp = sample[0] if sample else None
                if displayed.get(path, -1) != timestamp:
                    tile = canvas[:, column * WIDTH:(column + 1) * WIDTH]
                    draw_tile(tile, path, name, sample)
                    displayed[path] = timestamp
                    changed = True
            if changed:
                cv2.imshow(WINDOW, canvas)

            key = cv2.waitKey(5) & 0xFF
            if key in (ord("q"), 27):
                break
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        cv2.destroyAllWindows()
        for worker in workers:
            worker.join(timeout=0.5)


if __name__ == "__main__":
    main()
