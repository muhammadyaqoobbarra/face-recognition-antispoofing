"""
Real-Time Face Recognition with Anti-Spoofing
==============================================
Main entry point for the application.
"""

import cv2
import argparse
import sys
from utils.face_recognizer import FaceRecognizer
from utils.anti_spoof import AntiSpoofDetector
from utils.database import FaceDatabase
from utils.logger import setup_logger

logger = setup_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-Time Face Recognition with Anti-Spoofing"
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera index (default: 0)"
    )
    parser.add_argument(
        "--register", type=str, default=None,
        help="Register a new face with given name"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.6,
        help="Recognition confidence threshold (default: 0.6)"
    )
    parser.add_argument(
        "--spoof-threshold", type=float, default=0.5,
        help="Spoof detection threshold (default: 0.5)"
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Run without display (headless mode)"
    )
    parser.add_argument(
        "--save-video", type=str, default=None,
        help="Save output video to file"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Initialize components
    logger.info("Initializing Face Recognition System...")
    db = FaceDatabase()
    recognizer = FaceRecognizer(threshold=args.threshold)
    anti_spoof = AntiSpoofDetector(threshold=args.spoof_threshold)

    # Load known faces
    recognizer.load_known_faces(db)
    logger.info(f"Loaded {len(recognizer.known_encodings)} known face(s)")

    # Registration mode
    if args.register:
        logger.info(f"Registering new face: {args.register}")
        cap = cv2.VideoCapture(args.camera)
        register_face(cap, recognizer, db, args.register)
        cap.release()
        return

    # Start real-time recognition
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        logger.error(f"Cannot open camera {args.camera}")
        sys.exit(1)

    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Video writer
    video_writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            args.save_video, fourcc, 30,
            (int(cap.get(3)), int(cap.get(4)))
        )

    logger.info("Starting real-time recognition... Press 'q' to quit, 'r' to register")

    try:
        run_recognition_loop(
            cap, recognizer, anti_spoof,
            db, args, video_writer
        )
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        cap.release()
        if video_writer:
            video_writer.release()
        cv2.destroyAllWindows()
        logger.info("System shutdown complete")


def register_face(cap, recognizer, db, name):
    """Interactive face registration."""
    print(f"\n[REGISTER] Registering face for: {name}")
    print("Press SPACE to capture, 'q' to cancel\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        cv2.putText(
            display,
            f"Registering: {name} | SPACE=Capture  Q=Cancel",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
        )

        # Draw guide rectangle
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        cv2.rectangle(display, (cx - 150, cy - 180), (cx + 150, cy + 180), (0, 255, 0), 2)
        cv2.putText(display, "Align face here", (cx - 80, cy + 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        cv2.imshow("Register Face", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("Registration cancelled.")
            break
        elif key == ord(" "):
            success, message = recognizer.register_face(frame, name, db)
            if success:
                print(f"[SUCCESS] {message}")
                cv2.putText(display, "REGISTERED!", (cx - 80, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                cv2.imshow("Register Face", display)
                cv2.waitKey(2000)
                break
            else:
                print(f"[FAILED] {message}")

    cv2.destroyAllWindows()


def run_recognition_loop(cap, recognizer, anti_spoof, db, args, video_writer):
    """Main recognition loop."""
    frame_count = 0
    process_every_n = 2  # Process every Nth frame for performance

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.warning("Failed to capture frame")
            break

        frame_count += 1
        display_frame = frame.copy()

        # Process face detection/recognition
        if frame_count % process_every_n == 0:
            results = recognizer.process_frame(frame)

            for result in results:
                face_loc = result["location"]
                name = result["name"]
                confidence = result["confidence"]
                top, right, bottom, left = face_loc

                # Anti-spoofing check
                face_roi = frame[top:bottom, left:right]
                is_real, liveness_score = anti_spoof.check(face_roi)

                # Draw results
                draw_face_results(
                    display_frame, face_loc, name, confidence,
                    is_real, liveness_score
                )

        # Draw HUD
        draw_hud(display_frame, frame_count)

        if video_writer:
            video_writer.write(display_frame)

        if not args.no_display:
            cv2.imshow("Face Recognition + Anti-Spoof", display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("r"):
                name = input("\nEnter name to register: ").strip()
                if name:
                    register_face(
                        cv2.VideoCapture(args.camera),
                        recognizer, db, name
                    )
                    recognizer.load_known_faces(db)


def draw_face_results(frame, face_loc, name, confidence, is_real, liveness_score):
    """Draw bounding box and labels on frame."""
    top, right, bottom, left = face_loc

    # Color based on spoof status and recognition
    if not is_real:
        color = (0, 0, 255)       # Red - SPOOF
        status = "SPOOF DETECTED"
    elif name == "Unknown":
        color = (0, 165, 255)     # Orange - Unknown real person
        status = "UNKNOWN"
    else:
        color = (0, 255, 0)       # Green - Known real person
        status = "VERIFIED"

    # Bounding box
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

    # Background label
    label = f"{name} ({confidence:.0%})" if name != "Unknown" else name
    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
    cv2.rectangle(frame, (left, bottom), (left + label_size[0] + 10, bottom + 25), color, -1)
    cv2.putText(frame, label, (left + 5, bottom + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # Status badge
    badge_color = (0, 255, 0) if is_real else (0, 0, 255)
    cv2.rectangle(frame, (left, top - 30), (left + 180, top), badge_color, -1)
    cv2.putText(frame, f"{status} {liveness_score:.0%}", (left + 3, top - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def draw_hud(frame, frame_count):
    """Draw heads-up display info."""
    h, w = frame.shape[:2]

    # Semi-transparent overlay for HUD
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 45), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    cv2.putText(frame, "Real-Time Face Recognition + Anti-Spoofing",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Frame: {frame_count}  |  Q=Quit  R=Register",
                (w - 320, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)


if __name__ == "__main__":
    main()
