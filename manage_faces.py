"""
Face Management CLI
===================
Command-line tool for managing registered faces.

Usage:
    python manage_faces.py list
    python manage_faces.py add --name "John" --image path/to/photo.jpg
    python manage_faces.py delete --name "John"
    python manage_faces.py export --output faces_backup.json
    python manage_faces.py import --input faces_backup.json
    python manage_faces.py stats
"""

import argparse
import sys
import cv2
import face_recognition
from tabulate import tabulate
from utils.database import FaceDatabase
from utils.logger import setup_logger

logger = setup_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Face Database Management")
    subparsers = parser.add_subparsers(dest="command")

    # List command
    subparsers.add_parser("list", help="List all registered faces")

    # Add command
    add_parser = subparsers.add_parser("add", help="Add face from image file")
    add_parser.add_argument("--name", required=True, help="Person's name")
    add_parser.add_argument("--image", required=True, help="Path to image file")

    # Delete command
    del_parser = subparsers.add_parser("delete", help="Delete a registered face")
    del_parser.add_argument("--name", required=True, help="Name to delete")

    # Export command
    exp_parser = subparsers.add_parser("export", help="Export database to JSON")
    exp_parser.add_argument("--output", default="faces_backup.json")

    # Import command
    imp_parser = subparsers.add_parser("import", help="Import faces from JSON")
    imp_parser.add_argument("--input", required=True)

    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show recognition stats")
    stats_parser.add_argument("--hours", type=int, default=24)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    db = FaceDatabase()

    if args.command == "list":
        cmd_list(db)

    elif args.command == "add":
        cmd_add(db, args.name, args.image)

    elif args.command == "delete":
        cmd_delete(db, args.name)

    elif args.command == "export":
        db.export_faces(args.output)
        print(f"✓ Exported to {args.output}")

    elif args.command == "import":
        count = db.import_faces(args.input)
        print(f"✓ Imported {count} face(s)")

    elif args.command == "stats":
        cmd_stats(db, args.hours)


def cmd_list(db: FaceDatabase):
    faces = db.list_faces()
    if not faces:
        print("No faces registered.")
        return

    headers = ["Name", "Registered", "Last Seen", "Times Recognized"]
    rows = []
    for name, reg, last, count in faces:
        rows.append([
            name,
            reg[:19] if reg else "-",
            last[:19] if last else "Never",
            count
        ])
    print(f"\n{'='*60}")
    print(f"  Registered Faces: {len(faces)}")
    print(f"{'='*60}")
    print(tabulate(rows, headers=headers, tablefmt="grid"))


def cmd_add(db: FaceDatabase, name: str, image_path: str):
    print(f"Loading image: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"✗ Error: Cannot load image from {image_path}")
        sys.exit(1)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb)

    if not locations:
        print("✗ No face detected in image")
        sys.exit(1)

    if len(locations) > 1:
        print(f"✗ Multiple faces detected ({len(locations)}). Use a single-face image.")
        sys.exit(1)

    encoding = face_recognition.face_encodings(rgb, locations)[0]
    db.add_face(name, encoding.tolist())
    print(f"✓ Registered '{name}' from {image_path}")


def cmd_delete(db: FaceDatabase, name: str):
    confirm = input(f"Delete all faces for '{name}'? (yes/no): ")
    if confirm.lower() == "yes":
        count = db.delete_face(name)
        print(f"✓ Deleted {count} face(s) for '{name}'")
    else:
        print("Cancelled.")


def cmd_stats(db: FaceDatabase, hours: int):
    stats = db.get_recognition_stats(hours)
    if not stats:
        print(f"No recognition events in the last {hours} hours.")
        return

    headers = ["Name", "Total", "Avg Confidence", "Real", "Spoofs"]
    rows = [
        [name, d["total"], f"{d['avg_confidence']:.1%}",
         d["real_count"], d["spoof_count"]]
        for name, d in stats.items()
    ]
    print(f"\nRecognition Stats (Last {hours}h)")
    print(tabulate(rows, headers=headers, tablefmt="grid"))


if __name__ == "__main__":
    main()
