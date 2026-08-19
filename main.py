import os
import cv2
import numpy as np

from datetime import datetime

from pymongo import MongoClient
from pymongo.errors import PyMongoError, DuplicateKeyError

from insightface.app import FaceAnalysis


def load_local_env_file(env_path):
    """Load simple KEY=VALUE entries without overriding real environment values."""
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            if key and key not in os.environ:
                os.environ[key] = value


# ============================================================
# 1. MONGODB CONNECTION
# ============================================================

project_dir = os.path.dirname(os.path.abspath(__file__))
load_local_env_file(os.path.join(project_dir, ".env"))

mongo_url = os.getenv("mongo_uri") or os.getenv("mongo_url")

if not mongo_url:
    print("[ERROR] MongoDB connection string not found!")
    print("[ERROR] Please set 'mongo_uri' in .env or an environment variable.")
    exit(1)


try:

    # Connect to MongoDB
    client = MongoClient(
        mongo_url,
        serverSelectionTimeoutMS=5000
    )

    # Test connection
    client.admin.command("ping")

    print("[SUCCESS] Connected to MongoDB successfully!")

except PyMongoError as err:

    print("[ERROR] MongoDB connection failed:")
    print(err)

    exit(1)


# ============================================================
# 2. DATABASE AND COLLECTION
# ============================================================

db = client["attendance_system"]

attendance_collection = db["attendance"]


print("---------------------------------------")
print("[INFO] Database:", db.name)
print("[INFO] Collection:", attendance_collection.name)

try:

    existing_records = attendance_collection.count_documents({})

    print(
        "[INFO] Existing records:",
        existing_records
    )

except PyMongoError as err:

    print("[ERROR] Could not read collection:")
    print(err)


# ============================================================
# 3. UNIQUE INDEX
# ============================================================

try:

    attendance_collection.create_index(
        [
            ("name", 1),
            ("date", 1)
        ],
        unique=True
    )

    print(
        "[SUCCESS] Unique attendance index created."
    )

except PyMongoError as err:

    print(
        "[ERROR] Could not create index:",
        err
    )


# ============================================================
# 4. MARK ATTENDANCE
# ============================================================

def mark_attendance(name):

    today = datetime.now().strftime("%Y-%m-%d")

    now_time = datetime.now().strftime("%H:%M:%S")

    current_timestamp = datetime.now()


    # ----------------------------------------
    # Attendance record
    # ----------------------------------------

    record = {

        "name": name,

        "date": today,

        "time": now_time,

        "timestamp": current_timestamp,

        "status": "Present"

    }


    try:

        # ------------------------------------
        # Insert into MongoDB
        # ------------------------------------

        result = attendance_collection.insert_one(
            record
        )


        # ------------------------------------
        # MongoDB successfully accepted it
        # ------------------------------------

        print()
        print("=======================================")
        print("[SUCCESS] ATTENDANCE STORED")
        print("=======================================")

        print("Name:", name)

        print("Date:", today)

        print("Time:", now_time)

        print(
            "MongoDB Document ID:",
            result.inserted_id
        )

        print("=======================================")
        print()


        # ------------------------------------
        # Verify the document
        # ------------------------------------

        saved_record = attendance_collection.find_one(
            {
                "_id": result.inserted_id
            }
        )


        if saved_record:

            print(
                "[VERIFIED] MongoDB returned the stored document."
            )

            print(
                "[VERIFIED DATA]",
                saved_record
            )

        else:

            print(
                "[WARNING] Document was inserted but "
                "could not be retrieved."
            )


    except DuplicateKeyError:

        print(
            f"[INFO] {name} is already marked "
            f"present today ({today})."
        )


    except PyMongoError as err:

        print(
            "[ERROR] MongoDB write failed:"
        )

        print(err)


# ============================================================
# 5. INSIGHTFACE INITIALIZATION
# ============================================================

print()
print("[INFO] Initializing InsightFace model engine...")


app = FaceAnalysis(

    name="buffalo_l",

    providers=[
        "CPUExecutionProvider"
    ]

)


app.prepare(

    ctx_id=0,

    det_size=(640, 640)

)


print(
    "[SUCCESS] InsightFace model initialized."
)


# ============================================================
# 6. COSINE SIMILARITY
# ============================================================

def cosine_similarity(
    emb1,
    emb2
):

    denominator = (

        np.linalg.norm(emb1)
        *
        np.linalg.norm(emb2)

    )


    if denominator == 0:

        return 0


    return np.dot(
        emb1,
        emb2
    ) / denominator


# ============================================================
# 7. LOAD REGISTERED FACES
# ============================================================

known_embeddings = []

known_names = []

faces_dir = os.path.join(project_dir, "faces")


print()
print("[INFO] Encoding faces from directory...")


if os.path.exists(faces_dir):


    for filename in os.listdir(faces_dir):


        # ----------------------------------------
        # Only process image files
        # ----------------------------------------

        if not filename.lower().endswith(
            (
                ".jpg",
                ".jpeg",
                ".png"
            )
        ):

            continue


        # ----------------------------------------
        # Image path
        # ----------------------------------------

        path = os.path.join(
            faces_dir,
            filename
        )


        # ----------------------------------------
        # Read image
        # ----------------------------------------

        img = cv2.imread(path)


        if img is None:

            print(
                f"[WARNING] Could not read: {filename}"
            )

            continue


        # ----------------------------------------
        # Detect face
        # ----------------------------------------

        faces = app.get(img)


        if len(faces) == 0:

            print(
                f"[WARNING] No face detected in: {filename}"
            )

            continue


        # ----------------------------------------
        # Take first detected face
        # ----------------------------------------

        embedding = faces[0].embedding


        known_embeddings.append(
            embedding
        )


        # ----------------------------------------
        # Filename becomes person's name
        # ----------------------------------------

        name = os.path.splitext(
            filename
        )[0]


        known_names.append(
            name
        )


        print(
            f" -> Enrolled profile: {name}"
        )


else:

    print(
        f"[ERROR] Directory '{faces_dir}' not found!"
    )

    print(
        "Create a 'faces' folder and add student images."
    )



print()
print(
    "[INFO] Total enrolled faces:",
    len(known_names)
)

print(
    "[INFO] Registered students:",
    known_names
)


# ============================================================
# 8. CAMERA
# ============================================================

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    print(
        "[ERROR] Webcam could not be accessed."
    )

    client.close()

    exit(1)


print()
print(
    "[SUCCESS] Camera opened successfully!"
)

print(
    "[INFO] Starting video stream..."
)

print(
    "[INFO] Press Q to quit."
)


# ============================================================
# 9. MAIN RECOGNITION LOOP
# ============================================================

while cap.isOpened():


    # ----------------------------------------
    # Capture frame
    # ----------------------------------------

    success, frame = cap.read()


    if not success:

        print(
            "[ERROR] Failed to read camera frame."
        )

        break


    # ----------------------------------------
    # Detect faces
    # ----------------------------------------

    faces = app.get(frame)


    # ----------------------------------------
    # Process each detected face
    # ----------------------------------------

    for face in faces:


        # ------------------------------------
        # Bounding box
        # ------------------------------------

        bbox = face.bbox.astype(int)


        left = bbox[0]

        top = bbox[1]

        right = bbox[2]

        bottom = bbox[3]


        # ------------------------------------
        # Current face embedding
        # ------------------------------------

        current_embedding = face.embedding


        name = "Unknown"

        max_similarity = -1.0


        # ====================================
        # COMPARE WITH REGISTERED FACES
        # ====================================

        if len(known_embeddings) > 0:


            similarities = []


            for known_embedding in known_embeddings:


                similarity = cosine_similarity(

                    current_embedding,

                    known_embedding

                )


                similarities.append(
                    similarity
                )


            # --------------------------------
            # Find best match
            # --------------------------------

            best_match_index = np.argmax(
                similarities
            )


            max_similarity = similarities[
                best_match_index
            ]


            best_name = known_names[
                best_match_index
            ]


            # --------------------------------
            # Debug information
            # --------------------------------

            print(
                f"[MATCH] "
                f"Best: {best_name} "
                f"| Similarity: {max_similarity:.3f}"
            )


            # =================================
            # RECOGNITION THRESHOLD
            # =================================

            if max_similarity > 0.45:


                name = best_name


                # -----------------------------
                # Mark attendance
                # -----------------------------

                mark_attendance(
                    name
                )


        # ====================================
        # DRAW RESULT ON CAMERA
        # ====================================


        if name != "Unknown":

            color = (
                0,
                255,
                0
            )

            label = (
                f"{name} "
                f"({max_similarity:.2f})"
            )

        else:

            color = (
                0,
                0,
                255
            )

            label = "Unknown"


        # ------------------------------------
        # Face rectangle
        # ------------------------------------

        cv2.rectangle(

            frame,

            (left, top),

            (right, bottom),

            color,

            2

        )


        # ------------------------------------
        # Label background
        # ------------------------------------

        cv2.rectangle(

            frame,

            (
                left,
                bottom - 35
            ),

            (
                right,
                bottom
            ),

            color,

            cv2.FILLED

        )


        # ------------------------------------
        # Label text
        # ------------------------------------

        cv2.putText(

            frame,

            label,

            (
                left + 6,
                bottom - 8
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (
                255,
                255,
                255
            ),

            2

        )


    # ========================================
    # SHOW CAMERA
    # ========================================

    cv2.imshow(

        "InsightFace Attendance Tracker",

        frame

    )


    # ========================================
    # EXIT
    # ========================================

    key = cv2.waitKey(1) & 0xFF


    if key == ord("q"):

        print(
            "[INFO] Q pressed. Stopping camera..."
        )

        break


# ============================================================
# 10. CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

client.close()


print()
print(
    "[INFO] Webcam released."
)

print(
    "[INFO] MongoDB connection closed."
)

print(
    "[INFO] Program terminated successfully."
)