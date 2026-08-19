# Face Attendance Tracker

A local face-recognition attendance tracker using OpenCV, InsightFace, and MongoDB Atlas.

## Requirements

- Python 3.10 or newer
- A working webcam
- A MongoDB Atlas database and connection string
- Windows users may need the Microsoft Visual C++ Redistributable for InsightFace dependencies 

## Setup

Create a virtual environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create a local `.env` file from `.env.example` and set your MongoDB URI:

```dotenv
mongo_uri=mongodb+srv://<username>:<password>@<cluster-host>/?appName=<app-name>
```

Do not commit `.env`. The application also accepts `mongo_url` for compatibility with older local configuration.

Add enrolled images to `faces/` using `.jpg`, `.jpeg`, or `.png` files. The filename becomes the person's name, for example `Anokh.jpg`.

Run the application from the project directory:

```powershell
python main.py
```

Press `Q` in the camera window to stop the application.

## Security and privacy

The MongoDB URI and face images are intentionally ignored by Git because they contain secrets and biometric data. Configure MongoDB Atlas network access and database permissions for the environment where the application runs. If a real URI has been exposed, rotate its password before publishing the repository.

## Repository contents

- `main.py`: camera, face matching, and attendance storage logic
- `.env.example`: safe configuration template
- `requirements.txt`: Python dependencies
- `faces/`: local enrollment images, excluded from Git
