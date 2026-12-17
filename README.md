# GRIN_image_renamer
A simple utility for renaming image files to upload on USDA-ARS GRIN Global


## Authentication
The web version of this app requires users to sign in using a valid [ORCiD](https://orcid.org/). This adds an extra layer of security and also helps Breeding Insight track usage.

Any ORCID iD is accepted, and sign-ins are written to the app's log.

## Deploying your own version

The app won't start unless ORCiD authentication is either configured or turned off, using these environment variables:

| Variable | Purpose |
|---|---|
| `ORCID_CLIENT_ID`, `ORCID_CLIENT_SECRET` | Credentials of your ORCID API application. Add `<app address>/auth/callback` to its redirect URIs. |
| `SECRET_KEY` | Long random string that signs the session cookie, e.g. from `python -c "import secrets; print(secrets.token_hex(32))"`. Keep it the same across restarts and instances, or users are signed out. |
| `PUBLIC_URL` | Address users visit, e.g. `https://renamer.example.org`. Needed behind a proxy that handles HTTPS, such as Cloud Run. |
| `ORCID_BASE_URL` | Optional. Set to `https://sandbox.orcid.org` to test with ORCID's sandbox, which needs its own credentials. |
| `BYPASS_ORCID_AUTH` | Set to `true` to run without sign-in, for local use. |

To run locally without sign-in:
```
pip install -r requirements.txt
BYPASS_ORCID_AUTH=true python app.py
```

## Session timeout
After 10 minutes without activity, the page asks whether the user is still working. If nobody answers within 5 minutes, the session ends and the page disconnects, so Cloud Run can scale to zero. Running uploads and detection count as activity.

To change the times, edit `IDLE_WARNING_SECONDS` and `IDLE_GRACE_SECONDS` in `app.py`. The pop-up itself is in `session_timeout.html`.

## Model
The app runs `qr_yolo26m_0.onnx`, an ONNX export of the YOLO model `qr_yolo26m_0.pt`, with ONNX Runtime on the CPU. Neither PyTorch nor Ultralytics is needed to run the app.

After retraining, export the new model again. This needs Ultralytics, which installs PyTorch:
```
pip install ultralytics
python -c "from ultralytics import YOLO; YOLO('qr_yolo26m_0.pt').export(format='onnx', imgsz=640, dynamic=True)"
```
Keep `dynamic=True`: it lets the model take non-square inputs, which is about 30% faster for 3:2 photos.
