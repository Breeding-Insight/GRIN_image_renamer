import asyncio
import glob
import hashlib
import html
import io
import os
import tempfile
import threading
import shutil
import re
import time
import logging
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import gradio as gr
import onnxruntime
import pandas as pd
import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from gradio.utils import get_upload_folder
from PIL import Image, ImageOps

import auth
from detector import Detector


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("grin")
logging.getLogger("httpx").setLevel(logging.WARNING)  # hide Gradio's telemetry/version-check requests

MODEL_PATH = "qr_yolo26m_0.onnx"
# Inside Gradio's own folder, so Gradio serves previews and zips from here instead of copying them first
os.makedirs(get_upload_folder(), exist_ok=True)
SESSIONS_DIR = tempfile.mkdtemp(prefix="grin_sessions_", dir=get_upload_folder())
SESSION_IDLE_SECONDS = 60 * 60  # uploads are deleted this long after their session ends

# Without activity, the page asks whether the user is still working, then ends the session
# after the grace period. See session_timeout.html.
IDLE_WARNING_SECONDS = 10 * 60
IDLE_GRACE_SECONDS = 5 * 60
# Each keep-alive connection ends before Cloud Run's default 5 minute request timeout; the page then opens another
KEEPALIVE_SECONDS = 4 * 60
KEEPALIVE_PING_SECONDS = 15
PREVIEW_MAX_SIZE = 1280
BI_TEAL = "#007680"
BI_TEAL_HOVER = "#00646d"
FONT_HEAD = '<link href="https://fonts.googleapis.com/css2?family=Montserrat:wght@700&display=swap" rel="stylesheet">'
with open("session_timeout.html") as f:
    PAGE_HEAD = FONT_HEAD + f.read()

# Widths in pixels of the settings columns, left to right. Each accordion is made just wide enough for its columns.
FILENAME_COLUMNS = [200, 230, 200, 200, 200]
DOWNLOAD_COLUMNS = [400, 400]


def _accordion_width(columns):
    """Columns, the 16px gaps between them, and the accordion's padding (24px) and border (1px) on both sides."""
    return sum(columns) + 16 * (len(columns) - 1) + 2 * (24 + 1)


# bunch of custom CSS to adjust UI appearance
css = f"""
#filename-settings {{ max-width: {_accordion_width(FILENAME_COLUMNS)}px; }}
#download-settings {{ max-width: {_accordion_width(DOWNLOAD_COLUMNS)}px; }}
""" + """
.vertical-radio .wrap { flex-direction: column; }
.vertical-radio label span { font-size: 0.9375rem; }
.label-wrap span { font-size: 1.8rem; }
.spaced { margin-top: 2.5rem; }
/* Titles and descriptions of all settings boxes */
.vertical-radio, .setting-text { --block-info-text-color: #52525b; }
.vertical-radio [data-testid="block-info"],
.setting-text [data-testid="block-info"] { font-size: 1.3rem; color: #3f3f46; }
/* Gradio applies this twice, to the box and to the text inside it */
.info-pane { padding: 1.125rem 1rem; }
.info-pane h2 { font-size: 20px; margin-bottom: 8px; }
.info-pane h2:not(:first-child) { margin-top: 16px; }
.upload-count p { font-size: 20px; line-height: 1.3; font-weight: 600; }
/* Table rows, including the box shown while editing a filename */
.body-cell, .body-cell :is(.text, textarea) { font-size: 12px !important; }
/* Wrap long table headers instead of cutting them off */
.header-cell .text {
    font-size: 14px;
    line-height: 1.25;
    text-align: left;
    white-space: normal !important;
}
/* "- or -" in the upload box: Gradio's default grey is too pale to read easily */
.or { color: #52525b !important; }
.app-title h1 {
    font-family: "Montserrat", sans-serif;
    font-weight: 700;
    text-transform: uppercase;
    font-size: 3rem;
    color: #007680;
}
.block.padded-accordion { padding: 24px; width: 100%; margin-left: 0; }
.centered-row { justify-content: center; }
#detect-progress .progress-bar-wrap { height: 1.5rem; }
#detect-progress .progress-level-inner { margin: 0.75rem auto; }
#detect-progress .meta-text,
#detect-progress .meta-text-center {
    position: static;
    transform: none;
    order: 1;
    margin-top: 0.5rem;
}
/* The shadow, clipped at the top, extends the block to the sides and bottom of the page */
.brand-footer {
    margin-top: 3rem;
    padding: 3rem 1rem 2rem;
    background: #0C3237;
    box-shadow: 0 0 0 100vmax #0C3237;
    clip-path: inset(0 -100vmax -100vmax);
    text-align: center;
}
.brand-footer .logos {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 1.75rem 3rem;
    margin-bottom: 2rem;
}
.brand-footer .logos img { height: 44px; width: auto; margin: 0; }
.brand-footer .logos img.logo-bi { height: 56px; }
.brand-footer p { max-width: 70ch; margin: 0 auto 1.5rem; color: white; }
"""

# Let browsers load the footer logos
gr.set_static_paths("assets")
FOOTER_HTML = """
<footer class="brand-footer">
<div class="logos">
    <img class="logo-bi" src="/gradio_api/file=assets/footer-bi-white.png" alt="Breeding Insight">
    <img src="/gradio_api/file=assets/footer-usda-ars-white.png" alt="USDA Agricultural Research Service">
    <img src="/gradio_api/file=assets/footer-uf-ifas-white.svg" alt="University of Florida IFAS">
    <img src="/gradio_api/file=assets/footer-cornell-white.png" alt="Cornell University">
</div>
<p>Breeding Insight is funded by the U.S. Department of Agriculture (USDA) Agricultural Research Service (ARS)
through University of Florida/IFAS. Formerly at Cornell University.</p>
<p>&copy; 2026 Breeding Insight</p>
</footer>
"""

bi_theme = gr.themes.Default(
    font=gr.themes.GoogleFont("Lato"),
    primary_hue="teal",
    text_size="lg",
    ).set(
    body_background_fill="#f4f6f9",
    button_primary_background_fill=BI_TEAL,
    button_primary_background_fill_hover=BI_TEAL_HOVER,
    button_primary_border_color=BI_TEAL,
    button_primary_border_color_hover=BI_TEAL_HOVER,
    button_primary_text_color="white",
    )

# Gradio has no light-only option, so copy every light-mode theme value onto
# its *_dark counterpart to enforce light mode color theming
bi_theme.set(**{
    name: getattr(bi_theme, name.removesuffix("_dark"))
    for name in vars(bi_theme)
    if name.endswith("_dark")
})

# create a separator dictionary that we can reuse
# instead of hard-coding choices into gr.Radio elements
SEPARATORS = [{"string":"_",
               "label":"Underscore ( _ )"},
               {"string":"-",
               "label":"Hyphen ( - )"},
               {"string":" ",
               "label":"Space"},
               {"string":"",
                "label":"None"},
               {"string":"custom",
               "label":"Custom"}]

KEEP_EXTENSION = "Keep existing extensions"
EXTENSIONS = [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"]
PIL_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}

TABLE_COLUMNS = ["Original filename", "QRs\ndetected", "QRs\nparsed", "Parsed text", "New filename"]


def toggle_custom(choice):
    return gr.Textbox(visible=(choice == "Custom"))


def toggle_custom_sep(index):
    return gr.Textbox(visible=(index is not None and SEPARATORS[index]["label"] == "Custom"))


def _resolve_affix(choice, custom_text, original_stem):
    """Return the prefix/suffix string for the selected Radio option."""
    if choice == "Custom":
        return custom_text or ""
    if choice == "Current filename":
        return original_stem
    return ""


def _resolve_separator(index, custom_text, default="_"):
    if index is None:
        return default
    entry = SEPARATORS[index]
    if entry["label"] == "Custom":
        return custom_text or ""
    return entry["string"]


def _session_dir(request):
    """Return this browser session's private folder, creating it if needed and marking it as in use.

    Keeps users from seeing or overwriting each other's images when filenames match.
    """
    key = hashlib.sha256(f"{request.username}|{request.session_hash}".encode()).hexdigest()
    session_dir = os.path.join(SESSIONS_DIR, key)
    for subdir in ("uploads", "previews"):
        os.makedirs(os.path.join(session_dir, subdir), exist_ok=True)
    os.utime(session_dir)
    return session_dir


def _upload_path(session_dir, filename):
    # basename() because table contents come back from the browser and can't be trusted as paths
    return os.path.join(session_dir, "uploads", os.path.basename(filename))


def _uploads_expired(session_dir, df):
    """Warn and return True if any of the table's images have been deleted since they were uploaded."""
    if all(os.path.exists(_upload_path(session_dir, str(f))) for f in df["Original filename"]):
        return False
    gr.Warning("Your images are no longer on the server. Please upload them again.")
    return True


def start_session(request: gr.Request):
    """Settings for startSession() in session_timeout.html."""
    return {"key": os.path.basename(_session_dir(request)),
            "idle_seconds": IDLE_WARNING_SECONDS,
            "grace_seconds": IDLE_GRACE_SECONDS}


async def keepalive(key: str, request: Request):
    """Hold a connection open while a page is in use, and keep its session's folder from being deleted."""
    if auth.current_user(request) is None:
        raise HTTPException(401)
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise HTTPException(404)
    session_dir = os.path.join(SESSIONS_DIR, key)

    async def pings():
        yield "retry: 1000\n\n"  # how long the browser waits before reconnecting, in ms
        for _ in range(KEEPALIVE_SECONDS // KEEPALIVE_PING_SECONDS):
            if os.path.exists(session_dir):
                os.utime(session_dir)
            yield ": ping\n\n"
            await asyncio.sleep(KEEPALIVE_PING_SECONDS)

    return StreamingResponse(pings(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


def _delete_idle_sessions():
    """Delete the folders of sessions that have been idle for too long."""
    for entry in os.scandir(SESSIONS_DIR):
        if time.time() - entry.stat().st_mtime > SESSION_IDLE_SECONDS:
            shutil.rmtree(entry.path, ignore_errors=True)


def _session_cleanup_loop():
    while True:
        time.sleep(60)
        try:
            _delete_idle_sessions()
        except OSError:
            log.exception("Session cleanup failed")


def _preview_file(session_dir, filename):
    return os.path.join(session_dir, "previews", f"{os.path.basename(filename)}.jpg")


def _preview_path(session_dir, filename):
    """Return a cached, downsized JPEG preview of an uploaded image, creating it on first use.

    Detection also saves previews, so after a run this is usually instant.
    """
    preview = _preview_file(session_dir, filename)
    if not os.path.exists(preview):
        with Image.open(_upload_path(session_dir, filename)) as img:
            # draft() lets JPEGs decode directly at reduced scale, which is much faster
            img.draft("RGB", (PREVIEW_MAX_SIZE, PREVIEW_MAX_SIZE))
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((PREVIEW_MAX_SIZE, PREVIEW_MAX_SIZE))
            img.save(preview, "JPEG", quality=85)
    return preview


def handle_upload(files, request: gr.Request):
    """Add uploaded files to the session's folder; return dataframe + first image preview."""
    if not files:
        empty_df = pd.DataFrame(columns=TABLE_COLUMNS)
        return gr.update(value=empty_df, visible=False), gr.update(value=None, visible=False), None, "0 image(s) uploaded", {}

    session_dir = _session_dir(request)
    rows = []
    for f in sorted(files, key=lambda x: os.path.basename(x)):
        basename = os.path.basename(f)
        dest = _upload_path(session_dir, basename)
        if os.path.exists(dest):
            os.remove(dest)
        try:
            # A link avoids a second copy of each image in /tmp, which Cloud Run holds in memory
            os.link(f, dest)
        except OSError:
            shutil.copy2(f, dest)
        # drop any stale preview from an earlier upload with the same filename
        stale_preview = _preview_file(session_dir, basename)
        if os.path.exists(stale_preview):
            os.remove(stale_preview)
        rows.append({"Original filename": basename, "QRs\ndetected": "", "QRs\nparsed": "",
                     "Parsed text": "", "New filename": ""})

    df = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    first_image = _preview_path(session_dir, df.iloc[0]["Original filename"])
    count_text = f"{len(df)} image(s) uploaded"
    return gr.update(value=df, visible=True), gr.update(value=first_image, visible=True), None, count_text, {}


def preview_selected(evt: gr.SelectData, df, request: gr.Request):
    """Show the image for the clicked row."""
    if df is None or df.empty:
        return None
    row_idx = evt.index[0]
    filename = df.iloc[row_idx]["Original filename"]
    session_dir = _session_dir(request)
    if os.path.exists(_upload_path(session_dir, filename)):
        return _preview_path(session_dir, filename)
    return None


def run_pipeline(df, prefix_choice, custom_prefix, split_index, custom_split, sep_index, custom_sep,
                 suffix_choice, custom_suffix, extension_choice, request: gr.Request,
                 progress=gr.Progress(track_tqdm=False)):
    """Find and read the Aztec codes in every uploaded image, several images at a time."""
    if df is None or df.empty:
        gr.Info("No images to process. Upload images first.")
        return df, {}

    filenames = df["Original filename"].tolist()
    session_dir = _session_dir(request)
    if _uploads_expired(session_dir, df):
        return df, {}

    run_start = time.perf_counter()
    futures = {
        POOL.submit(DETECTOR.process, _upload_path(session_dir, f), _preview_file(session_dir, f),
                    PREVIEW_MAX_SIZE): f
        for f in filenames
    }
    results = {}
    failed = 0
    for future in progress.tqdm(as_completed(futures), total=len(futures), desc="Running detection"):
        filename = futures[future]
        os.utime(session_dir)  # a long run still counts as activity
        try:
            result = future.result()
        except Exception:
            log.exception("Could not process %s", filename)
            failed += 1
            continue
        results[filename] = result
        t = result.timings_ms
        log.info("%s | %dx%d | open %.0fms | model %.0fms | decode %.0fms (%d codes, %d retries) | preview %.0fms",
                 filename, result.width, result.height, t["open"], t["model"], t["decode"],
                 result.codes_found, result.retries, t.get("preview", 0))
    log.info("Detection run: %d images in %.1fs, %d at a time", len(filenames), time.perf_counter() - run_start,
             WORKERS)

    qr_counts = [results[f].codes_found if f in results else 0 for f in filenames]
    parsed_qr_counts = [len(results[f].texts) if f in results else 0 for f in filenames]
    # When several codes are read, keep the longest text
    parsed_text = [max(results[f].texts, key=len) if f in results and results[f].texts else "" for f in filenames]
    df["QRs\ndetected"] = qr_counts
    df["QRs\nparsed"] = parsed_qr_counts
    # Only show the parsed text when it's unambiguous (exactly one QR read).
    df["Parsed text"] = [t if n == 1 else "" for t, n in zip(parsed_text, parsed_qr_counts)]
    raw_qr = dict(zip(filenames, parsed_text))
    df = update_filenames(df, raw_qr, prefix_choice, custom_prefix, split_index, custom_split,
                          sep_index, custom_sep, suffix_choice, custom_suffix, extension_choice)
    if failed:
        gr.Warning(f"{failed} image(s) could not be read. Check that they are valid image files.")
    gr.Info("Detection finished!")
    return df, raw_qr


def _format_name_from_qr(raw_text, splitchar, separator):
    """Split QR text on the user-selected split string and join with user-selected separator."""
    if raw_text is None:
        return ""
    text = str(raw_text).strip()
    if not text:
        return ""
    # An empty split string (the "None" option) means don't split at all.
    parts = [p for p in text.split(splitchar) if p] if splitchar else [text]
    joined = separator.join(parts).strip()
    # Keep names filesystem-safe.
    return re.sub(r"[\\/:*?\"<>|]+", "", joined).strip(" .")


def _build_new_name(raw_text, original, prefix_choice, custom_prefix, splitchar, sep, suffix_choice,
                    custom_suffix, extension_choice):
    body = _format_name_from_qr(raw_text, splitchar, sep)
    if not body:
        return ""
    stem, original_ext = os.path.splitext(original)
    name = (_resolve_affix(prefix_choice, custom_prefix, stem)
            + body
            + _resolve_affix(suffix_choice, custom_suffix, stem))
    name = re.sub(r"[\\/:*?\"<>|]+", "", name).strip(" .")
    ext = extension_choice if extension_choice in EXTENSIONS else original_ext
    return f"{name}{ext}"


def update_filenames(df, raw_qr, prefix_choice, custom_prefix, split_index, custom_split,
                     sep_index, custom_sep, suffix_choice, custom_suffix, extension_choice):
    """Rebuild the New filename column from the raw QR text and current settings."""
    if df is None or df.empty:
        return df
    raw_qr = raw_qr or {}
    splitchar = _resolve_separator(split_index, custom_split, default=" ")
    sep = _resolve_separator(sep_index, custom_sep)
    df["New filename"] = [
        _build_new_name(raw_qr.get(f, ""), f, prefix_choice, custom_prefix, splitchar, sep,
                        suffix_choice, custom_suffix, extension_choice)
        for f in df["Original filename"]
    ]
    return df


def _dedupe_filename(filename, used_names):
    """Ensure duplicate names are made unique with a numeric suffix."""
    stem, ext = os.path.splitext(filename)
    candidate = filename
    counter = 2
    while candidate in used_names:
        candidate = f"{stem}_{counter}{ext}"
        counter += 1
    used_names.add(candidate)
    return candidate


def download_renamed(df, include_mode, zip_name, request: gr.Request):
    if df is None or df.empty:
        gr.Warning("No files are available to download.")
        return None

    session_dir = _session_dir(request)
    if _uploads_expired(session_dir, df):
        return None

    include_unparsed = include_mode == "Include images with no parsed QR"

    zip_stem = str(zip_name or "").strip()
    if zip_stem.lower().endswith(".zip"):
        zip_stem = zip_stem[:-4]
    zip_stem = re.sub(r"[\\/:*?\"<>|]+", "", zip_stem).strip(" .") or "renamed_images"

    start = time.perf_counter()
    for old_run_dir in glob.glob(os.path.join(session_dir, "renamed_*")):
        shutil.rmtree(old_run_dir, ignore_errors=True)
    run_dir = tempfile.mkdtemp(prefix="renamed_", dir=session_dir)
    zip_path = os.path.join(run_dir, f"{zip_stem}.zip")
    # Images are already compressed, so storing them as-is is much faster and barely larger
    archive = zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED)

    copied = 0
    skipped = 0
    used_names = set()

    for _, row in df.iterrows():
        original = str(row.get("Original filename", "")).strip()
        if not original:
            continue

        source = _upload_path(session_dir, original)
        if not os.path.exists(source):
            continue

        new_name_raw = row.get("New filename", "")
        if pd.isna(new_name_raw):
            new_name_raw = ""

        ext = os.path.splitext(original)[1]
        new_name = re.sub(r"[\\/:*?\"<>|]+", "", str(new_name_raw)).strip(" .")

        if not new_name:
            if not include_unparsed:
                skipped += 1
                continue
            new_name = original
        elif os.path.splitext(new_name)[1] not in EXTENSIONS:
            # Append rather than replace, so dots in QR text aren't treated as extensions.
            new_name = f"{new_name}{ext}"

        final_name = _dedupe_filename(new_name, used_names)
        target_format = PIL_FORMATS.get(os.path.splitext(final_name)[1].lower())
        with Image.open(source) as img:  # reads only the header, unless the format must change
            if target_format is None or img.format == target_format:
                # Not archive.write(): it copies in 8 KB pieces, which is very slow on Cloud Run
                with open(source, "rb") as f:
                    archive.writestr(zipfile.ZipInfo.from_file(source, final_name), f.read())
            else:
                save_kwargs = {}
                if "exif" in img.info:
                    save_kwargs["exif"] = img.info["exif"]
                if target_format == "JPEG":
                    img = img.convert("RGB")
                    save_kwargs["quality"] = 95
                converted = io.BytesIO()
                img.save(converted, format=target_format, **save_kwargs)
                archive.writestr(final_name, converted.getvalue())
        copied += 1
    archive.close()

    if copied == 0:
        shutil.rmtree(run_dir, ignore_errors=True)
        gr.Warning("No files matched your download settings.")
        return None

    log.info("Download: %d images, %.0f MB zipped in %.1fs", copied, os.path.getsize(zip_path) / 1e6,
             time.perf_counter() - start)
    gr.Info(f"Prepared {copied} file(s) for download ({skipped} skipped).")
    return gr.update(value=zip_path, visible=True)


def _read_cgroup_file(*paths):
    """Return the first readable cgroup value, or None (no cgroup, or no limit set)."""
    for path in paths:
        try:
            with open(path) as f:
                value = f.read().strip()
        except OSError:
            continue
        if value.isdigit():
            return int(value)
    return None


def _available_cores():
    """CPU cores the app may use: the affinity mask, capped by any container CPU quota."""
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            cores = min(cores, max(1, round(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return cores


def _available_memory_bytes():
    """Physical memory, capped by any container memory limit."""
    total = psutil.virtual_memory().total
    limit = _read_cgroup_file("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")
    return min(total, limit) if limit else total


def show_system_info():
    """Pop up a toast with the resources the app can use; Gradio auto-dismisses it after 10 seconds."""
    memory_gb = _available_memory_bytes() / 1024 ** 3
    gr.Info(
        f"CPU cores available: {_available_cores()} | "
        f"Memory available: {memory_gb:.1f} GB | "
        f"Images processed at once: {WORKERS}",
        title="System resources",
        duration=10,
    )


def show_signed_in_user(request: gr.Request):
    """Show who is signed in, with a sign-out link."""
    if auth.BYPASS_ORCID_AUTH:
        return ""
    orcid_id = html.escape(request.username)
    name = html.escape(request.request.session.get("user_name") or orcid_id)
    return (f'Signed in as <a href="https://orcid.org/{orcid_id}" target="_blank">{name}</a>'
            ' | <a href="/auth/logout">Sign out</a>')


# Each image being processed takes about 0.45 GB (the decoded image plus the model's working memory).
# Keep 3 GB for everything else, such as uploads, which Cloud Run holds in memory.
MEMORY_PER_WORKER_GB = 0.45
MEMORY_RESERVE_GB = 3
CORES = _available_cores()
MEMORY_GB = _available_memory_bytes() / 1024 ** 3
WORKERS = max(1, min(CORES, int((MEMORY_GB - MEMORY_RESERVE_GB) / MEMORY_PER_WORKER_GB)))

# skip reloading the model on page reload, saves time and resources
if gr.NO_RELOAD:
    # One inference thread per image; parallelism comes from processing several images at once,
    # which also spreads the JPEG decoding across cores
    DETECTOR = Detector(MODEL_PATH, threads=1)
    POOL = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="detect")

log.info("onnxruntime %s | usable CPUs %d | memory %.1f GB | %d images processed at once",
         onnxruntime.__version__, CORES, MEMORY_GB, WORKERS)


with gr.Blocks(title="QR Image Renamer") as demo:
    # Kept in the browser: gr.State can expire on the server while the user is still editing
    raw_qr = gr.JSON({}, visible=False)
    session = gr.JSON(visible=False)
    signed_in = gr.HTML()
    with gr.Row():
        gr.Markdown("# Breeding Insight QR Image Renamer ", elem_classes="app-title")
    with gr.Row(): # Instructions + upload section?
        with gr.Column(scale=3):
            upload = gr.File(
                file_count="multiple",
                file_types=["image"],
                type="filepath",
                show_label=False,
            )
            upload_count = gr.Markdown("0 image(s) uploaded", elem_classes="upload-count")
            run_btn = gr.Button("Start Detection", variant="primary")
            # Empty placeholder that hosts the detection progress bar
            detect_progress = gr.Markdown("", min_height=120, elem_id="detect-progress")
        with gr.Column(scale=7):
            gr.Markdown( 
                """
                ## INSTRUCTIONS
                1. Upload your image(s) at left and hit **Start Detection** to begin the
                QR detection and reading process.
                2. Adjust your settings to tell the app how to construct file names .
                3. Use the filename table to make any manual corrections or additions to the
                final filenames. To view an image, click anywhere on its corresponding row.
                4. When ready, hit **Prepare Download** to generate a .zip of the renamed images,
                then hit **Download Renamed Images** to save them to your computer.

                ## ABOUT
                This app was created by [Breeding Insight](https://breedinginsight.org/),
                a USDA-funded initiative based at University of Florida. It is licensed under the open-source
                [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0.txt).
                To run this app locally or on your own web server, or to fork the project to modify
                it to fit your own program's needs, please visit the app's
                [Github page](https://github.com/tyrwh/GRIN_image_renamer).

                **This service goes idle after 15 minutes of inactivity.** This helps us save on hosting costs.
                After 10 minutes of inactivity, you will be given a 5-minute warning. 
                
                For any questions or feedback,
                please email me at [twiesnerhanks@ufl.edu](mailto:twiesnerhanks@ufl.edu).
                Many thanks to Becky Povilus of the USDA-ARS for her help in creating and testing this app.
                
                """,
                container=True,
                elem_classes="info-pane",
            )

    with gr.Accordion(label="Filename settings", elem_id="filename-settings", elem_classes=["spaced", "padded-accordion"]): # Settings dropdown
        with gr.Row():
            with gr.Column(scale=0, min_width=FILENAME_COLUMNS[0]):
                splitchar = gr.Radio(
                    label="Split QR text on...",
                    info="Character(s) to use when splitting the parsed text.",
                    choices=[x["label"] for x in SEPARATORS],
                    value=SEPARATORS[2]["label"],
                    type="index",
                    elem_classes="vertical-radio"
                    )
                custom_splitchar = gr.Textbox(visible=False,
                                        label="Custom separator to use:")
                splitchar.change(toggle_custom_sep, splitchar, custom_splitchar, show_progress="hidden")
            with gr.Column(scale=0, min_width=FILENAME_COLUMNS[1]):
                separator = gr.Radio(
                    label="Rejoin QR text on...",
                    info="Character(s) to use when rejoining the elements of the QR text.",
                    choices=[x["label"] for x in SEPARATORS],
                    value=SEPARATORS[0]["label"],
                    type="index",
                    elem_classes="vertical-radio"
                    )
                custom_sep = gr.Textbox(visible=False,
                                        label="Custom separator to use:")
                separator.change(toggle_custom_sep, separator, custom_sep, show_progress="hidden")
            with gr.Column(scale=0, min_width=FILENAME_COLUMNS[2]):
                prefix = gr.Radio(
                    choices=[
                        "None",
                        "Current filename",
                        "Custom",
                    ],
                    value="None",
                    label="Prefix",
                    info="Insert a prefix at the start of each filename.",
                    elem_classes="vertical-radio"
                )
                custom_prefix = gr.Textbox(visible=False,
                                        label="Custom prefix to use:")
                prefix.change(toggle_custom, prefix, custom_prefix, show_progress="hidden")

            with gr.Column(scale=0, min_width=FILENAME_COLUMNS[3]):
                suffix = gr.Radio(
                    choices=[
                        "None",
                        "Current filename",
                        "Custom",
                    ],
                    value="None",
                    label="Suffix",
                    info="Append a suffix to the end of each filename.",
                    elem_classes="vertical-radio"
                )
                custom_suffix = gr.Textbox(visible=False,
                                        label="Custom suffix to use:")
                suffix.change(toggle_custom, suffix, custom_suffix, show_progress="hidden")
            with gr.Column(scale=0, min_width=FILENAME_COLUMNS[4]):
                extension = gr.Radio(
                    choices=[KEEP_EXTENSION] + EXTENSIONS,
                    value=KEEP_EXTENSION,
                    label="Extension",
                    info="Filename extension to apply to all images.",
                    elem_classes="vertical-radio",
                )
        with gr.Row(elem_classes="centered-row"):
            update_btn = gr.Button(
                "Update filenames with current settings",
                variant="primary",
                scale=0,
                min_width=600,
                )
    with gr.Row(elem_classes="spaced"): # Results table
        table = gr.Dataframe(
            headers=TABLE_COLUMNS,
            datatype=["str", "number", "number", "str", "str"],
            interactive=True,
            max_height=550,
            column_widths=["28%", "11%", "11%", "22%", "28%"],
            static_columns=[0, 1, 2, 3],
            row_count=(0, "fixed"),  # rows come only from uploads; hides the add-row controls
            visible=False,  # shown on upload; an empty table causes accessibility errors
        )
    with gr.Row(): # Image viewer
        preview = gr.Image(label="Image preview", type="pil", height=800, visible=False)  # shown on upload
    with gr.Accordion(label="Download", elem_id="download-settings", elem_classes=["spaced", "padded-accordion"]): # Settings dropdown
        with gr.Row():
            with gr.Column(scale=0, min_width=DOWNLOAD_COLUMNS[0]):
                include_unparsed = gr.Radio(
                    label="Unreadable QRs",
                    info="Should images with no detectable or readable QR code be included (with their original filename) in the final download?",
                    choices=[
                        "Include images with no parsed QR",
                        "Remove images with no parsed QR",
                    ],
                    value="Include images with no parsed QR",
                    elem_classes="vertical-radio",
                )
            with gr.Column(scale=0, min_width=DOWNLOAD_COLUMNS[1]):
                download_zip_name = gr.Textbox(
                    label="Output .zip name",
                    info="Filename to use for the final .zip file of renamed images.",
                    placeholder="renamed_images",
                    type="text",
                    elem_classes="setting-text",
                )
        with gr.Row(elem_classes="centered-row"):
            with gr.Column(scale=0, min_width=400):
                prepare_btn = gr.Button("Prepare Download", variant="primary")
                download_btn = gr.DownloadButton("Download Renamed Images", variant="primary", visible=False)

    gr.HTML(FOOTER_HTML)

    upload.upload(
        fn=handle_upload,
        inputs=[upload],
        outputs=[table, preview, upload, upload_count, raw_qr],
    )

    table.select(
        fn=preview_selected,
        inputs=[table],
        outputs=[preview],
    )

    naming_inputs = [prefix, custom_prefix, splitchar, custom_splitchar, separator, custom_sep, suffix, custom_suffix, extension]

    run_btn.click(
        fn=run_pipeline,
        inputs=[table] + naming_inputs,
        outputs=[table, raw_qr],
        show_progress_on=detect_progress,
    )

    update_btn.click(
        fn=update_filenames,
        inputs=[table, raw_qr] + naming_inputs,
        outputs=[table],
    )

    # Show that work is under way, and hide the last download, whose zip is about to be deleted
    prepare_btn.click(
        fn=lambda: (gr.update(value="Preparing...", interactive=False), gr.update(visible=False)),
        inputs=None,
        outputs=[prepare_btn, download_btn],
        show_progress="hidden",
    ).then(
        fn=download_renamed,
        inputs=[table, include_unparsed, download_zip_name],
        outputs=[download_btn],
    ).then(
        fn=lambda: gr.update(value="Prepare Download", interactive=True),
        inputs=None,
        outputs=[prepare_btn],
        show_progress="hidden",
    )

    demo.load(fn=show_system_info, inputs=None, outputs=None)
    demo.load(fn=show_signed_in_user, inputs=None, outputs=signed_in, show_progress="hidden")
    demo.load(fn=start_session, inputs=None, outputs=session, show_progress="hidden").then(
        fn=None, inputs=session, js="(session) => startSession(session)")

if gr.NO_RELOAD:
    threading.Thread(target=_session_cleanup_loop, daemon=True).start()

# Hide Gradio's own links at the bottom of the page
FOOTER_LINKS = []

# ASGI entry point for production servers, e.g. `hypercorn app:server`
web = auth.add_auth(FastAPI())
web.add_api_route("/session/keepalive/{key}", keepalive, include_in_schema=False)
server = gr.mount_gradio_app(web, demo, path="/", auth_dependency=auth.current_user,
                             css=css, head=PAGE_HEAD, theme=bi_theme, footer_links=FOOTER_LINKS)

if __name__ == "__main__":
    if auth.BYPASS_ORCID_AUTH and os.getenv("GRADIO_WATCH_DIRS"):
        # Hot reload via `gradio app.py` needs launch(), which serves Gradio alone: no sign-in or keep-alive
        demo.launch(server_name="0.0.0.0",
                    server_port=8080,
                    css=css,
                    head=PAGE_HEAD,
                    theme=bi_theme,
                    footer_links=FOOTER_LINKS)
    else:
        from hypercorn.asyncio import serve
        from hypercorn.config import Config

        config = Config()
        config.bind = ["0.0.0.0:8080"]
        asyncio.run(serve(server, config))
