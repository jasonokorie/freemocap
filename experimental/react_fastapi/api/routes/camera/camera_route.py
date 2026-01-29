import logging

import cv2
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from freemocap.system.paths_and_filenames.path_getters import get_freemocap_data_folder_path
from freemocap.system.paths_and_filenames.file_and_folder_names import (
    RECORDING_SESSIONS_FOLDER_NAME,
    SYNCHRONIZED_VIDEOS_FOLDER_NAME,
)
from src.api.services.user_config import UserConfigService, WebcamConfigModel
from src.cameras.detection.cam_singleton import get_or_create_cams
from src.cameras.multicam_manager.cv_camera_manager import OpenCVCameraManager

camera_router = APIRouter()

logger = logging.getLogger(__name__)


class CameraPreviewModel(BaseModel):
    session_id: str = None


def _collision_safe_path(target_path: Path) -> Path:
    if not target_path.exists():
        return target_path

    stem = target_path.stem
    suffix = target_path.suffix
    parent = target_path.parent

    i = 1
    while True:
        candidate = parent / f"{stem}_{i}{suffix}"
        if not candidate.exists():
            return candidate
        i += 1


@camera_router.post("/camera/upload")
async def upload_camera_clip(
    session_id: str = Form(...),
    file: UploadFile = File(...),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    if Path(file.filename).suffix.lower() != ".mp4":
        raise HTTPException(status_code=400, detail="Only .mp4 files are allowed")

    session_path = (
        Path(get_freemocap_data_folder_path())
        / RECORDING_SESSIONS_FOLDER_NAME
        / session_id
    )
    if not session_path.exists():
        raise HTTPException(status_code=404, detail=f"session_id not found: {session_id}")

    synchronized_videos_path = session_path / SYNCHRONIZED_VIDEOS_FOLDER_NAME
    synchronized_videos_path.mkdir(parents=True, exist_ok=True)

    dest_path = _collision_safe_path(synchronized_videos_path / Path(file.filename).name)

    try:
        with dest_path.open("wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    except Exception as e:
        logger.exception("Failed to save uploaded mp4")
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}") from e
    finally:
        try:
            await file.close()
        except Exception:
            pass

    return {
        "session_id": session_id,
        "saved_video_path": str(dest_path),
        "status": "uploaded",
    }


@camera_router.post("/camera/config/{session_id}")
async def config_cam(webcam_config_model: WebcamConfigModel, session_id):
    s = UserConfigService()
    return s.save_webcam_config_to_disk(webcam_config_model, session_id)


@camera_router.post("/camera/show_camera/{webcam_id}")
async def show_camera(
        webcam_id: str, camera_preview_model: CameraPreviewModel = CameraPreviewModel()
):
    cv_cam_manager = OpenCVCameraManager(session_id=camera_preview_model.session_id)
    with cv_cam_manager.start_capture_session_single_cam(
            webcam_id
    ) as connected_camera_and_writer:
        should_continue = True
        this_camera = connected_camera_and_writer.cv_camera
        cv2_window_name = "(ESC to close) PREVIEWING camera_" + webcam_id
        while should_continue:
            if not this_camera.new_frame_ready:
                continue
            cv2.imshow(cv2_window_name, this_camera.latest_frame.image)
            # exit loop when user presses ESC key
            exit_key = cv2.waitKey(1)
            if exit_key == 27:
                logger.info("ESC has been pressed.")
                should_continue = False
                cv2.destroyWindow(cv2_window_name)


@camera_router.post("/camera/show_cameras")
async def cv2_imshow_all_camera(
        camera_preview_model: CameraPreviewModel = CameraPreviewModel(),
):
    cv_cam_manager = OpenCVCameraManager(session_id=camera_preview_model.session_id)
    with cv_cam_manager.start_capture_session_all_cams() as connected_cameras_dict:
        logger.info(f"Available cameras: {connected_cameras_dict}")
        should_continue = True
        while should_continue:
            for this_webcam_id, this_open_cv_camera in connected_cameras_dict.items():
                exit_key = cv2.waitKey(1)
                if exit_key == 27:
                    logger.info("ESC has been pressed.")
                    should_continue = False
                    cv2.destroyWindow(cv2_window_name)
                if not this_open_cv_camera.new_frame_ready:
                    continue
                cv2_window_name = "(ESC to close) PREVIEWING camera_" + this_webcam_id
                cv2.imshow(cv2_window_name, this_open_cv_camera.latest_frame.image)
                exit_key = cv2.waitKey(1)
                if exit_key == 27:
                    logger.info("ESC has been pressed.")
                    should_continue = False
                    cv2.destroyWindow(cv2_window_name)


@camera_router.get("/camera/detect")
async def get_cameras():
    return get_or_create_cams()


@camera_router.get("/camera/redetect")
async def redetect_cameras():
    return get_or_create_cams(always_create=True)
