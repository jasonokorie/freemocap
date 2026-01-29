import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

from freemocap.system.paths_and_filenames.file_and_folder_names import (
    OUTPUT_DATA_FOLDER_NAME,
    RECORDING_SESSIONS_FOLDER_NAME,
    SYNCHRONIZED_VIDEOS_FOLDER_NAME,
)
from freemocap.system.paths_and_filenames.path_getters import get_freemocap_data_folder_path

logger = logging.getLogger(__name__)

freemocap_router = APIRouter()


def _session_path_from_id(session_id: str) -> Path:
    return Path(get_freemocap_data_folder_path()) / RECORDING_SESSIONS_FOLDER_NAME / session_id


@freemocap_router.get("/freemocap/status/{session_id}")
async def get_freemocap_status(session_id: str):
    session_path = _session_path_from_id(session_id)
    if not session_path.exists():
        raise HTTPException(status_code=404, detail=f"session_id not found: {session_id}")

    synchronized_videos_path = session_path / SYNCHRONIZED_VIDEOS_FOLDER_NAME
    output_data_path = session_path / OUTPUT_DATA_FOLDER_NAME

    outputs: dict = {
        "session_path": str(session_path),
        "synchronized_videos_path": str(synchronized_videos_path),
        "output_data_path": str(output_data_path),
    }

    mp4s = []
    if synchronized_videos_path.exists():
        mp4s = sorted([str(p) for p in synchronized_videos_path.glob("*.mp4")])
        mp4s += sorted([str(p) for p in synchronized_videos_path.glob("*.MP4")])
    outputs["uploaded_videos"] = mp4s

    done_candidates = [
        output_data_path / "skeleton_3d.npy",
        output_data_path / "mediaPipeSkel_3d_body_hands_face.npy",
    ]
    done_paths = [str(p) for p in done_candidates if p.exists()]
    if done_paths:
        outputs["done_outputs"] = done_paths
        return {"status": "done", "details": "Skeleton outputs found", "outputs": outputs}

    if not synchronized_videos_path.exists():
        return {
            "status": "error",
            "details": f"Missing {SYNCHRONIZED_VIDEOS_FOLDER_NAME} folder",
            "outputs": outputs,
        }

    if len(mp4s) == 0:
        return {
            "status": "error",
            "details": "No uploaded .mp4 files found",
            "outputs": outputs,
        }

    if output_data_path.exists():
        return {
            "status": "processing",
            "details": "output_data exists, waiting for skeleton outputs",
            "outputs": outputs,
        }

    return {"status": "uploaded", "details": "Video uploaded, awaiting processing", "outputs": outputs}

