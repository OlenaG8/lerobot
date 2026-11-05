from typing import Any

import chess
import cv2
from numpy.typing import NDArray

from lerobot.cameras.configs import ColorMode
from lerobot.cameras.opencv import OpenCVCamera
from project.vision.camera_calibration.undistort import getDistortionMaps
from project.vision.detect_aruco import ArucoDetector
from project.vision.frame_augmentation import AugmentFrame

from .configuration_chesster import ChessterCameraConfig


class ChessterCamera(OpenCVCamera):
    def __init__(self, config: ChessterCameraConfig):
        super().__init__(config)

        idx = getattr(config, 'camera_index', getattr(config, 'index_or_path', None))
        print("Index is: ", idx)

        if str(idx) == "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.4.3:1.0-video-index0":
            self._map1, self._map2 = getDistortionMaps(4)
        else:
            self._map1, self._map2 = None, None

        self.arucoDetector = ArucoDetector()
        self.corners = None
        self._move = None
        # Initialize EMA tracker once
        self._frame_augmentation = AugmentFrame(ema_alpha=0.3)

    def set_move(self, move: chess.Move | None) -> None:
        if move != self._move:
            self._frame_augmentation.reset_ema()
        self._move = move

    def get_move(self) -> chess.Move | None:
        return self._move

    def read(self, color_mode: ColorMode | None = None) -> NDArray[Any]:
        frame = super().read(color_mode)
        return self._transform(frame)

    def async_read(self, timeout_ms: float = 200) -> NDArray[Any]:
        frame = super().async_read(timeout_ms)
        return self._transform(frame)

    def read_latest(self, max_age_ms: int = 500) -> NDArray[Any]:
        frame = super().read_latest(max_age_ms)
        return self._transform(frame)

    def _transform(self, frame: NDArray[Any]) -> NDArray[Any]:
        if self._map1 is not None and self._map2 is not None:
            frame = cv2.remap(frame, self._map1, self._map2, interpolation=cv2.INTER_LINEAR)

        corners, ids = self.arucoDetector.detect(frame)

        if corners is not None and len(corners) >= 4:
            self.corners = corners

        if self.corners is not None and self._move is not None:
            frame = self._frame_augmentation.highlight_move(frame, self._move, self.corners)

        return frame