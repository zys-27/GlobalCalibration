# magic_pcl.pyi

from typing import List, Dict, Tuple, Callable, Any, Optional
import numpy as np

PointCloudCallback = Callable[[np.ndarray, np.ndarray], None]
StateChangeCallback = Callable[[int], None]


class CameraWrapper:
    """Wrapper class for the MPSizectorS camera."""

    def __init__(self) -> None:
        """Initialize the camera wrapper."""
        ...

    def open(self, device_serial_number: str) -> bool:
        """
        Open and connect to the camera specified by its serial number.

        Args:
            device_serial_number: The serial number of the device to open.

        Returns:
            True if the camera was successfully opened, False otherwise.
        """
        ...

    def close(self) -> bool:
        """
        Close the currently opened camera.

        Returns:
            True if a camera was opened and is now closed, False otherwise.
        """
        ...

    @staticmethod
    def list_devices() -> List[Dict[str, Any]]:
        """
        List all available devices.

        Returns:
            A list of dictionaries, each containing information about a device.
            Example: [{'index': 0, 'model_name': 'ModelX', 'serial_number': 'SN123'}, ...]
        """
        ...

    def fire_trigger(self) -> bool:
        """
        Send a software trigger to the camera.

        Returns:
            True if the trigger was sent successfully, False otherwise.
        """
        ...

    def fire_trigger_with_result(self) -> List[np.ndarray, np.ndarray]:
        """
        Send a software trigger to the camera and wait for result

        Returns:
            Gray image and PointCloud.
        """

    def get_device_state(self) -> int:
        """
        Get the current state of the device.

        Returns:
            An integer representing the device state (e.g., Disconnected, UnderInit, etc.).
        """
        ...

    def load_settings_from_file(self, file_path: str) -> bool:
        """
        Load camera settings from file
        :param file_path:
        :return:
        """

    def get_camera_matrix(self):
        """
        Get camera calibration matrix
        :return:
        """

    def register_data_callback(self, callback: PointCloudCallback) -> None:
        """
        Register a callback function to be called when new point cloud and image data is received.

        The callback function should accept two arguments:
        1. A numpy array of shape (N, 3) containing the 3D point cloud data (X, Y, Z coordinates).
        2. A numpy array of shape (H, W) containing the 2D grayscale image data.

        Args:
            callback: A function matching the PointCloudCallback signature.
        """
        ...

    def register_state_change_callback(self, callback: StateChangeCallback) -> None:
        """
        Register a callback function to be called when new point cloud and image data is received.

        The callback function should accept two arguments:
        1. A numpy array of shape (N, 3) containing the 3D point cloud data (X, Y, Z coordinates).
        2. A numpy array of shape (H, W) containing the 2D grayscale image data.

        Args:
            callback: A function matching the PointCloudCallback signature.
        """
        ...

    def set_log_level(self, level: int) -> None:
        """
        Set SDK Log Level
        :param level:
        0: OFF
        1: ERROR
        2: WARN
        3: INFO
        4: DEBUG
        """
