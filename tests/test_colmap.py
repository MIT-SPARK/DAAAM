import struct
import tempfile
import unittest
from pathlib import Path

from daaam.utils.colmap import camera_to_camera_info, read_cameras_binary


class CameraInfoTest(unittest.TestCase):
    def convert(self, model, params):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.bin"
            header = struct.pack("<QiiQQ", 1, 7, model, 640, 480)
            path.write_bytes(header + struct.pack(f"<{len(params)}d", *params))
            return camera_to_camera_info(read_cameras_binary(path)[7])

    def test_simple_radial(self):
        info = self.convert(2, [500, 320, 240, -0.1])
        self.assertEqual(info["D"], [-0.1, 0.0, 0.0, 0.0])

    def test_radial(self):
        info = self.convert(3, [500, 320, 240, -0.1, 0.02])
        self.assertEqual(info["D"], [-0.1, 0.02, 0.0, 0.0])
        self.assertEqual(info["K"], [500, 0, 320, 0, 500, 240, 0, 0, 1])

    def test_pinhole_and_opencv(self):
        pinhole = self.convert(0, [500, 320, 240])
        self.assertEqual(pinhole["D"], [0.0] * 4)
        opencv = self.convert(4, [500, 510, 320, 240, -0.1, 0.02, 0.03, -0.04])
        self.assertEqual(opencv["D"], [-0.1, 0.02, 0.03, -0.04])
