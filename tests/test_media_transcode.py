import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ocompute.media_transcode import FFMPEG, VideoDropServer, transcode_parallel_videotoolbox


def _have_videotoolbox() -> bool:
    try:
        out = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "h264_videotoolbox" in out.stdout and "hevc_videotoolbox" in out.stdout


class VideoDropTests(unittest.TestCase):
    @unittest.skipUnless(_have_videotoolbox(), "Apple VideoToolbox encoders are not available")
    def test_parallel_videotoolbox_gop_transcode_and_http_drop(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "clip.mp4"
            subprocess.run(
                [
                    FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc=duration=12:size=640x360:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
                    "-c:v", "h264_videotoolbox", "-g", "30", "-c:a", "aac", str(src),
                ],
                check=True,
            )
            dst = Path(td) / "out.mp4"
            stats = transcode_parallel_videotoolbox(src, dst, preset_key="hq", parallel_engines=4)
            self.assertTrue(stats["ok"])
            self.assertGreaterEqual(stats["shards"], 2)
            self.assertAlmostEqual(stats["duration_sec"], 12.0, delta=0.5)

            srv = VideoDropServer(bind_host="127.0.0.1", port=0)
            url = srv.start()
            try:
                req = urllib.request.Request(
                    url + "/api/convert?preset=share&name=family_clip.mp4",
                    data=src.read_bytes(),
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as r:
                    body = r.read()
                    self.assertEqual(r.status, 200)
                    self.assertGreater(len(body), 1000)
            finally:
                srv.stop()


if __name__ == "__main__":
    unittest.main()
