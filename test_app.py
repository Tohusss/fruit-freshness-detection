import io
import unittest
from unittest.mock import patch

from PIL import Image

import app as web


def image_bytes(fmt="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(buffer, fmt)
    return buffer.getvalue()


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()
        patcher = patch.object(web, "predict_result",
                               return_value=("Apple", "Fresh", 99.0, 98.0))
        self.predict = patcher.start()
        self.addCleanup(patcher.stop)

    def upload(self, data, name="fruit.png"):
        return self.client.post("/predict", data={"image": (io.BytesIO(data), name)})

    def test_valid_images(self):
        for fmt in ("PNG", "JPEG", "WEBP"):
            with self.subTest(fmt):
                response = self.upload(image_bytes(fmt))
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"Apple", response.data)

    def test_upload_is_not_saved(self):
        with patch("werkzeug.datastructures.FileStorage.save") as save:
            self.assertEqual(self.upload(image_bytes(), "../../../app.py").status_code, 200)
        save.assert_not_called()

    def test_rejects_file_that_is_not_an_image(self):
        self.assertEqual(self.upload(b"<script>alert(1)</script>").status_code, 400)
        self.predict.assert_not_called()

    def test_rejects_truncated_image(self):
        self.assertEqual(self.upload(image_bytes()[:60]).status_code, 400)

    def test_rejects_missing_file(self):
        self.assertEqual(self.client.post("/predict").status_code, 400)

    def test_rejects_large_file(self):
        self.assertEqual(self.upload(b"0" * (11 * 1024 * 1024)).status_code, 413)


if __name__ == "__main__":
    unittest.main()
