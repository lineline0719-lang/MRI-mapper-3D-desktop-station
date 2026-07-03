import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pydicom

from app.core.dicom import read_dicom


class DicomTests(unittest.TestCase):
    @patch("pydicom.dcmread")
    def test_read_dicom_handles_corrupt_or_empty_metadata(self, mock_dcmread):
        # pydicom.Dataset のモック作成
        mock_ds = MagicMock(spec=pydicom.Dataset)
        
        # Tags present check mock
        mock_ds.__contains__.side_effect = lambda tag: tag in {
            "Rows", "Columns", "PixelData", "RescaleSlope", "RescaleIntercept",
            "EchoTime", "InversionTime", "DiffusionBValue", "InstanceNumber"
        }
        
        # pydicom elements mock
        mock_ds.Rows = MagicMock(value="128")
        mock_ds.Columns = MagicMock(value="128")
        mock_ds.PixelData = b"\x00" * 128 * 128 * 2
        mock_ds.pixel_array = np.zeros((128, 128), dtype=np.uint16)
        
        # 不正な型や値のセット
        mock_ds.RescaleSlope = MagicMock(value="invalid_slope")  # float変換不可
        mock_ds.RescaleIntercept = MagicMock(value="")            # 空文字列
        mock_ds.EchoTime = MagicMock(value="invalid_time")        # float変換不可
        mock_ds.InversionTime = MagicMock(value=None)             # None
        mock_ds.DiffusionBValue = MagicMock(value="1000.5")       # 正常
        mock_ds.InstanceNumber = MagicMock(value="invalid_num")   # int変換不可
        
        # getattrの挙動定義
        mock_ds.SeriesInstanceUID = "test-uid"
        mock_ds.SeriesDescription = "Test Series"
        mock_ds.file_meta = MagicMock()
        mock_ds.file_meta.TransferSyntaxUID = "1.2.840.10008.1.2.1"
        mock_ds.SOPInstanceUID = "test-sop"
        
        mock_dcmread.return_value = mock_ds
        
        # テスト実行
        image = read_dicom(Path("mock.dcm"))
        
        # 検証
        self.assertEqual(image.series_uid, "test-uid")
        self.assertEqual(image.rows, 128)
        self.assertEqual(image.columns, 128)
        
        # パース失敗したものは default値へフォールバックされること
        self.assertEqual(image.metadata["rescale_slope"], 1.0)
        self.assertEqual(image.metadata["rescale_intercept"], 0.0)
        self.assertIsNone(image.echo_time)
        self.assertIsNone(image.inversion_time)
        self.assertEqual(image.instance_number, 0)
        
        # 正常なものはパースできること
        self.assertEqual(image.b_value, 1000.5)


if __name__ == "__main__":
    unittest.main()
