{
  "nbformat": 4,
  "nbformat_minor": 5,
  "metadata": {
    "jupytext": {
      "executable": "/usr/bin/env python3",
      "notebook_metadata_filter": "-all",
      "cell_metadata_filter": "-all",
      "text_representation": {
        "extension": ".py",
        "format_name": "light"
      }
    },
    "kernelspec": {
      "name": "python3",
      "language": "python",
      "display_name": "Python 3 (ipykernel)"
    }
  },
  "cells": [
    {
      "id": "250405c4",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "\"\"\"Auto-generated RKNN-Toolkit2 INT8 conversion script for Rockchip RK3566 NPU.\"\"\"\nimport os\nfrom pathlib import Path\nfrom rknn.api import RKNN",
      "outputs": []
    },
    {
      "id": "ec1c3bd5",
      "cell_type": "code",
      "metadata": {
        "lines_to_next_cell": 1
      },
      "execution_count": null,
      "source": "HERE = Path(__file__).resolve().parent\nONNX_MODEL = HERE / \"head_camera_detector_v2_320.onnx\"\nRKNN_MODEL = HERE / \"head_camera_detector_v2_rk3566_int8.rknn\"\nDATASET_TXT = HERE / \"calib_images.txt\"",
      "outputs": []
    },
    {
      "id": "da0d0fd8",
      "cell_type": "code",
      "metadata": {
        "lines_to_next_cell": 1
      },
      "execution_count": null,
      "source": "def main() -> None:\n    os.chdir(HERE)\n    if not ONNX_MODEL.is_file():\n        raise FileNotFoundError(f\"Missing staged FP32 ONNX model: {ONNX_MODEL}\")\n    if not DATASET_TXT.is_file():\n        raise FileNotFoundError(f\"Missing INT8 calibration image list: {DATASET_TXT}\")\n    rknn = RKNN(verbose=False)\n    rknn.config(\n        mean_values=[[0, 0, 0]],\n        std_values=[[255, 255, 255]],\n        target_platform=\"rk3566\",\n        quantized_dtype=\"asymmetric_quantized-8\",\n        quantized_algorithm=\"normal\",\n        optimization_level=3,\n    )\n    assert rknn.load_onnx(model=str(ONNX_MODEL), input_size_list=[[1, 3, 320, 320]]) == 0\n    assert rknn.build(do_quantization=True, dataset=str(DATASET_TXT)) == 0\n    assert rknn.export_rknn(str(RKNN_MODEL)) == 0\n    rknn.release()\n    print(f\"Exported {RKNN_MODEL} for RK3566 INT8 NPU.\")",
      "outputs": []
    },
    {
      "id": "fc24450b",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "if __name__ == \"__main__\":\n    main()",
      "outputs": []
    }
  ]
}