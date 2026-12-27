"""熊猫复用哺乳动物关键点模型估计头部范围及已校验的本地权重。"""

from models.elephant_landmarks import (
    ElephantLandmarkDetector,
    ElephantLandmarkLoadError,
    LANDMARK_MODEL_ID as LANDMARK_MODEL_ID,
)

PandaLandmarkLoadError = ElephantLandmarkLoadError


class PandaLandmarkDetector(ElephantLandmarkDetector):
    """共用模型权重，检测证据和清晰度结果单独保存。"""
