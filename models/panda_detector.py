"""复用官方多类别目标模型，提取熊类候选，供用户确认的熊猫照片使用；不改变照片分类。"""

from models.bird_detector import BirdDetector, MODEL_ID as BODY_MODEL_ID

DEFAULT_MIN_AREA_PERCENT = 1.0
MODEL_ID = f'{BODY_MODEL_ID}-panda'
SCORE_VERSION = 'panda-head-v2'
RESULT_VERSION_PREFIX = f'{MODEL_ID}:{SCORE_VERSION}:tiled='


class PandaDetector(BirdDetector):
    # 身体模型只有熊类标签；仅用于用户已确认的熊猫照片，不做熊猫物种鉴定。
    species = 'bear'
