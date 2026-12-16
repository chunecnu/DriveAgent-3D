"""Presentation only. Keep archive keys, file names and checkpoint metadata intact."""
import re


_SEGMENTER = re.compile(
    r"(?<![A-Za-z0-9_])(LitePT-S|PTv3|SPVCNN)[ ·]+(RangeProto|Baseline)"
    r"(?:[ ·]+epoch *[0-9]+)?(?![A-Za-z0-9_])"
)


def model_label(text: str) -> str:
    """Short labels for segmentation models, including prefixed GPU and comparison labels."""
    return _SEGMENTER.sub(r"\1 \2", text)
