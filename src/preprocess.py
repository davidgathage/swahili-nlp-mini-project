"""Text cleaning helpers shared by the data-prep notebook, training and the demo.

Keeping the cleaning in one place means the model sees text at inference time
that was cleaned exactly the same way as its training data.
"""
import re
import unicodedata

LABELS = ["kitaifa", "michezo", "burudani", "kimataifa", "uchumi", "afya"]
LABEL_EN = {
    "kitaifa": "National",
    "michezo": "Sports",
    "burudani": "Entertainment",
    "kimataifa": "International",
    "uchumi": "Economy",
    "afya": "Health",
}
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

_URL = re.compile(r"https?://\S+|www\.\S+")
# A sentence end glued to the next sentence, e.g. "mwaka huu.Misafara"
_GLUED_SENTENCE = re.compile(r"([a-z0-9\)])([.!?])([A-Z])")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalise a Swahili news article without changing its meaning.

    Case is kept: the base model was pretrained on cased text, and capitals
    mark names of people, places and organisations, which carry topic signal.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _URL.sub(" ", text)
    text = _GLUED_SENTENCE.sub(r"\1\2 \3", text)
    text = _SPACES.sub(" ", text)
    return text.strip()
