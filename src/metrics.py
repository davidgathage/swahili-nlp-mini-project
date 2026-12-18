"""Use a fixed six-class order, including classes with zero predictions."""
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from .preprocess import LABELS


def classification_metrics(truth, predicted):
    if len(truth) != len(predicted) or not len(truth):
        raise ValueError('Truth and predictions must have equal, nonzero lengths')
    ids = list(range(len(LABELS)))
    if any(int(y) not in ids for y in list(truth)+list(predicted)):
        raise ValueError('Class ID outside the six-class mapping')
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=ids, zero_division=0)
    return {
        'accuracy': float(accuracy_score(truth, predicted)),
        'macro_f1': float(f1.mean()),
        'per_class': [{
            'label': label, 'precision': float(precision[i]), 'recall': float(recall[i]),
            'f1': float(f1[i]), 'support': int(support[i]),
        } for i,label in enumerate(LABELS)],
        'confusion_matrix': confusion_matrix(truth,predicted,labels=ids).tolist(),
        'label_order': LABELS,
    }
