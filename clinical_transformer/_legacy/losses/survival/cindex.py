"""Compatibility wrappers for the historical (Target, y_pred) argument order."""

from clinical_transformer.vnbert.survival import smooth_cindex_loss


def cindex_loss(Target, y_pred, sigma=1.0):
    """Smoothed discordance for [time, event] targets and one risk per patient."""
    return smooth_cindex_loss(y_pred, Target, sigma=sigma)


def cindex_loss_squared(Target, y_pred, sigma=1.0):
    """Preserve the legacy C * (1 - C) transform."""
    loss = cindex_loss(Target, y_pred, sigma=sigma)
    return loss * (1 - loss)
