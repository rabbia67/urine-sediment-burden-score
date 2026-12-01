"""
Shared utilities
================
seg_data_utils : masks, patches, augmentation, class weights
seg_metrics    : Dice, the per-class scores, and the paired-difference interval

Both are imported by module path rather than re-exported here, so that
importing one does not pull in the other.
"""

__version__ = "2.0.0"
