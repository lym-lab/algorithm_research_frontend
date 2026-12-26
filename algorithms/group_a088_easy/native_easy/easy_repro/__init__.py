"""Independent implementation of EASY for VoicePrivacy 2024."""

import re

VPC_DATASETS = (
    "libri_dev_enrolls", "libri_dev_trials_f", "libri_dev_trials_m",
    "libri_test_enrolls", "libri_test_trials_f", "libri_test_trials_m",
    "IEMOCAP_dev", "IEMOCAP_test", "train-clean-360",
)


def check_suffix(suffix):
    if not re.fullmatch(r"_[A-Za-z0-9][A-Za-z0-9_-]*", suffix):
        raise ValueError("VoicePrivacy suffix must be '_' followed by a run name")
