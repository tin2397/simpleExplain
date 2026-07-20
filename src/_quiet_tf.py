"""
_quiet_tf.py
============
Silence TensorFlow's noisy startup logs. Import this BEFORE `birdnet`
(which loads TensorFlow) so the environment variables are set before TF
initialises -- once TF is imported it's too late.

  - TF_CPP_MIN_LOG_LEVEL=3  -> hide INFO + WARNING from TF's C++ core
                               (0=all, 1=filter INFO, 2=+WARNING, 3=+ERROR->errors only)
  - TF_ENABLE_ONEDNN_OPTS=0 -> turn off oneDNN, removing the "you may see
                               slightly different numerical results" notice.

We use setdefault() so an explicit environment variable (e.g. set by the
user in their shell) always wins over these defaults.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
