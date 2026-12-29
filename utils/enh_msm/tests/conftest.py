import os
import sys

# the package lives in <repo>/utils/enh_msm; make "import enh_msm" work from any directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(__file__))
