"""
Default configurations for domain adaptation on Office-Caltech10
"""

from yacs.config import CfgNode

# -----------------------------------------------------------------------------
# Config definition
# -----------------------------------------------------------------------------

_C = CfgNode()

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
_C.DATASET = CfgNode()
_C.DATASET.SOURCE = "https://github.com/pykale/data/raw/main/images/office"
_C.DATASET.ROOT = "../data/office_caltech"
# Each target domain is one task, with the other three domains as sources
_C.DATASET.TARGETS = ["amazon", "caltech", "dslr", "webcam"]
# ---------------------------------------------------------------------------- #
# Feature extraction
# ---------------------------------------------------------------------------- #
_C.FEATURES = CfgNode()
_C.FEATURES.NETWORK = "alexnet"  # options: {"alexnet", "resnet50"}, ImageNet weights, not fine-tuned
_C.FEATURES.BATCH_SIZE = 32
_C.FEATURES.PCA_DIM = 128  # fitted on all domains without labels, shared by all methods
# ---------------------------------------------------------
# Solver
# ---------------------------------------------------------
_C.SOLVER = CfgNode()
_C.SOLVER.SEED = 2023
# ---------------------------------------------------------------------------- #
# Machine learning pipeline
# With cross-validation, the values listed in `CV.GRID` replace the ones below
# ---------------------------------------------------------------------------- #
_C.MODEL = CfgNode()
_C.MODEL.METHODS = []  # names in `methods.METHODS`; an empty list runs all of them
_C.MODEL.LR_MAX_ITER = 1000  # maximum iterations of the logistic regression classifier
_C.MODEL.LR_C = 1.0  # inverse regularization strength of the logistic regression classifier
_C.MODEL.N_COMPONENTS = 30  # subspace dimension of the transformers
_C.MODEL.TCA_REG = 1.0  # regularization of TCA, JDA and BDA
_C.MODEL.BDA_MU = 0.8  # weight of the class-conditional term in BDA, between 0 and 1; 0.5 is the same as JDA
_C.MODEL.PSEUDO_LABEL_ROUNDS = 10  # rounds of target pseudo-labeling for JDA and BDA, at least 1
_C.MODEL.CORAL_REG = 1e-5  # regularization of the covariance matrices in CORAL
_C.MODEL.MIDA_MU = 1.0  # weight of the variance term in MIDA, relative to domain independence
_C.MODEL.SVM_C = 1000.0  # weight of the hinge loss in LapSVM, ARSVM and CoIRSVM, divided by the number of labels
_C.MODEL.MANIFOLD_REG = 0.01  # weight of the manifold term in LapSVM and LapRLS
_C.MODEL.ARTL_REG = 1.0  # weight of the domain alignment term in ARSVM and ARRLS
_C.MODEL.COIR_REG = 1.0  # weight of the domain independence term in CoIRSVM and CoIRLS
# ---------------------------------------------------------------------------- #
# Model selection by leave-one-source-domain-out cross-validation
# ---------------------------------------------------------------------------- #
_C.CV = CfgNode()
_C.CV.ENABLED = True  # if False, the values in `MODEL` are used
_C.CV.N_JOBS = 4  # number of fits to run in parallel; each needs up to about 1 GB of memory
_C.CV.GRID = CfgNode()  # candidate values; `selection.PARAMETERS` lists the ones used by each method
_C.CV.GRID.LR_C = [0.1, 1.0, 10.0]
_C.CV.GRID.N_COMPONENTS = [10, 20, 40]  # GFK only
_C.CV.GRID.TCA_REG = [0.1, 1.0, 10.0]
_C.CV.GRID.CORAL_REG = [1e-5, 1e-3, 1e-1]
_C.CV.GRID.MIDA_MU = [0.1, 1.0, 10.0]
_C.CV.GRID.SVM_C = [100.0, 1000.0, 10000.0]
_C.CV.GRID.MANIFOLD_REG = [0.01, 0.1, 1.0]
_C.CV.GRID.ARTL_REG = [0.1, 1.0, 10.0]
_C.CV.GRID.COIR_REG = [0.0001, 0.01, 1.0]
# ---------------------------------------------------------------------------- #
# Misc options
# ---------------------------------------------------------------------------- #
_C.OUTPUT = CfgNode()
_C.OUTPUT.OUT_DIR = "./outputs"  # output_dir


def get_cfg_defaults():
    return _C.clone()
