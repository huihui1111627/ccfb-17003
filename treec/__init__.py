"""treec -- a tree-ensemble inference compiler.

Train (or import) a gradient-boosted tree model, compile it into flat
arrays picked per tree shape, and run batch predictions with numpy.
"""
from .model import Ensemble, Tree
from .trainer import train, TrainParams
from .compiler import compile_ensemble, CompiledModel, CompiledTree
from .engine import predict, predict_proba
from .naive import naive_predict, reference_predict
from .importers import import_xgboost, import_lightgbm

__all__ = [
    "Ensemble", "Tree", "train", "TrainParams",
    "compile_ensemble", "CompiledModel", "CompiledTree",
    "predict", "predict_proba",
    "naive_predict", "reference_predict",
    "import_xgboost", "import_lightgbm",
]
