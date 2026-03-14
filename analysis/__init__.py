"""
DataLens AI Engine – analysis package
"""
from .data_profiler    import profile_dataset
from .data_cleaner     import clean_dataset
from .eda_analysis     import run_eda
from .chart_generator  import generate_all_charts
from .insight_generator import generate_insights

__all__ = [
    "profile_dataset",
    "clean_dataset",
    "run_eda",
    "generate_all_charts",
    "generate_insights",
]
