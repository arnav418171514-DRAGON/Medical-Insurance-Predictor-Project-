import os
import logging
from pathlib import Path
import numpy as np

import pandas as pd
from dotenv import load_dotenv
from joblib import dump, load

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, r2_score, mean_absolute_error

import sklearn
import pandas
import numpy

