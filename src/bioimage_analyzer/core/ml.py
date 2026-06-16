from __future__ import annotations


from dataclasses import dataclass

from pathlib import Path

from typing import List


import joblib

import numpy as np

import pandas as pd

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.impute import SimpleImputer

from sklearn.metrics import accuracy_score, r2_score

from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import LabelEncoder


@dataclass

class MLTrainingReport:

    task_type: str

    target_column: str

    feature_columns: List[str]

    row_count: int

    validation_metric_name: str

    validation_metric_value: float


class BioImageMLModel:

    def __init__(self):

        self.pipeline: Pipeline | None = None

        self.label_encoder: LabelEncoder | None = None

        self.feature_columns: List[str] = []

        self.target_column: str = ""

        self.task_type: str = "classification"


    @staticmethod

    def _load_table(path: str | Path) -> pd.DataFrame:

        path = Path(path)

        if path.suffix.lower() in {".xlsx", ".xls"}:

            return pd.read_excel(path)

        return pd.read_csv(path)


    @staticmethod

    def numeric_feature_columns(df: pd.DataFrame, target_column: str) -> List[str]:

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        return [col for col in numeric_cols if col != target_column]


    def train(

        self,

        dataframe: pd.DataFrame,

        target_column: str,

        task_type: str = "classification",

    ) -> MLTrainingReport:

        if target_column not in dataframe.columns:

            raise ValueError(f"Target column not found: {target_column}")


        feature_columns = self.numeric_feature_columns(dataframe, target_column)

        if not feature_columns:

            raise ValueError("No numeric feature columns found for model training.")


        df = dataframe.dropna(subset=[target_column]).copy()

        if len(df) < 3:

            raise ValueError("At least 3 labelled rows are required for basic training.")


        x = df[feature_columns]

        y = df[target_column]


        self.task_type = task_type

        self.target_column = target_column

        self.feature_columns = feature_columns


        if task_type == "regression":

            model = RandomForestRegressor(

                n_estimators=300,

                random_state=42,

                n_jobs=-1,

            )

            y_train = y.astype(float)

            metric_name = "R2"

            stratify = None

            self.label_encoder = None

        else:

            self.label_encoder = LabelEncoder()

            y_train = self.label_encoder.fit_transform(y.astype(str))

            model = RandomForestClassifier(

                n_estimators=300,

                random_state=42,

                class_weight="balanced",

                n_jobs=-1,

            )

            metric_name = "Accuracy"

            _, counts = np.unique(y_train, return_counts=True)

            stratify = y_train if len(counts) > 1 and np.all(counts >= 2) else None


        self.pipeline = Pipeline(

            steps=[

                ("imputer", SimpleImputer(strategy="median")),

                ("model", model),

            ]

        )


        if len(df) >= 8:

            x_train, x_val, y_train_split, y_val = train_test_split(

                x,

                y_train,

                test_size=0.25,

                random_state=42,

                stratify=stratify,

            )

            self.pipeline.fit(x_train, y_train_split)

            pred = self.pipeline.predict(x_val)


            if task_type == "regression":

                metric_value = float(r2_score(y_val, pred))

            else:

                metric_value = float(accuracy_score(y_val, pred))

        else:

            self.pipeline.fit(x, y_train)

            metric_value = float("nan")


        self.pipeline.fit(x, y_train)


        return MLTrainingReport(

            task_type=task_type,

            target_column=target_column,

            feature_columns=feature_columns,

            row_count=len(df),

            validation_metric_name=metric_name,

            validation_metric_value=metric_value,

        )


    def train_from_file(

        self,

        path: str | Path,

        target_column: str,

        task_type: str = "classification",

    ) -> MLTrainingReport:

        df = self._load_table(path)

        return self.train(df, target_column=target_column, task_type=task_type)


    def predict(self, dataframe: pd.DataFrame) -> pd.DataFrame:

        if self.pipeline is None:

            raise ValueError("Model is not trained or loaded.")


        x = dataframe.copy()


        for column in self.feature_columns:

            if column not in x.columns:

                x[column] = np.nan


        x = x[self.feature_columns]

        pred = self.pipeline.predict(x)


        result = dataframe.copy()


        if self.task_type == "classification" and self.label_encoder is not None:

            labels = self.label_encoder.inverse_transform(pred.astype(int))

            result["predykcja_ml"] = labels


            model = self.pipeline.named_steps["model"]

            if hasattr(model, "predict_proba"):

                probabilities = self.pipeline.predict_proba(x)

                result["pewność_ml"] = np.max(probabilities, axis=1)

        else:

            result["predykcja_ml"] = pred


        return result


    def save(self, path: str | Path) -> None:

        if self.pipeline is None:

            raise ValueError("No trained model to save.")


        payload = {

            "pipeline": self.pipeline,

            "label_encoder": self.label_encoder,

            "feature_columns": self.feature_columns,

            "target_column": self.target_column,

            "task_type": self.task_type,

        }

        joblib.dump(payload, path)


    def load(self, path: str | Path) -> None:

        payload = joblib.load(path)

        self.pipeline = payload["pipeline"]

        self.label_encoder = payload.get("label_encoder")

        self.feature_columns = payload["feature_columns"]

        self.target_column = payload["target_column"]

        self.task_type = payload["task_type"]

