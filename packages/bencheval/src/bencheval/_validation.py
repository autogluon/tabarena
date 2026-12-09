"""The checks of :mod:`bencheval.schema` as methods of the evaluator, and the fill-in of missing results."""

from __future__ import annotations

import copy

import pandas as pd

from .schema import ResultsSchema, check_dense, check_error, check_results


class ResultsValidationMixin:
    """Checks, cleaning and fill-in for results frames (mixed into :class:`BenchmarkEvaluator`)."""

    def results_schema(self) -> ResultsSchema:
        """The column names of the evaluator as a :class:`~bencheval.schema.ResultsSchema`."""
        return ResultsSchema(
            method=self.method_col,
            task=self.task_col,
            error=self.error_col,
            seed=self.seed_column,
            numeric=tuple(self.columns_to_agg_extra),
            groupby=tuple(self.task_groupby_columns[1:]),
        )

    def verify_data(self, data: pd.DataFrame) -> None:
        """Hold ``data`` against the results contract (:func:`bencheval.schema.check_results`).

        Raises:
            SchemaError: A column is missing, a key is empty or occurs twice, a numeric column is not numeric
                or has a missing value, an error is negative, or a method lacks a task.
        """
        check_results(data, self.results_schema())

    def verify_data_is_dense(self, data: pd.DataFrame) -> None:
        """Hold that every method has a row for every task and seed.

        Raises:
            SchemaError: A method lacks a task or a seed of one.
        """
        check_dense(data, self.results_schema())

    def verify_error(self, data: pd.DataFrame) -> None:
        """Hold that no error is negative.

        Raises:
            SchemaError: The error column has a value below 0.
        """
        check_error(data, self.results_schema())

    def clean_data(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """A copy of ``data`` whose errors between ``negative_error_threshold`` and 0 are set to 0.

        An error just below 0 is a rounding artefact of the metric.

        Raises:
            SchemaError: An error is below the threshold.
        """
        data = copy.deepcopy(data)
        min_error = data[self.error_col].min()
        if min_error < 0:
            if min_error >= self.negative_error_threshold:
                data[self.error_col] = data[self.error_col].clip(0)
            else:
                self.verify_error(data=data)
        return data

    def fillna_data(
        self,
        data: pd.DataFrame,
        df_fillna: pd.DataFrame | None = None,
        fillna_method: str = "worst",
        imputed_col: str | None = None,
    ) -> pd.DataFrame:
        """Fills missing (task, seed, method) rows in data with the (task, seed) row in df_fillna.

        Parameters
        ----------
        data : pd.DataFrame
            The data to fill.
        df_fillna : pd.DataFrame | None, default None
            If specified, will fill methods with missing results in `data` with the results in `df_fillna`.
            If specified, `fillna_method` is ignored.
        fillna_method : str, default "worst"
            Either "worst" or the name of a method in self.method_col.
            If "worst", will fill with the result of the method with the worst error on a given task.
            Ignored if `df_fillna` is specified.
        imputed_col : str | None, default None
            If specified, add (or update) this boolean column: ``True`` for rows filled from
            `df_fillna`, ``False`` for rows already present in `data`. When ``None`` (default), no
            such column is added.

        Returns:
        -------
        pd.DataFrame
            The filled data.

        """
        task_columns = [self.task_col, self.seed_column] if self.seed_column else [self.task_col]

        unique_methods = list(data[self.method_col].unique())

        if df_fillna is None:
            if fillna_method == "worst":
                assert df_fillna is None, "df_fillna must be None if fillna_method='worst'"
                idx_worst = data.groupby(task_columns)[self.error_col].idxmax()
                df_fillna = data.loc[idx_worst]
            elif isinstance(fillna_method, str) and fillna_method in data[self.method_col].unique():
                df_fillna = data.loc[data[self.method_col] == fillna_method]
            else:
                raise AssertionError(
                    f"df_fillna is None and fillna_method {fillna_method!r} is not present in data."
                    f"\n\tValid methods: {list(data[self.method_col].unique())}",
                )
        if self.method_col in df_fillna.columns:
            df_fillna = df_fillna.drop(columns=[self.method_col])

        data = data.set_index([*task_columns, self.method_col], drop=True)

        # Every (task, seed) in df_fillna paired with every method, in that order.
        full_index = pd.MultiIndex.from_frame(
            df_fillna[task_columns].merge(
                pd.Series(data=unique_methods, name=self.method_col),
                how="cross",
            )
        )
        nan_vals = full_index.difference(data.index)

        # Rows that exist come from `data`, the rest from `df_fillna`'s row for their (task, seed).
        # Building both blocks and reindexing is far cheaper than scattering them into a preallocated
        # frame with label-aligned `.loc` assignment.
        fill_rows = df_fillna.set_index(task_columns, drop=True).reindex(nan_vals.droplevel(level=self.method_col))
        fill_rows.index = nan_vals
        df_filled = pd.concat([data, fill_rows[data.columns]]).reindex(full_index)

        if imputed_col is not None:
            # Rows already flagged imputed upstream keep the flag; filled rows are always imputed.
            was_imputed = (
                df_filled[imputed_col].fillna(False).astype(bool) if imputed_col in df_filled.columns else False
            )
            df_filled[imputed_col] = was_imputed | df_filled.index.isin(nan_vals)

        return df_filled.reset_index(drop=False)
