//! Trial core: OLS and two-way fixed effects on the DuckDB connection of the calling language.
//! Plan: `docs/development/design/compiled-core.md`.

mod host;

pub use host::{Column, Connection, Error, Result};

/// Fit the model in `spec_json` (as written by `omnireg.core.spec.to_json`) on `relation`,
/// a table name or a table expression in SQL such as `read_parquet('x.parquet')`.
///
/// Returns JSON: `coef_names`, `coefficients`, `vcov` (rows), `n_obs`, `df_t`, `se_type`,
/// `dropped_collinear`, `method`, `warnings`. A number that is not finite is `null`.
/// Every temporary object is dropped before it returns, also after an error.
pub fn fit(conn: &mut dyn Connection, relation: &str, spec_json: &str) -> Result<String> {
    let _ = (conn, relation, spec_json);
    Err(Error::Message("not built yet".into()))
}
