\name{fit_spec}
\alias{fit_spec}
\title{Fit a Model Specification Using the Compiled Core}
\usage{
fit_spec(con, relation, spec_json)
}
\arguments{
\item{con}{A \code{duckdb} DBI connection.}

\item{relation}{A single character string naming a table or SQL table expression.}

\item{spec_json}{A single character string containing the model specification JSON.}
}
\value{
A named list parsed from the core's JSON result.
}
\description{
Fits a regression model described by \code{spec_json} on \code{relation} using
the DuckDB connection \code{con} and the compiled Rust core.
}
