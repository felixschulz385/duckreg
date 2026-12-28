#' Least squares with fixed effects, instruments and mediation
#'
#' The formula decides which model is fitted. The estimation runs in Python;
#' the result is an ordinary R list, which can be saved with [saveRDS()].
#'
#' @param fml A formula with up to three parts, as in `fixest`:
#'   `outcome ~ regressors | fixed effects | endogenous ~ instruments`.
#'   Mark mediators with `via()`, for example `y ~ x + via(m1, m2) | unit`.
#'   Transformations: `log()`, `log1p()`, `exp()`, `sqrt()`, powers and `I()`.
#'   Other R functions, such as `poly()`, are not available.
#' @param data A data frame, an Arrow table, or the path of a Parquet, CSV,
#'   JSON or Feather file, or of a folder of Parquet files.
#' @param vcov Standard errors: `"HC1"` (default, same as `"hetero"`), `"iid"`,
#'   `"HC2"`, `"HC3"`, `"none"`, or a formula with one or two cluster
#'   variables, such as `~unit` or `~unit + year`.
#' @param subset Condition that selects rows, as SQL text: `"year >= 2000"`.
#' @param engine `"numpy"` works in memory, `"duckdb"` also with data larger
#'   than memory. `"auto"` chooses by the size of the data.
#' @param threads Number of threads for DuckDB.
#' @param memory_limit Memory limit for DuckDB, such as `"8GB"`.
#'
#' @return A list of class `omnireg` with `coefficients`, `vcov`, `nobs`,
#'   `df.residual`, `estimator`, `formula`, `se_type`, `fixef_vars`, `dropped`
#'   (collinear terms), `fit_stats` (RMSE, R2, adjusted and within R2),
#'   `first_stage` (instruments), `equations` and `effects` (mediation), and
#'   `core_version`. For mediation, `coefficients` are those
#'   of the outcome equation, and `effects` has the direct, indirect and total
#'   effects.
#' @examples
#' \dontrun{
#' m <- ols(y ~ x + w | unit + year, "panel.parquet", vcov = ~unit)
#' summary(m)
#' ols(y ~ x | unit | d ~ z, panel, vcov = ~unit)
#' }
#' @export
ols <- function(fml, data, vcov = "HC1", subset = NULL, engine = "auto",
                threads = NULL, memory_limit = NULL) {
  text <- formula_text(fml)
  out <- bridge()$fit(
    text, as_source(data), se_method = se_method(vcov), subset = subset, engine = engine,
    threads = if (!is.null(threads)) as.integer(threads), memory_limit = memory_limit
  )
  for (w in out$warnings) warning(w, call. = FALSE)
  new_omnireg(out, text)
}

bridge <- function() reticulate::import("omnireg.bridge")

is_call_to <- function(e, op) is.call(e) && identical(e[[1]], as.name(op))

to_text <- function(e) {
  text <- paste(deparse(e, width.cutoff = 500L, control = NULL), collapse = " ")
  gsub("\"([^\"']*)\"", "'\\1'", text) # double quotes are column names in SQL
}

formula_text <- function(fml) {
  if (!inherits(fml, "formula") || length(fml) != 3) {
    stop("`fml` must be a formula with an outcome, such as y ~ x", call. = FALSE)
  }
  y <- fml[[2]]
  rhs <- fml[[3]]
  iv <- NULL
  if (is_call_to(y, "~")) { # R reads y ~ x | f | d ~ z as (y ~ x | f | d) ~ z
    if (!is_call_to(y[[3]], "|")) stop("`fml` has two `~` but no `|` between them", call. = FALSE)
    iv <- call("~", y[[3]][[3]], rhs)
    rhs <- y[[3]][[2]]
    y <- y[[2]]
  } else if (is_call_to(rhs, "|") && is_call_to(rhs[[3]], "(") && is_call_to(rhs[[3]][[2]], "~")) {
    iv <- rhs[[3]][[2]]
    rhs <- rhs[[2]]
  }
  if (!is.null(iv) && !is_call_to(rhs, "|")) rhs <- call("|", rhs, 0) # the core expects three parts
  paste0(to_text(y), " ~ ", to_text(rhs), if (!is.null(iv)) paste0(" | (", to_text(iv), ")"))
}

se_method <- function(vcov) {
  if (inherits(vcov, "formula")) {
    if (length(vcov) != 2) stop("`vcov` must be one-sided, such as ~unit", call. = FALSE)
    return(list(CRV1 = to_text(vcov[[2]])))
  }
  choices <- c("HC1", "hetero", "iid", "HC2", "HC3", "none")
  if (!is.character(vcov) || length(vcov) != 1 || !vcov %in% choices) {
    stop("`vcov` must be a formula such as ~unit, or one of ", toString(dQuote(choices, FALSE)), call. = FALSE)
  }
  if (vcov == "hetero") "HC1" else vcov
}

as_source <- function(data) {
  if (is.character(data)) return(path.expand(data))
  # Never through pandas: it turns a missing integer into an ordinary number
  arrow::as_arrow_table(data)
}

rename_intercept <- function(x) replace(x, x == "Intercept", "(Intercept)")

equation <- function(res) {
  names <- rename_intercept(as.character(res$coef_names))
  list(
    coefficients = stats::setNames(as.numeric(res$coefficients), names),
    vcov = if (!is.null(res$vcov)) {
      matrix(as.numeric(unlist(res$vcov)), length(names), byrow = TRUE, dimnames = list(names, names))
    },
    nobs = res$n_obs,
    df.residual = res$df_t,
    se_type = res$se_type,
    fit_stats = res$fit_stats
  )
}

new_omnireg <- function(out, text) {
  spec <- out$model_spec
  structure(c(equation(out$coefficients), list(
    estimator = spec$estimator_type,
    formula = text,
    fixef_vars = as.character(spec$fe_cols),
    cluster = spec$cluster_col,
    dropped = as.character(spec$dropped_collinear),
    first_stage = lapply(out$first_stage, function(s) {
      c(equation(s), list(instruments = s$instrument_names, f_statistic = s$f_statistic, f_pvalue = s$f_pvalue))
    }),
    equations = lapply(out$equations, equation),
    effects = if (!is.null(out$effects)) {
      do.call(rbind, lapply(out$effects, as.data.frame))
    },
    core_version = out$version_info$omnireg_version
  )), class = "omnireg")
}
