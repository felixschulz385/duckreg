#' Least squares with fixed effects, instruments and mediation
#'
#' The formula decides which model is fitted. The result is an
#' ordinary R list, which can be saved with [saveRDS()].
#'
#' @param fml A formula with up to three parts, as in `fixest`:
#'   `outcome ~ regressors | fixed effects | endogenous ~ instruments`.
#'   Mark mediators with `via()`, for example `y ~ x + via(m1, m2) | unit`.
#'   Transformations: `log()`, `log1p()`, `exp()`, `sqrt()`, powers and `I()`.
#'   Factors: `i(f)`, `i(f, x)` and `i(f, ref = 2000)` give one coefficient per
#'   level, as in `fixest`. Text and factor columns are read as `i(f)`, with
#'   their levels in alphabetical order.
#'   `sunab(cohort, year)` is the event study of Sun and Abraham (2021) for
#'   staggered treatment: one coefficient per period relative to the treatment.
#'   `cohort` is the year of treatment, for never-treated units a year after the
#'   last one, or a value named as in `ref.c = 0`. `ref.p = -1` is the reference
#'   period. [aggregate()][aggregate.omnireg] gives the average effect on the
#'   treated. `etwfe(cohort, year)` is the same for extended two-way fixed
#'   effects (Wooldridge 2021): it compares with all untreated periods, and has
#'   effects from the treatment on only.
#'   The outcome `lp(y, 0:5)` gives local projections: one fit of
#'   `f(y, h) - l(y)` per horizon `h`, which needs `panel`. With
#'   `lp(y, -3:5, clean = treated)` the sample of each is the units treated at
#'   that time and those still untreated at the horizon.
#'   Other R functions, such as `poly()`, are not available.
#' @param data A data frame, an Arrow table, or the path of a Parquet, CSV,
#'   JSON or Feather file, or of a folder of Parquet files.
#' @param vcov Standard errors: `"HC1"` (default, same as `"hetero"`), `"iid"`,
#'   `"HC2"`, `"HC3"`, `"none"`, or a cluster formula (as a one- or two-sided
#'   formula or a string) with up to four terms after simplification, such as
#'   `~unit`, `~unit + year`, `~firm^year + state`, or `cluster ~ firm + year`.
#'   Backticks keep names with operators or spaces literally.
#'   `near(year, 3)` allows errors to be correlated if the years are at most 3
#'   apart: `~firm^near(year, 3)`, or `NW(3) ~ firm + year`, is Newey-West for
#'   panels, and `~near(year, 3)`, or `DK(3) ~ year`, is Driscoll-Kraay. With
#'   `panel`, `"NW(3)"` and `"DK(3)"` are enough. Without a lag, as in `"NW"`
#'   and `"DK"`, it is `floor(T^0.25)` for `T` periods.
#'   `dist(lat, lon, 50)` allows errors to be correlated if the places are at
#'   most 50 km apart: `~dist(lat, lon, 50)` is `conley(50) ~ lat + lon`, and
#'   `~dist(lat, lon, 50)^year + firm` combines it with others. `near()` and
#'   `dist()` are not for mediation.
#' @param subset Condition that selects rows, as a formula:
#'   `~ year >= 2000 & state %in% c("CA", "NY")`. It can use the columns of
#'   `data`, but no other R objects. A comparison with a missing value is
#'   missing, also with `%in%`, and such rows are left out. SQL text also works:
#'   `"year BETWEEN 2000 AND 2010"`.
#' @param engine `"memory"` keeps the prepared data in memory, `"duckdb"` also
#'   works with data larger than memory. `"auto"` chooses by the size of the data.
#' @param threads Number of threads for DuckDB.
#' @param memory_limit Memory limit for DuckDB, such as `"8GB"`.
#' @param ssc Small-sample correction, as a list with any of the arguments of
#'   `fixest::ssc()`, or a call to that function. `K.adj = TRUE` multiplies the
#'   variance by `(N-1)/(N-K)`, or by `N/(N-K)` for robust standard errors.
#'   `K.fixef` says which levels of the fixed effects `K` counts:
#'   `"nonnested"` (default, all but those nested in clusters), `"full"` or
#'   `"none"`. `G.adj = TRUE` multiplies clustered variances by `G/(G-1)`.
#'   `G.df` says which `G` several cluster terms use: `"min"` (default, the
#'   smallest) or `"conventional"` (each its own). `K.exact` and `t.df` can only
#'   have their defaults.
#' @param weights Column with the weight of each row, as a formula: `~pop`, or a
#'   transformation of one, such as `~log(pop)`. Rows with a missing weight or a
#'   weight of zero are dropped, the latter with a warning.
#' @param weights_type `"aweights"` (default): analytic weights as in `lm()` and
#'   `fixest`, inverse to the variance of the error, for example the number of
#'   people behind a mean. Only their relative size matters. `"fweights"`:
#'   frequency weights, whole numbers; a row with weight 3 counts as three equal
#'   rows.
#'
#' @param panel The unit and then the time, `~ firm + year`. The formula can
#'   then use lags `l(x, k)`, leads `f(x, k)` and differences `d(x, k)`, as in
#'   `fixest`. A lag is the value at time `t - k`, not `k` rows earlier, and it
#'   sees all rows of `data`, also those that `subset` removes. The time must be
#'   whole numbers and counts in steps of 1. The `vcov` shorthands `"NW"` and
#'   `"DK"` also take their columns from here.
#'
#' @return A list of class `omnireg` with `coefficients`, `vcov`, `nobs`,
#'   `df.residual`, `estimator`, `formula`, `se_type`, `fixef_vars`, `dropped`
#'   (collinear terms), `fit_stats` (RMSE, R2, adjusted and within R2,
#'   log-likelihood, AIC and BIC), `first_stage` (instruments), `equations` and
#'   `effects` (mediation), `weights` and `weights_type` (only with weights),
#'   `panel` (only with a panel), `aggregates` (only with `sunab()` or `etwfe()`), `n_periods` (only with `near()`, `NW` or `DK`)
#'   and `core_version`. For mediation, `coefficients` are those
#'   of the outcome equation, and `effects` has the direct, indirect and total
#'   effects.
#'
#'   For several horizons in `lp()`, a list of class `omnireg_lp` whose element
#'   `fits` has one such model per horizon. `tidy()` joins their coefficients.
#' @examples
#' \dontrun{
#' m <- ols(y ~ x + w | unit + year, "panel.parquet", vcov = ~unit)
#' summary(m)
#' ols(y ~ x | unit | d ~ z, panel, vcov = ~unit)
#' ols(lp(y, -3:5, clean = treated) ~ d(treated) | year, df, vcov = ~unit, panel = ~ unit + year)
#' }
#' @useDynLib omnireg, .registration = TRUE
#' @export
ols <- function(fml, data, vcov = "HC1", subset = NULL, engine = "auto",
                threads = NULL, memory_limit = NULL, ssc = NULL,
                weights = NULL, weights_type = "aweights", panel = NULL) {
  text <- formula_text(fml)
  if (!is.character(engine) || length(engine) != 1 || !engine %in% c("auto", "memory", "duckdb")) {
    stop("`engine` must be \"auto\", \"memory\" or \"duckdb\"", call. = FALSE)
  }
  if (!is.null(threads) && !(is.numeric(threads) && length(threads) == 1 && threads >= 1)) {
    stop("`threads` must be a positive number", call. = FALSE)
  }
  options <- list(
    vcov = enc2utf8(vcov_text(vcov)), subset = subset_text(subset), ssc = ssc_options(ssc),
    weights = weights_text(weights), weights_type = weights_type,
    panel = panel_text(panel)
  )
  json <- .unwrap_result(.Call(C_model_spec, enc2utf8(text), to_json(options)))
  spec <- jsonlite::fromJSON(json, simplifyVector = FALSE)
  if (length(spec$lp$horizons) > 1) {
    fits <- lapply(spec$outcomes, function(y) {
      one <- stats::as.formula(paste(y$name, "~", sub("^[^~]*~", "", text)))
      tryCatch(
        ols(one, data, vcov, subset, engine, threads, memory_limit, ssc, weights, weights_type, panel),
        error = function(e) stop(y$name, ": ", conditionMessage(e), call. = FALSE)
      )
    })
    return(structure(list(fits = stats::setNames(fits, unlist(spec$lp$horizons))), class = "omnireg_lp"))
  }

  source <- as_source(data)
  db <- open_database()
  on.exit(close_database(db))
  source$register(db$con)
  rows <- source$nrow
  if (is.null(rows)) rows <- DBI::dbGetQuery(db$con, sprintf("SELECT count(*)::DOUBLE FROM %s", source$relation))[[1]]
  plan <- plan_resources(db$con, rows, spec, threads, memory_limit)
  if (!is.null(plan$db_name)) { # too large for a database in memory
    close_database(db)
    db <- open_database(plan$db_name)
    source$register(db$con)
  }
  settings <- list(
    threads = if (is.null(threads)) plan$threads else as.integer(threads),
    memory_limit = if (is.null(memory_limit)) plan$memory_limit else memory_limit,
    temp_directory = plan$temp_directory
  )
  for (name in names(settings)) {
    if (!is.null(settings[[name]])) {
      DBI::dbExecute(db$con, sprintf("SET %s = %s", name, DBI::dbQuoteString(db$con, as.character(settings[[name]]))))
    }
  }
  fit <- fit_spec(db$con, source$relation, json, list(engine = engine, n_rows = whole(rows)))
  for (w in fit$warnings) warning(w, call. = FALSE)
  new_omnireg(fit, spec, text)
}

open_database <- function(path = ":memory:") {
  con <- suppressMessages(DBI::dbConnect(duckdb::duckdb(dbdir = path)))
  DBI::dbExecute(con, "SET preserve_insertion_order = false")
  list(con = con, path = path)
}

close_database <- function(db) {
  DBI::dbDisconnect(db$con, shutdown = TRUE)
  if (db$path != ":memory:") unlink(paste0(db$path, c("", ".wal", ".tmp")), recursive = TRUE)
}

# How much memory DuckDB gets, and whether its database is a file.
plan_resources <- function(con, rows, spec, threads, memory_limit) {
  env <- Sys.getenv()
  scratch <- c(env[names(env) %in% c("OMNIREG_SCRATCH", "SLURM_TMPDIR")], tempdir())
  columns <- c("outcomes", "exogenous", "endogenous", "instruments", "mediators")
  request <- list(
    machine = list(physical = whole(physical_memory(con)), env = as.list(env[startsWith(names(env), "SLURM_")])),
    n_rows = whole(rows), n_effects = length(spec$effects), n_columns = plan_columns(spec, sum(lengths(spec[columns])) + !is.null(spec$weights)),
    memory_limit = memory_limit, threads = if (!is.null(threads)) as.integer(threads),
    max_temp_directory_size = NULL,
    scratch = lapply(unname(scratch[dir.exists(scratch)]), function(d) list(d, NULL)) # free space: unknown to R
  )
  if (!length(request$machine$env)) request$machine$env <- NULL
  from_core(.Call(C_plan, enc2utf8(to_json(request))))
}

# With lags, DuckDB also holds a table of the model's columns, unit, time and lags.
plan_columns <- function(spec, n) {
  shifts <- list()
  walk <- function(node) {
    if (!is.list(node)) return(invisible())
    if (identical(node[[1]], "shift")) shifts[[length(shifts) + 1]] <<- node else lapply(node, walk)
  }
  lapply(spec[c("outcomes", "exogenous", "endogenous", "instruments", "mediators")], function(terms) {
    lapply(terms, function(t) walk(t$expr))
  })
  # lp(y, h, clean = treated) adds the column and two shifts of it
  if (length(shifts)) 2 * n + length(unique(shifts)) + 2 + 3 * !is.null(spec$lp$clean) else n
}

physical_memory <- function(con) {
  if (file.exists("/proc/meminfo")) {
    return(1024 * as.numeric(gsub("\\D", "", readLines("/proc/meminfo", 1))))
  }
  # DuckDB takes 80 percent of the installed memory, and shows it as "12.7 GiB"
  limit <- strsplit(DBI::dbGetQuery(con, "SELECT current_setting('memory_limit')")[[1]], " ")[[1]]
  round(as.numeric(limit[1]) * 1024^match(limit[2], c("KiB", "MiB", "GiB", "TiB")) / 0.8)
}

is_call_to <- function(e, op) is.call(e) && identical(e[[1]], as.name(op))

deparse_line <- function(e) paste(deparse(e, width.cutoff = 500L, control = NULL), collapse = " ")

to_text <- function(e) {
  gsub("\"([^\"']*)\"", "'\\1'", deparse_line(e)) # double quotes are column names in SQL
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

vcov_text <- function(vcov) {
  if (inherits(vcov, "formula")) return(to_text(vcov))
  if (is.character(vcov) && length(vcov) == 1L && !is.na(vcov)) return(vcov)
  stop("`vcov` must be a formula such as ~unit or a string such as \"HC1\"", call. = FALSE)
}

# The core has the names of pyfixest: k_adj for K.adj.
ssc_options <- function(ssc) {
  if (!length(ssc)) return(NULL)
  known <- c("K.adj", "K.fixef", "G.adj", "G.df")
  if (!is.list(ssc) || !all(names(ssc) %in% c(known, "K.exact", "t.df")) || is.null(names(ssc))) {
    stop("`ssc` must be a list with any of ", paste(known, collapse = ", "), call. = FALSE)
  }
  if (!is.null(ssc$K.exact) && !isFALSE(ssc$K.exact) || !is.null(ssc$t.df) && !identical(ssc$t.df, "min")) {
    stop("`ssc` supports only K.exact = FALSE and t.df = \"min\"", call. = FALSE)
  }
  ssc <- unclass(ssc)[intersect(names(ssc), known)]
  stats::setNames(ssc, sub("^K_", "k_", sub(".", "_", names(ssc), fixed = TRUE)))
}

weights_text <- function(weights) {
  if (is.null(weights)) return(NULL)
  if (inherits(weights, "formula") && length(weights) == 2L) return(enc2utf8(deparse_line(weights)))
  if (is.character(weights) && length(weights) == 1L && !is.na(weights)) return(enc2utf8(weights))
  stop("`weights` must be a one-sided formula such as ~pop", call. = FALSE)
}

subset_text <- function(subset) {
  if (is.null(subset)) return(NULL)
  if (inherits(subset, "formula") && length(subset) == 2L) return(enc2utf8(deparse_line(subset)))
  if (is.character(subset) && length(subset) == 1L && !is.na(subset)) return(enc2utf8(subset))
  stop("`subset` must be a one-sided formula such as ~ year >= 2000 or SQL text", call. = FALSE)
}

panel_text <- function(panel) {
  if (is.null(panel)) return(NULL)
  if (inherits(panel, "formula") && length(panel) == 2L) return(enc2utf8(deparse_line(panel)))
  if (is.character(panel) && length(panel) == 1L && !is.na(panel)) return(enc2utf8(panel))
  stop("`panel` must be a one-sided formula such as ~ firm + year", call. = FALSE)
}

# The table expression that DuckDB reads, and how to make it known to a connection.
as_source <- function(data) {
  if (is.data.frame(data)) {
    # DuckDB refuses the whole data frame if it cannot read one column
    readable <- vapply(data, function(v) is.atomic(v) && is.null(dim(v)) && !is.complex(v), logical(1))
    data <- as.data.frame(data)[readable]
    # DuckDB takes x and X for the same column; the core refuses X if there is an X_1
    unique <- make.unique(tolower(names(data)), sep = "_")
    names(data) <- paste0(names(data), substring(unique, nchar(names(data)) + 1))
    return(list(
      relation = "omnireg_data", nrow = nrow(data),
      register = function(con) duckdb::duckdb_register(con, "omnireg_data", data)
    ))
  }
  if (is.character(data) && length(data) == 1 && !is.na(data)) {
    path <- path.expand(data)
    if (!file.exists(path)) stop("`data` not found: ", path, call. = FALSE)
    if (!grepl("\\.(feather|arrow)$", path, ignore.case = TRUE) || dir.exists(path)) {
      return(list(relation = file_relation(path), register = function(con) NULL))
    }
    need_arrow("read Feather files")
    data <- arrow::read_ipc_file(path, as_data_frame = FALSE)
  }
  if (!inherits(data, c("ArrowTabular", "Dataset", "arrow_dplyr_query"))) {
    stop("`data` must be a data frame, an Arrow table or a path", call. = FALSE)
  }
  need_arrow("read Arrow tables")
  list(
    relation = "omnireg_data",
    register = function(con) duckdb::duckdb_register_arrow(con, "omnireg_data", data)
  )
}

need_arrow <- function(what) {
  if (!requireNamespace("arrow", quietly = TRUE)) stop("Install the package arrow to ", what, call. = FALSE)
}

file_relation <- function(path) {
  quoted <- gsub("'", "''", enc2utf8(normalizePath(path, "/", mustWork = FALSE)), fixed = TRUE)
  if (dir.exists(path)) return(sprintf("read_parquet('%s/**/*.parquet')", quoted))
  readers <- c(
    "parquet(\\.gz)?" = "read_parquet", "[ct]sv(\\.gz)?" = "read_csv_auto", "json|ndjson|jsonl" = "read_json_auto"
  )
  found <- vapply(names(readers), function(p) grepl(sprintf("\\.(%s)$", p), path, ignore.case = TRUE), logical(1))
  if (!any(found)) stop("`data` has an unsupported file type: ", basename(path), call. = FALSE)
  sprintf("%s('%s')", readers[found][1], quoted)
}

rename_intercept <- function(x) replace(x, x == "Intercept", "(Intercept)")

equation <- function(fit) {
  names <- rename_intercept(as.character(fit$coef_names))
  list(
    coefficients = stats::setNames(as.numeric(fit$coefficients), names),
    vcov = if (!is.null(fit$vcov)) {
      matrix(as.numeric(fit$vcov), length(names), dimnames = list(names, names))
    },
    nobs = fit$n_obs,
    df.residual = fit$df_t,
    se_type = if (!is.null(fit$vcov)) fit$se_type,
    fit_stats = lapply(fit$fit_stats, function(v) if (is.null(v)) NA_real_ else v),
    factor_terms = if (length(fit$factor_terms)) lapply(fit$factor_terms, as.character) else list()
  )
}

first_stage <- function(fit, instruments) {
  f <- fit$f_statistic
  k <- sum(fit$coef_names %in% instruments)
  c(equation(fit), list(
    instruments = instruments, f_statistic = f,
    f_pvalue = if (!is.null(f)) if (fit$df_t > 0) stats::pf(f, k, fit$df_t, lower.tail = FALSE) else NaN
  ))
}

effects_table <- function(effects, exposures, mediators) {
  row <- function(type, exposure, mediator, key, at) {
    se <- effects[[paste0(key, "_se")]]
    data.frame(
      effect_type = type, exposure = exposure, mediator = mediator,
      estimate = as.numeric(effects[[key]][at]), std_error = if (is.null(se)) NA_real_ else as.numeric(se[at])
    )
  }
  rows <- lapply(seq_along(exposures), function(j) {
    x <- exposures[j]
    indirect <- lapply(seq_along(mediators), function(k) row("indirect", x, mediators[k], "indirect", cbind(j, k)))
    do.call(rbind, c(
      list(row("direct", x, "", "direct", j)), indirect,
      list(row("total_indirect", x, "", "total_indirect", j), row("total", x, "", "total", j))
    ))
  })
  out <- do.call(rbind, rows)
  se <- replace(out$std_error, !(out$std_error > 0), NA)
  out$z_stat <- out$estimate / se
  out$p_value <- 2 * stats::pnorm(-abs(out$z_stat))
  out$ci_lower <- out$estimate - stats::qnorm(0.975) * se
  out$ci_upper <- out$estimate + stats::qnorm(0.975) * se
  out
}

new_omnireg <- function(fit, spec, text) {
  labels <- function(terms) vapply(terms, function(t) t$name, "")
  # the core reports equations as pairs of a name and a fit
  pairs <- function(x, f, ...) {
    if (!length(x)) return(list())
    stats::setNames(lapply(x, function(p) f(p[[2]], ...)), vapply(x, function(p) p[[1]], ""))
  }
  main <- equation(fit)
  mediators <- pairs(fit$mediators, equation)
  dropped <- c(unlist(pairs(fit$mediators, function(eq) eq$dropped_collinear)), fit$dropped_collinear)
  structure(c(main, list(
    estimator = if (length(spec$endogenous)) "2SLS" else if (length(spec$mediators)) "mediation" else "OLS",
    formula = text,
    fixef_vars = as.character(labels(spec$effects)),
    cluster = if (!is.null(fit$vcov_meta$formula)) {
      fit$vcov_meta$formula # near() with the lag that was used, or dist()
    } else if (length(spec$dependence)) {
      paste(vapply(spec$dependence, function(t) paste(t, collapse = "^"), ""), collapse = " + ")
    },
    dropped = unique(as.character(unname(dropped))),
    first_stage = pairs(fit$first_stages, first_stage, fit$instruments),
    equations = if (length(mediators)) {
      c(stats::setNames(mediators, paste0("mediator:", names(mediators))), list(outcome = main))
    },
    effects = if (!is.null(fit$effects)) {
      effects_table(fit$effects, labels(spec$exogenous), labels(spec$mediators))
    },
    core_version = as.character(utils::packageVersion("omnireg"))
  ), if (!is.null(spec$weights)) {
    list(weights = spec$weights$term$name, weights_type = spec$weights$type)
  }, if (!is.null(fit$vcov_meta$n_periods)) {
    list(n_periods = fit$vcov_meta$n_periods)
  }, if (length(fit$aggregates)) {
    list(aggregates = fit$aggregates)
  }, if (!is.null(spec$panel)) {
    list(panel = paste(spec$panel$unit, spec$panel$time, sep = " + "))
  }), class = "omnireg")
}
