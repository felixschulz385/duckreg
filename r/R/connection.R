# How the compiled core calls back into R. Everything it reads or writes goes through DBI.
# Ctrl-C only counts inside tryCatch: anywhere else in a call of the core it would skip the core's
# own cleanup and end as an error. Each .Call with .host_callbacks therefore suspends interrupts.
.host_try <- function(expr) {
  tryCatch(
    list(0L, allowInterrupts(expr)),
    error = function(e) list(1L, e),
    interrupt = function(e) list(2L, e)
  )
}

.host_callbacks <- list(
  function(con, sql) .host_try({
    DBI::dbExecute(con, sql)
    NULL
  }),
  function(con, sql) .host_try(DBI::dbGetQuery(con, sql)),
  function(con, name, df) .host_try({
    duckdb::duckdb_register(con, name, df)
    NULL
  }),
  function(con, name) .host_try({
    duckdb::duckdb_unregister(con, name)
    NULL
  }),
  function() .host_try({
    .Call(C_check_user_interrupt)
    NULL
  })
)

.unwrap_result <- function(res) {
  status <- res[[1L]]
  if (status == 0L) {
    return(res[[2L]])
  }
  if (status == 1L) {
    stop(res[[2L]], call. = FALSE)
  }
  if (status == 2L) {
    stop(res[[2L]])
  }
  if (status == 3L) {
    .Call(C_raise_interrupt)
  }
  stop("Unexpected status from omnireg.", call. = FALSE)
}

.check_con <- function(con) {
  if (!inherits(con, "duckdb_connection")) {
    stop("`con` must be a duckdb DBI connection.", call. = FALSE)
  }
}

.check_scalar_string <- function(x, arg) {
  if (!is.character(x) || length(x) != 1L || is.na(x)) {
    stop(sprintf("`%s` must be a single non-NA character string.", arg), call. = FALSE)
  }
}

to_json <- function(x) {
  as.character(jsonlite::toJSON(x, auto_unbox = TRUE, null = "null", digits = NA, json_verbatim = TRUE))
}

# jsonlite writes 100000 as 1e+05, which is no whole number for the core
whole <- function(x) structure(format(round(x), scientific = FALSE, trim = TRUE), class = "json")

from_core <- function(res, ...) jsonlite::fromJSON(.unwrap_result(res), ...)

# `spec` stays JSON text: the core reads its own description again
fit_spec <- function(con, relation, spec, options = list()) {
  .check_con(con)
  options <- if (length(options)) to_json(options) else "{}"
  from_core(suspendInterrupts(.Call(C_fit_spec, con, relation, spec, options, .host_callbacks)))
}

.test_execute <- function(con, sql) {
  .check_con(con)
  .check_scalar_string(sql, "sql")
  invisible(.unwrap_result(suspendInterrupts(.Call(C_test_execute, con, sql, .host_callbacks))))
}

.test_query <- function(con, sql) {
  .check_con(con)
  .check_scalar_string(sql, "sql")
  .unwrap_result(suspendInterrupts(.Call(C_test_query, con, sql, .host_callbacks)))
}

.test_register <- function(con, name, cols) {
  .check_con(con)
  .check_scalar_string(name, "name")
  if (!is.list(cols) || length(cols) == 0L || is.null(names(cols)) || any(!nzchar(names(cols)))) {
    stop("`cols` must be a non-empty named list of numeric vectors.", call. = FALSE)
  }
  dbl_cols <- lapply(cols, function(v) {
    if (!is.numeric(v)) {
      stop("All registered columns must be numeric.", call. = FALSE)
    }
    as.double(v)
  })
  lens <- lengths(dbl_cols)
  if (any(lens != lens[[1L]])) {
    stop("All registered columns must have equal length.", call. = FALSE)
  }
  invisible(.unwrap_result(
    suspendInterrupts(.Call(C_test_register, con, name, names(dbl_cols), dbl_cols, .host_callbacks))
  ))
}

.test_unregister <- function(con, name) {
  .check_con(con)
  .check_scalar_string(name, "name")
  invisible(.unwrap_result(suspendInterrupts(.Call(C_test_unregister, con, name, .host_callbacks))))
}

.test_check_interrupt <- function(con) {
  .check_con(con)
  invisible(.unwrap_result(suspendInterrupts(.Call(C_test_check_interrupt, con, .host_callbacks))))
}

.test_interrupt_loop <- function(con, iters = 1000L) {
  .check_con(con)
  invisible(.unwrap_result(suspendInterrupts(.Call(C_test_interrupt_loop, con, as.integer(iters), .host_callbacks))))
}

.test_panic <- function(msg = "panic from test") {
  .check_scalar_string(msg, "msg")
  .unwrap_result(.Call(C_test_panic, msg))
}

.test_callback_error <- function(con) {
  .check_con(con)
  invisible(.unwrap_result(suspendInterrupts(.Call(C_test_callback_error, con, .host_callbacks))))
}
