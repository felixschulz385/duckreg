new_test_con <- function() {
  con <- suppressMessages(DBI::dbConnect(duckdb::duckdb()))
  con
}

test_that("query handles doubles, text, NULL, and empty results; register round-trips", {
  con <- new_test_con()
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

  cols <- omnireg:::.test_query(
    con,
    paste(
      "SELECT",
      "1.5::DOUBLE AS a,",
      "'hello'::VARCHAR AS b,",
      "NULL::DOUBLE AS c,",
      "NULL::VARCHAR AS d,",
      "'café'::VARCHAR AS e,",
      "''::VARCHAR AS f"
    )
  )
  expect_length(cols, 6L)
  expect_identical(cols[[1L]], 1.5)
  expect_identical(cols[[2L]], "hello")
  expect_identical(cols[[3L]], NA_real_)
  expect_identical(cols[[4L]], NA_character_)
  expect_identical(cols[[5L]], "café")
  expect_identical(cols[[6L]], "")

  empty <- omnireg:::.test_query(
    con,
    "SELECT 1.0::DOUBLE AS a, 'x'::VARCHAR AS b WHERE 1 = 0"
  )
  expect_identical(empty, list(numeric(0), character(0)))

  expect_error(
    omnireg:::.test_query(con, "SELECT 1::INTEGER AS a"),
    "unsupported column type"
  )

  omnireg:::.test_execute(con, "CREATE TEMP TABLE t_exec (x DOUBLE)")
  omnireg:::.test_execute(con, "INSERT INTO t_exec VALUES (10.0), (20.0)")
  expect_identical(
    omnireg:::.test_query(con, "SELECT sum(x)::DOUBLE AS s FROM t_exec")[[1L]],
    30.0
  )

  omnireg:::.test_register(
    con,
    "reg_tbl",
    list(x = c(1.0, 2.5, NA_real_), y = c(4.0, 5.0, 6.0))
  )
  got <- omnireg:::.test_query(con, "SELECT x, y FROM reg_tbl ORDER BY y")
  expect_identical(got[[1L]], c(1.0, 2.5, NA_real_))
  expect_identical(got[[2L]], c(4.0, 5.0, 6.0))

  omnireg:::.test_unregister(con, "reg_tbl")
  expect_error(omnireg:::.test_query(con, "SELECT * FROM reg_tbl"))
})

test_that("failing query matches DBI error message and leaves connection usable", {
  con <- new_test_con()
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

  sql <- "SELECT * FROM table_that_does_not_exist"
  err_dbi <- tryCatch(DBI::dbGetQuery(con, sql), error = function(e) e)
  err_rust <- tryCatch(omnireg:::.test_query(con, sql), error = function(e) e)

  expect_s3_class(err_rust, "error")
  expect_identical(conditionMessage(err_rust), conditionMessage(err_dbi))
  expect_identical(class(err_rust), class(err_dbi))

  expect_error(omnireg:::.test_execute(con, "NOT VALID SQL"))
  expect_identical(
    omnireg:::.test_query(con, "SELECT 42::DOUBLE AS ok")[[1L]],
    42.0
  )
})

run_sigint_child <- function(mode) {
  rscript <- file.path(R.home("bin"), "Rscript")
  ready_file <- tempfile("ready_")
  script_file <- tempfile("child_", fileext = ".R")
  on.exit(unlink(c(ready_file, script_file)), add = TRUE)

  lib_expr <- paste(sprintf("'%s'", gsub("'", "\\\\'", .libPaths(), fixed = TRUE)), collapse = ", ")
  body <- if (mode == "query") {
    "omnireg:::.test_query(con, 'SELECT count(*)::DOUBLE FROM range(1000000000) a, range(1000) b')"
  } else {
    "omnireg:::.test_interrupt_loop(con, 500L)"
  }

  pid_file <- tempfile("pid_")
  on.exit(unlink(pid_file), add = TRUE)

  lines <- c(
    sprintf(".libPaths(c(%s))", lib_expr),
    "suppressPackageStartupMessages(library(omnireg))",
    "con <- suppressMessages(DBI::dbConnect(duckdb::duckdb()))",
    "on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)",
    sprintf("writeLines(as.character(Sys.getpid()), '%s')", gsub("'", "\\\\'", pid_file, fixed = TRUE)),
    sprintf("writeLines('ready', '%s')", gsub("'", "\\\\'", ready_file, fixed = TRUE)),
    sprintf("caught <- tryCatch({ %s; FALSE }, interrupt = function(e) TRUE)", body),
    "if (!isTRUE(caught)) stop('interrupt was not caught')",
    "val <- omnireg:::.test_query(con, 'SELECT 99::DOUBLE AS x')[[1L]]",
    "if (!identical(val, 99.0)) stop('connection unusable after interrupt')",
    "cat('PASS\\n')"
  )
  writeLines(lines, script_file)

  killer_cmd <- sprintf(
    "(i=0; while [ ! -f %s ] || [ ! -f %s ]; do sleep 0.05; i=$((i+1)); [ $i -gt 200 ] && exit 0; done; sleep 0.2; kill -INT $(cat %s)) >/dev/null 2>&1 &",
    shQuote(ready_file), shQuote(pid_file), shQuote(pid_file)
  )
  system2("sh", c("-c", shQuote(killer_cmd)))
  out <- paste(system2(rscript, c("--vanilla", script_file), stdout = TRUE, stderr = TRUE), collapse = "\n")
  expect_match(out, "PASS")
}

test_that("SIGINT interrupts both a long query and a non-query Rust loop cleanly", {
  skip_on_os("windows")
  run_sigint_child("query")
  run_sigint_child("loop")
})

test_that("a Rust panic becomes an R error", {
  expect_error(omnireg:::.test_panic("boom from rust"), "boom from rust")
})

test_that("an R longjmp inside callback outside tryCatch becomes a normal R error and leaves connection usable", {
  con <- new_test_con()
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

  for (i in seq_len(10L)) {
    expect_error(
      omnireg:::.test_callback_error(con),
      "unexpected R error"
    )
  }
  expect_identical(
    omnireg:::.test_query(con, "SELECT 77::DOUBLE AS ok")[[1L]],
    77.0
  )
})

test_that("1,000 calls survive gctorture2", {
  con <- new_test_con()
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

  omnireg:::.test_execute(con, "CREATE TEMP TABLE t_gc (x DOUBLE, s VARCHAR)")
  omnireg:::.test_execute(con, "INSERT INTO t_gc VALUES (1.0, 'a'), (2.0, NULL)")

  old <- gctorture2(step = 200L)
  on.exit(gctorture2(step = old), add = TRUE)

  for (i in seq_len(250L)) {
    res <- omnireg:::.test_query(con, "SELECT x, s FROM t_gc ORDER BY x")
    if (!identical(res[[1L]], c(1.0, 2.0)) || !identical(res[[2L]], c("a", NA_character_))) {
      stop("unexpected query result under gctorture2")
    }
    omnireg:::.test_register(con, "gc_reg", list(v = c(1.0, 2.0)))
    omnireg:::.test_unregister(con, "gc_reg")
    omnireg:::.test_check_interrupt(con)
  }
  succeed()
})
