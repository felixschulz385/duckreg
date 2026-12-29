# Time R fixest on a parquet file for the omnireg benchmark suite.
# Usage: Rscript fixest_worker.R request.json   (written by benchlib.run_fixest)
# Each timed iteration reads the parquet file and fits the model, matching the
# Python packages, whose timers also start from the file.

args <- commandArgs(trailingOnly = TRUE)
req <- jsonlite::fromJSON(args[[1]])
suppressPackageStartupMessages({
  library(fixest)
  library(arrow)
})

fixest::setFixest_nthreads(req$threads)
data.table::setDTthreads(req$threads)
arrow::set_cpu_count(req$threads)

vcov <- if (req$vcov == "HC1") {
  "hetero"
} else if (req$vcov == "iid") {
  "iid"
} else {
  stats::as.formula(paste0("~", req$cluster))
}
fml <- stats::as.formula(req$formula)
total <- req$warmups + req$repetitions
measurements <- vector("list", total)
read_seconds <- numeric(total)
fit <- NULL

for (i in seq_len(total)) {
  rm(fit)
  invisible(gc())
  started <- proc.time()
  df <- as.data.frame(arrow::read_parquet(req$parquet))
  read_seconds[[i]] <- unname((proc.time() - started)[["elapsed"]])
  fit <- feols(fml, data = df, vcov = vcov)
  elapsed <- proc.time() - started
  rm(df)
  phase <- if (req$warmups == 0 || i <= req$warmups) "cold" else "steady"
  measurements[[i]] <- list(
    phase = phase, iteration = i - 1L,
    wall_seconds = unname(elapsed[["elapsed"]]),
    cpu_seconds = unname(elapsed[["user.self"]] + elapsed[["sys.self"]])
  )
}

table <- coeftable(fit)
clean <- function(x) {
  x <- sub("^fit_", "", x)  # fixest prefixes instrumented regressors
  x[x == "(Intercept)"] <- "Intercept"
  x
}
coefficients <- as.list(setNames(table[, "Estimate"], clean(rownames(table))))
standard_errors <- as.list(setNames(table[, "Std. Error"], clean(rownames(table))))

jsonlite::write_json(list(
  measurements = measurements,
  coefficients = coefficients,
  standard_errors = standard_errors,
  nobs = nobs(fit),
  extra = list(
    median_read_seconds = median(tail(read_seconds, req$repetitions)),
    r_version = R.version.string,
    fixest_version = as.character(packageVersion("fixest")),
    arrow_version = as.character(packageVersion("arrow"))
  )
), req$output, auto_unbox = TRUE, digits = NA)
