core_source <- function(version) {
  repo <- "https://github.com/felixschulz385/omnireg"
  if (length(unclass(version)[[1]]) > 3) return(paste0("omnireg @ git+", repo)) # development version
  sprintf("omnireg @ %s/releases/download/v%s/omnireg-%s-py3-none-any.whl", repo, version, version)
}

.onLoad <- function(libname, pkgname) {
  reticulate::py_require(c(core_source(utils::packageVersion(pkgname)), "pyarrow"), python_version = ">=3.10")
}
