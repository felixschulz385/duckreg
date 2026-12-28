# File name ending of the wheel for this system, as attached to each release; NULL if there is none.
wheel_platform <- function(os = Sys.info()[["sysname"]], machine = Sys.info()[["machine"]]) {
  switch(paste(os, tolower(gsub("-", "_", machine))),
    "Linux x86_64" = "manylinux_2_28_x86_64",
    "Darwin x86_64" = "macosx_11_0_x86_64",
    "Darwin arm64" = "macosx_11_0_arm64",
    "Windows x86_64" = "win_amd64"
  )
}

core_source <- function(version, platform = wheel_platform()) {
  repo <- "https://github.com/felixschulz385/omnireg"
  if (length(unclass(version)[[1]]) > 3) return(paste0("omnireg @ git+", repo)) # development version
  if (is.null(platform)) return(sprintf("omnireg @ git+%s@v%s", repo, version)) # built here, needs Rust
  sprintf("omnireg @ %s/releases/download/v%s/omnireg-%s-cp310-abi3-%s.whl", repo, version, version, platform)
}

.onLoad <- function(libname, pkgname) {
  reticulate::py_require(c(core_source(utils::packageVersion(pkgname)), "pyarrow"), python_version = ">=3.10")
}
