#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-$(pwd)}"
cd "$ROOT"
export ROOT

mkdir -p env logs/setup run

CONDA_BIN="${CONDA_BIN:-}"
if [[ -z "$CONDA_BIN" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BIN="$(command -v conda)"
  elif [[ -x /data/workplace/miniconda/bin/conda ]]; then
    CONDA_BIN="/data/workplace/miniconda/bin/conda"
  fi
fi
if [[ -z "$CONDA_BIN" || ! -x "$CONDA_BIN" ]]; then
  echo "conda not found" >&2
  exit 1
fi

R_ENV="$ROOT/env/r44"
R_LIB="$ROOT/env/Rlib_r44"
DOTNET_ROOT="$ROOT/env/dotnet"
export DOTNET_ROOT
export PATH="$R_ENV/bin:$DOTNET_ROOT:$PATH"
export R_LIBS_USER="$R_LIB"

if [[ ! -x "$DOTNET_ROOT/dotnet" ]] || ! "$DOTNET_ROOT/dotnet" --list-runtimes 2>/dev/null | grep -q 'Microsoft.NETCore.App 8'; then
  curl -fsSL https://dot.net/v1/dotnet-install.sh -o env/dotnet-install.sh
  bash env/dotnet-install.sh --channel 8.0 --install-dir "$DOTNET_ROOT"
fi

if [[ ! -x "$R_ENV/bin/Rscript" ]]; then
  "$CONDA_BIN" create -y -p "$R_ENV" -c conda-forge \
    r-base=4.4 \
    r-remotes \
    r-jsonlite \
    r-data.table \
    r-dplyr \
    r-tidyr \
    r-stringr \
    r-readxl \
    r-writexl \
    r-r6 \
    r-fs \
    r-openssl \
    r-curl \
    r-xml2 \
    r-systemfonts \
    r-textshaping \
    r-ragg \
    r-ggplot2 \
    r-devtools \
    make \
    cmake \
    pkg-config \
    zlib
fi

if [[ ! -x "$R_ENV/bin/x86_64-conda-linux-gnu-cc" ]]; then
  "$CONDA_BIN" install -y -p "$R_ENV" -c conda-forge \
    gcc_linux-64 \
    gxx_linux-64 \
    gfortran_linux-64
fi

if [[ ! -e "$R_ENV/lib/libz.so" ]]; then
  if [[ -e "$R_ENV/lib/libz.so.1.3.2" ]]; then
    ln -s libz.so.1.3.2 "$R_ENV/lib/libz.so"
  elif [[ -e "$R_ENV/lib/libz.so.1" ]]; then
    ln -s libz.so.1 "$R_ENV/lib/libz.so"
  fi
fi

if [[ ! -e "$R_ENV/lib/libz.so" && ! -e "$R_ENV/lib/libz.so.1" ]]; then
  "$CONDA_BIN" install -y -p "$R_ENV" -c conda-forge zlib
fi

dotnet --info
"$R_ENV/bin/Rscript" - <<'RS'
root <- normalizePath(Sys.getenv("ROOT", unset = getwd()), winslash = "/", mustWork = TRUE)
local_lib <- Sys.getenv("R_LIBS_USER")
dir.create(local_lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(local_lib, .libPaths()))
options(repos = c(CRAN = "https://cloud.r-project.org"))
options(Ncpus = max(1L, parallel::detectCores(logical = TRUE) - 1L))
Sys.setenv(DOTNET_ROOT = file.path(root, "env", "dotnet"))
Sys.setenv(PATH = paste(Sys.getenv("DOTNET_ROOT"), Sys.getenv("PATH"), sep = .Platform$path.sep))

message("R version: ", R.version.string)
message("R library paths:")
print(.libPaths())

if (!requireNamespace("remotes", quietly = TRUE)) {
  install.packages("remotes", lib = local_lib)
}

install_cran_if_missing <- function(pkgs) {
  missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing)) {
    message("Installing CRAN packages: ", paste(missing, collapse = ", "))
    install.packages(missing, lib = local_lib)
  }
}

install_url_if_missing <- function(pkg, url, dependencies = FALSE) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    message("Installing ", pkg, " from ", url)
    remotes::install_url(
      url,
      lib = local_lib,
      dependencies = dependencies,
      upgrade = "never",
      build_vignettes = FALSE
    )
  }
}

install_cran_if_missing(c(
  "readr", "openxlsx", "gridtext", "ggtext",
  "cowplot", "checkmate", "fitdistrplus", "ggh4x", "ggnewscale",
  "patchwork", "jpeg", "png", "markdown", "litedown",
  "showtext", "sysfonts"
))

install_url_if_missing(
  "rSharp",
  "https://github.com/Open-Systems-Pharmacology/rSharp/archive/refs/tags/v1.1.2.tar.gz",
  dependencies = TRUE
)
install_url_if_missing(
  "ospsuite.utils",
  "https://github.com/Open-Systems-Pharmacology/OSPSuite.RUtils/archive/refs/tags/v1.11.0.tar.gz",
  dependencies = TRUE
)
install_url_if_missing(
  "tlf",
  "https://github.com/Open-Systems-Pharmacology/TLF-Library/archive/refs/tags/v1.6.2.tar.gz"
)
install_url_if_missing(
  "ospsuite.plots",
  "https://github.com/Open-Systems-Pharmacology/OSPSuite.Plots/archive/refs/tags/v1.1.0.tar.gz"
)
install_url_if_missing(
  "ospsuite",
  "https://github.com/Open-Systems-Pharmacology/OSPSuite-R/archive/refs/tags/v12.4.2.tar.gz"
)

available <- requireNamespace("ospsuite", quietly = TRUE)
cat("ospsuite_available=", available, "\n", sep = "")
if (available) {
  cat("ospsuite_version=", as.character(utils::packageVersion("ospsuite")), "\n", sep = "")
  ext <- system.file("extdata", package = "ospsuite")
  cat("ospsuite_extdata=", ext, "\n", sep = "")
  writeLines(c(
    paste0("ospsuite_version=", as.character(utils::packageVersion("ospsuite"))),
    paste0("ospsuite_extdata=", ext),
    capture.output(sessionInfo())
  ), file.path(root, "env", "r44_sessionInfo.txt"))
}
RS
