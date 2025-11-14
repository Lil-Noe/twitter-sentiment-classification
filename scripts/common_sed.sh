#!/usr/bin/env bash

# -----------------------------------------
# Script: common_sed.sh
# Description:
#   Detects the OS and adapts the sed version
# ----------------------------------------- 

# Détection automatique du bon sed
if command -v gsed >/dev/null 2>&1; then
    SED=gsed
else
    SED=sed
fi