#!/bin/sh
if [ "$1" = --help ]; then
    echo --ro-bind-fd --bind-fd --seccomp
    exit 0
fi
. "$0.script"
