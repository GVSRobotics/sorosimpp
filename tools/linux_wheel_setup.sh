#!/bin/bash
# Prepares the manylinux container for the wheel build: vcpkg at the baseline of
# vcpkg.json. Run by cibuildwheel (pyproject.toml).
set -e
dnf install -y --setopt=install_weak_deps=False git zip unzip tar curl perl-IPC-Cmd autoconf automake libtool
# vcpkg's X11 ports (the viewer) build with autotools: autoconf-archive is in EPEL.
dnf install -y epel-release
dnf install -y --setopt=install_weak_deps=False autoconf-archive bison flex gperf pkgconf-pkg-config
# The viewer: GLFW's X11 headers (it loads the libraries at run time), Python for glad.
dnf install -y --setopt=install_weak_deps=False libX11-devel libXrandr-devel libXinerama-devel \
  libXcursor-devel libXi-devel mesa-libGL-devel python3
baseline=$(grep -o '"builtin-baseline": *"[0-9a-f]*"' vcpkg.json | grep -o '[0-9a-f]\{40\}')
if [ ! -d /opt/vcpkg ]; then
  git clone -q https://github.com/microsoft/vcpkg /opt/vcpkg
fi
git -C /opt/vcpkg checkout -q "$baseline"
/opt/vcpkg/bootstrap-vcpkg.sh -disableMetrics
mkdir -p "${VCPKG_DEFAULT_BINARY_CACHE:-/root/.cache/vcpkg/archives}"
