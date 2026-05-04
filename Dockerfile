FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Europe/Bratislava

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    pkg-config \
    git \
    qtbase5-dev \
    qttools5-dev \
    libqt5opengl5-dev \
    libpcl-dev \
    libvtk7-qt-dev \
    libvtk7-dev \
    libjsoncpp-dev \
    libomp-dev \
    libxkbcommon-x11-0 \
    libgl1-mesa-glx \
    libgl1-mesa-dri \
    libglapi-mesa \
    libglu1-mesa \
    mesa-utils \
    xvfb \
    x11vnc \
    x11-utils \
    fluxbox \
    && rm -rf /var/lib/apt/lists/*

# jsoncpp on Ubuntu installs to /usr/include/jsoncpp/json/ — the code's
# `#include <jsoncpp/json/json.h>` already matches that layout.

WORKDIR /app
COPY . /app

RUN cmake -B build -S . -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build -j"$(nproc)"

# Data is mounted at runtime: the code expects ./../data/*.ply relative to cwd.
WORKDIR /app/build

# Entrypoint script: starts Xvfb + x11vnc + cloudrunner
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

EXPOSE 5900
CMD ["/usr/local/bin/docker-entrypoint.sh"]