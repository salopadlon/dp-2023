#!/usr/bin/env bash
set -e

# Virtual framebuffer X server with GLX (Mesa software rendering).
Xvfb :99 -screen 0 1280x800x24 +extension GLX +render -noreset &
XVFB_PID=$!

export DISPLAY=:99
export LIBGL_ALWAYS_SOFTWARE=1
export GALLIUM_DRIVER=llvmpipe

# Wait until the X server is ready.
for _ in $(seq 1 30); do
    if xdpyinfo -display :99 >/dev/null 2>&1; then
        break
    fi
    sleep 0.1
done

# Lightweight WM so the cloudrunner window is decorated/movable.
fluxbox >/dev/null 2>&1 &

# VNC server. macOS Screen Sharing refuses connections to passwordless servers,
# so set a password (default "cloudrunner", overridable via VNC_PASSWORD env var).
# Bound to localhost only via docker -p, so the password is just to satisfy the
# client — not a real security boundary.
: "${VNC_PASSWORD:=cloudrunner}"
mkdir -p /root/.vnc
x11vnc -storepasswd "$VNC_PASSWORD" /root/.vnc/passwd >/dev/null
x11vnc -display :99 -rfbauth /root/.vnc/passwd -forever -shared -rfbport 5900 -quiet &

# Run the app.
cd /app/build
exec ./cloudrunner