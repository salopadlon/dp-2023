#!/usr/bin/env bash
# Run cloudrunner in Docker. The container runs Xvfb + x11vnc internally;
# you connect via VNC. No host X server needed (no XQuartz on macOS).
#
# Usage:
#   ./run.sh build        # build the image
#   ./run.sh run          # start cloudrunner; opens VNC viewer automatically
#   ./run.sh shell        # open a shell in the container
set -euo pipefail

IMAGE=cloudrunner:latest
DATA_DIR="${DATA_DIR:-$(pwd)/data}"
VNC_PORT="${VNC_PORT:-5900}"
VNC_PASSWORD="${VNC_PASSWORD:-cloudrunner}"
CONTAINER_NAME=cloudrunner

case "${1:-run}" in
    build)
        docker build -t "$IMAGE" .
        ;;
    run)
        # Stop any previous instance.
        docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

        if [ ! -d "$DATA_DIR" ]; then
            echo "warning: $DATA_DIR does not exist — point cloud loading will fail" >&2
            mkdir -p "$DATA_DIR"
        fi

        echo "Starting container, exposing VNC on localhost:${VNC_PORT} (password: ${VNC_PASSWORD})..."
        docker run -d --rm \
            --name "$CONTAINER_NAME" \
            -p "127.0.0.1:${VNC_PORT}:5900" \
            -e VNC_PASSWORD="$VNC_PASSWORD" \
            -v "$DATA_DIR:/app/data:ro" \
            "$IMAGE" >/dev/null

        # Wait for VNC to come up.
        for _ in $(seq 1 30); do
            if nc -z 127.0.0.1 "$VNC_PORT" 2>/dev/null; then
                break
            fi
            sleep 0.2
        done

        case "$(uname -s)" in
            Darwin)
                # macOS Screen Sharing speaks VNC.
                open "vnc://127.0.0.1:${VNC_PORT}"
                ;;
            Linux)
                if command -v vinagre >/dev/null 2>&1; then
                    vinagre "127.0.0.1:${VNC_PORT}" &
                elif command -v remmina >/dev/null 2>&1; then
                    remmina -c "vnc://127.0.0.1:${VNC_PORT}" &
                else
                    echo "Connect any VNC client to 127.0.0.1:${VNC_PORT}"
                fi
                ;;
        esac

        echo "Following container logs (Ctrl-C to detach; container keeps running)..."
        docker logs -f "$CONTAINER_NAME" || true
        ;;
    stop)
        docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
        echo "Stopped."
        ;;
    shell)
        docker run --rm -it \
            -v "$DATA_DIR:/app/data:ro" \
            --entrypoint /bin/bash \
            "$IMAGE"
        ;;
    *)
        echo "Usage: $0 {build|run|stop|shell}" >&2
        exit 1
        ;;
esac