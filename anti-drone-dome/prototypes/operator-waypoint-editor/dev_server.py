"""Serve the offline waypoint editor with explicit host/port arguments."""

import argparse
import http.server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7100)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    handler = http.server.SimpleHTTPRequestHandler
    with http.server.ThreadingHTTPServer((args.host, args.port), handler) as server:
        print(f"Waypoint editor: http://{args.host}:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
