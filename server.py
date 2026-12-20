"""
server.py
=========
Pure Python stdlib HTTP server for SkillMatch AI.
Uses ThreadingHTTPServer (no Flask, no external web framework).

Endpoints
---------
GET  /                      → static/index.html
GET  /api/skills            → all skills (paginated, ?q= search)
GET  /api/occupations       → all occupations list
POST /api/recommend         → main recommendation  {skills: [...]}
POST /api/resume            → parse CV text        {text: "..."}
GET  /api/insights          → market insights
GET  /api/benchmark         → model comparison metrics
GET  /api/gap?occ=URI       → skill gap for occupation  ?skills=[...]

Runs on port 8091.
"""

import json
import logging
import os
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("skillmatch")


# ---------------------------------------------------------------------------
# Multipart form-data parser
# ---------------------------------------------------------------------------

def _parse_multipart(body: bytes, boundary: bytes):
    """
    Parse a multipart/form-data body and extract the first file part.
    Returns (file_bytes, filename) or (None, None).
    """
    delimiter = b"--" + boundary
    parts = body.split(delimiter)
    for part in parts:
        if b"Content-Disposition" not in part:
            continue
        if b'filename="' not in part:
            continue
        # Extract filename
        fname_start = part.find(b'filename="') + 10
        fname_end   = part.find(b'"', fname_start)
        filename    = part[fname_start:fname_end].decode("utf-8", errors="ignore")

        # Extract file content (after double CRLF)
        header_end = part.find(b"\r\n\r\n")
        if header_end == -1:
            header_end = part.find(b"\n\n")
            if header_end == -1:
                continue
            file_content = part[header_end + 2:].rstrip(b"\r\n--")
        else:
            file_content = part[header_end + 4:].rstrip(b"\r\n--")

        return file_content, filename
    return None, None

# ---------------------------------------------------------------------------
# Lazy-loaded singletons (initialised once on first request)
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_recommender = None
_parser = None
_data = None
_cv_extractor = None


def _get_recommender():
    global _recommender, _data
    if _recommender is None:
        with _lock:
            if _recommender is None:
                log.info("Initialising SkillMatch AI engine …")
                from recommender import get_recommender
                _recommender = get_recommender()
                _data = _recommender.data
                log.info("Pre-computing benchmark metrics …")
                try:
                    _recommender.registry.benchmark()
                except Exception as exc:
                    log.warning(f"Benchmark pre-warm failed: {exc}")
                log.info("Engine ready.")
    return _recommender


def _get_cv_extractor():
    global _cv_extractor
    if _cv_extractor is None:
        with _lock:
            if _cv_extractor is None:
                from cv_parser import get_cv_extractor
                _cv_extractor = get_cv_extractor()
    return _cv_extractor


def _get_parser():
    global _parser
    if _parser is None:
        with _lock:
            if _parser is None:
                from resume_parser import ResumeParser
                _parser = ResumeParser()
    return _parser


# ---------------------------------------------------------------------------
# Static files
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(_HERE, "static")

MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css",
    ".js": "application/javascript",
    ".json": "application/json",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


def _serve_static(path: str) -> Optional[tuple]:
    """Return (content_bytes, mime_type) or None if not found."""
    if path == "/" or path == "":
        path = "/index.html"
    fs_path = os.path.join(STATIC_DIR, path.lstrip("/"))
    if os.path.isfile(fs_path):
        ext = os.path.splitext(fs_path)[1]
        mime = MIME.get(ext, "application/octet-stream")
        with open(fs_path, "rb") as fh:
            return fh.read(), mime
    return None


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

class SkillMatchHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        log.info(f"{self.client_address[0]} - {fmt % args}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _send_json(self, data: Any, status: int = 200) -> None:
        try:
            body = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def _send_error_json(self, message: str, status: int = 400) -> None:
        try:
            self._send_json({"error": message}, status)
        except Exception:
            pass

    def _read_body(self) -> Dict:
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def _parse_qs(self) -> Dict[str, str]:
        parsed = urllib.parse.urlparse(self.path)
        return dict(urllib.parse.parse_qsl(parsed.query))

    def _path_only(self) -> str:
        return urllib.parse.urlparse(self.path).path

    # ------------------------------------------------------------------
    # CORS pre-flight
    # ------------------------------------------------------------------

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    # ------------------------------------------------------------------
    # GET
    # ------------------------------------------------------------------

    def do_GET(self):
        path = self._path_only()
        qs = self._parse_qs()

        # Static files
        if path == "/" or not path.startswith("/api"):
            result = _serve_static(path)
            if result:
                content, mime = result
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self._send_error_json("Not found", 404)
            return

        # API routes
        try:
            if path == "/api/skills":
                self._handle_skills(qs)
            elif path == "/api/occupations":
                self._handle_occupations(qs)
            elif path == "/api/insights":
                self._handle_insights()
            elif path == "/api/benchmark":
                self._handle_benchmark()
            elif path == "/api/gap":
                self._handle_gap(qs)
            elif path == "/api/health":
                self._send_json({"status": "ok"})
            else:
                self._send_error_json("Unknown endpoint", 404)
        except Exception as exc:
            log.exception("GET error")
            self._send_error_json(str(exc), 500)

    # ------------------------------------------------------------------
    # POST
    # ------------------------------------------------------------------

    def do_POST(self):
        path = self._path_only()
        try:
            if path == "/api/cv_upload":
                self._handle_cv_upload()
                return
            body = self._read_body()
            if path == "/api/recommend":
                self._handle_recommend(body)
            elif path == "/api/resume":
                self._handle_resume(body)
            elif path == "/api/career_path":
                self._handle_career_path(body)
            else:
                self._send_error_json("Unknown endpoint", 404)
        except Exception as exc:
            log.exception("POST error")
            self._send_error_json(str(exc), 500)

    # ------------------------------------------------------------------
    # API handlers
    # ------------------------------------------------------------------

    def _handle_skills(self, qs: Dict) -> None:
        """GET /api/skills?q=search&limit=50&offset=0"""
        rec = _get_recommender()
        rec.data._ensure_skill_alias_index()
        q = qs.get("q", "").lower().strip()
        limit = min(int(qs.get("limit", 100)), 500)
        offset = int(qs.get("offset", 0))

        skills = rec.data.skill_list()
        if q:
            skills = [
                s for s in skills
                if q in s["label"].casefold()
                or any(q in alias.casefold() for alias in s.get("alt_labels", []))
            ]

        total = len(skills)
        page = skills[offset: offset + limit]
        self._send_json({
            "total": total,
            "offset": offset,
            "limit": limit,
            "skills": [
                {"uri": s["uri"], "label": s["label"], "type": s["skill_type"]}
                for s in page
            ],
        })

    def _handle_occupations(self, qs: Dict) -> None:
        """GET /api/occupations?q=search&limit=100"""
        rec = _get_recommender()
        q = qs.get("q", "").lower().strip()
        limit = min(int(qs.get("limit", 200)), 1000)

        occs = rec.data.occupation_list()
        if q:
            occs = [o for o in occs if q in o["label"].lower()]

        self._send_json({
            "total": len(occs),
            "occupations": [
                {
                    "uri": o["uri"],
                    "label": o["label"],
                    "career_family": o["isco_label"],
                    "isco_group": o["isco_group"],
                }
                for o in occs[:limit]
            ],
        })

    def _handle_recommend(self, body: Dict) -> None:
        """POST /api/recommend {skills: ["python", "sql"], top_k: 10}"""
        skills_input = body.get("skills", [])
        if isinstance(skills_input, str):
            skills_input = [s.strip() for s in skills_input.split(",") if s.strip()]
        if not isinstance(skills_input, list):
            self._send_error_json("'skills' must be a list or comma-separated string")
            return

        # Sanitise: truncate list and each item length
        skills_input = [str(s)[:200].strip() for s in skills_input[:50] if str(s).strip()]
        top_k = min(int(body.get("top_k", 10)), 20)
        explain = bool(body.get("explain", True))

        if not skills_input:
            self._send_error_json("Please provide at least one skill")
            return

        rec = _get_recommender()
        results = rec.recommend(skills_input, top_k=top_k, explain=explain)
        resolution = rec.resolve_skill_inputs(skills_input)
        self._send_json({"results": results, "query_skills": skills_input, **resolution})

    def _handle_cv_upload(self) -> None:
        """
        POST /api/cv_upload
        Multipart form-data with a file field named 'cv'.
        Extracts skills from the CV and returns recommendations.
        """
        try:
            content_type = self.headers.get("Content-Type", "")
            content_length = int(self.headers.get("Content-Length", 0))

            if content_length <= 0:
                self._send_error_json("No file received")
                return

            if content_length > 10 * 1024 * 1024:  # 10 MB limit
                self._send_error_json("File too large (max 10 MB)")
                return

            raw_body = self.rfile.read(content_length)

            # Parse multipart boundary
            boundary = None
            for part in content_type.split(";"):
                part = part.strip()
                if part.startswith("boundary="):
                    boundary = part[9:].strip().strip('"').encode()
                    break

            if not boundary:
                self._send_error_json("Invalid multipart request")
                return

            # Extract file bytes and filename from multipart body
            file_bytes, filename = _parse_multipart(raw_body, boundary)

            if not file_bytes or not filename:
                self._send_error_json("No file found in request")
                return

            # Security: validate filename and extension
            import os as _os
            # Strip any path components (path traversal prevention)
            safe_filename = _os.path.basename(filename.replace("\\", "/").replace("..", ""))
            if not safe_filename:
                self._send_error_json("Invalid filename")
                return

            allowed_ext = {".pdf", ".docx", ".txt"}
            ext = _os.path.splitext(safe_filename)[1].lower()
            if ext not in allowed_ext:
                self._send_error_json(f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, TXT")
                return

            # Security: check file size again after reading
            if len(file_bytes) > 10 * 1024 * 1024:
                self._send_error_json("File too large (max 10 MB)")
                return

            # Extract skills from CV
            extractor = _get_cv_extractor()
            result    = extractor.extract_from_file(file_bytes, safe_filename)

            # Auto-recommend jobs from extracted skills
            if result["matched_skills"]:
                skill_labels = [s["label"] for s in result["matched_skills"][:20]]
                rec          = _get_recommender()
                # Use the full recommend() pipeline (includes re-ranking by match_pct)
                recs = rec.recommend(skill_labels, top_k=10, explain=False)
                recommendations = [
                    {
                        "rank":             r["rank"],
                        "occupation_uri":   r["occupation_uri"],
                        "occupation_label": r["occupation_label"],
                        "career_family":    r["career_family"],
                        "match_pct":        r["match_pct"],
                    }
                    for r in recs
                ]

                result["recommendations"] = recommendations
            else:
                result["recommendations"] = []

            self._send_json(result)

        except RuntimeError as e:
            self._send_error_json(str(e))
        except Exception as e:
            log.exception("CV upload error")
            self._send_error_json(f"Server error processing CV")

    def _handle_career_path(self, body: Dict) -> None:
        """POST /api/career_path {skills: [...], occupation_uri: "..."}"""
        skills_input = body.get("skills", [])
        occ_uri      = body.get("occupation_uri", "").strip()

        if not occ_uri:
            self._send_error_json("occupation_uri is required")
            return

        rec          = _get_recommender()
        skill_uris   = rec._resolve_skills(skills_input)
        career_path  = rec.career_path(skill_uris, occ_uri)
        self._send_json(career_path)

    def _handle_resume(self, body: Dict) -> None:
        """POST /api/resume {text: "CV text..."}"""
        text = body.get("text", "").strip()
        if not text:
            self._send_error_json("Please provide CV text")
            return
        # Limit text size (100KB max)
        if len(text) > 100_000:
            text = text[:100_000]

        parser = _get_parser()
        matched = parser.parse(text)
        sections = parser.extract_sections(text)

        self._send_json({
            "matched_skills": matched[:50],
            "skill_count": len(matched),
            "sections_found": list(sections.keys()),
        })

    def _handle_insights(self) -> None:
        """GET /api/insights"""
        rec = _get_recommender()
        insights = rec.market_insights()
        self._send_json(insights)

    def _handle_benchmark(self) -> None:
        """GET /api/benchmark"""
        rec = _get_recommender()
        # Run benchmark once; subsequent calls return cached result
        metrics = rec.registry.benchmark()
        self._send_json({"benchmark": metrics})

    def _handle_gap(self, qs: Dict) -> None:
        """GET /api/gap?occ=URI&skills=uri1,uri2,..."""
        occ_uri = qs.get("occ", "").strip()
        if not occ_uri:
            self._send_error_json("?occ= parameter required")
            return

        skills_param = qs.get("skills", "")
        skill_uris = [s.strip() for s in skills_param.split(",") if s.strip()]

        rec = _get_recommender()
        # Resolve skill labels to URIs if needed
        resolved: List[str] = []
        for s in skill_uris:
            if s in rec.data.skills:
                resolved.append(s)
            else:
                found = rec.data.find_skill_by_label(s)
                if found:
                    resolved.append(found["uri"])

        gap = rec.skill_gap_for_occupation(occ_uri, resolved)
        self._send_json(gap)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

PORT = 8091


def run_server(port: int = PORT, pre_load: bool = True) -> None:
    """Start the SkillMatch AI HTTP server."""
    if pre_load:
        log.info("Pre-loading AI models …")
        _get_recommender()
        _get_parser()
        log.info("Models loaded. Starting server …")

    server = ThreadingHTTPServer(("0.0.0.0", port), SkillMatchHandler)
    url = f"http://localhost:{port}/"
    log.info(f"SkillMatch AI server running at {url}")
    log.info("Press Ctrl+C to stop.")

    import webbrowser, threading as _t
    _t.Timer(1.2, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Shutting down …")
        server.shutdown()


if __name__ == "__main__":
    run_server()
