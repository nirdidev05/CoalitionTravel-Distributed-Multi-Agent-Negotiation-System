"""HTTP client of the interface for the CoalitionTravel API (final mission, P6).

The interface holds no business logic: every figure it shows comes from one of these calls. A failure is
an ``ApiError`` carrying what the API said (status, explanation, remedy) so the page can show it as it
is; an unreachable API is an ``ApiError`` too, with the command that starts the backend.
"""

from typing import Any

import httpx

BACKEND_COMMAND = "uvicorn coalition_travel.api.app:app --host 127.0.0.1 --port 8000"


class ApiError(Exception):
    def __init__(
        self, status: int, detail: str, remedy: str | None = None, code: str | None = None
    ):
        super().__init__(detail)
        self.status, self.detail, self.remedy, self.code = status, detail, remedy, code


class ApiClient:
    def __init__(self, base_url: str, http=None, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        # ``http`` is any httpx-compatible client (the tests pass the API's own TestClient)
        self._http = http or httpx.Client(base_url=self.base_url, timeout=timeout)

    def _request(self, method: str, path: str, **options) -> httpx.Response:
        try:
            response = self._http.request(method, path, **options)
        except httpx.HTTPError as exc:
            raise ApiError(
                0,
                f"Le backend est injoignable à l'adresse {self.base_url} ({type(exc).__name__}).",
                f"Démarrez-le : {BACKEND_COMMAND}",
                "BackendUnreachable",
            ) from exc
        if response.status_code >= 400:
            try:
                body = response.json()
            except ValueError:
                body = {}
            detail = body.get("detail", response.text[:300])
            if isinstance(detail, list):  # FastAPI validation errors
                detail = "; ".join(
                    f"{'.'.join(map(str, d.get('loc', [])))} : {d.get('msg')}" for d in detail
                )
            raise ApiError(response.status_code, str(detail), body.get("remedy"), body.get("code"))
        return response

    def _json(self, method: str, path: str, **options) -> Any:
        return self._request(method, path, **options).json()

    # --- system ---------------------------------------------------------------------------------
    def health(self):
        return self._json("GET", "/health")

    def dashboard(self):
        return self._json("GET", "/dashboard")

    def models(self):
        return self._json("GET", "/models")

    def verify_model(self, deep: bool = False):
        return self._json("GET", "/models/verify", params={"deep": deep})

    def catalog(self):
        return self._json("GET", "/catalog")

    def examples(self):
        return self._json("GET", "/examples")

    # --- model, dialogue, simulation ------------------------------------------------------------
    def llm_test(self, text: str, reference_date: str | None = None):
        return self._json(
            "POST", "/llm/test", json={"text": text, "reference_date": reference_date}
        )

    def start_session(self, text: str, reference_date: str | None = None):
        return self._json(
            "POST", "/sessions", json={"text": text, "reference_date": reference_date}
        )

    def answer(self, session_id: str, text: str):
        return self._json("POST", f"/sessions/{session_id}/answer", json={"text": text})

    def simulate(self, session_id: str, *, compare_solvers: bool = True):
        body = {"confirm": True, "compare_solvers": compare_solvers}
        return self._json("POST", f"/sessions/{session_id}/simulate", json=body)

    # --- history --------------------------------------------------------------------------------
    def runs(self, limit: int = 100, kind: str | None = None):
        return self._json(
            "GET", "/runs", params={"limit": limit, **({"kind": kind} if kind else {})}
        )

    def run(self, run_id: str):
        return self._json("GET", f"/runs/{run_id}")

    def delete_run(self, run_id: str):
        return self._json("DELETE", f"/runs/{run_id}")

    def export_json(self) -> bytes:
        return self._request("GET", "/exports/runs.json").content

    def export_csv(self, what: str) -> bytes:
        return self._request("GET", f"/exports/{what}.csv").content

    # --- documents ------------------------------------------------------------------------------
    def rag_status(self):
        return self._json("GET", "/rag/status")

    def rag_documents(self):
        return self._json("GET", "/rag/documents")

    def rag_chunks(self, document_id: str):
        return self._json("GET", f"/rag/documents/{document_id}/chunks")

    def rag_add(self, document_id: str, text: str):
        return self._json("POST", "/rag/documents", json={"document_id": document_id, "text": text})

    def rag_upload(self, name: str, data: bytes):
        return self._json("POST", "/rag/upload", files={"file": (name, data)})

    def rag_corpus(self):
        return self._json("POST", "/rag/corpus")

    def rag_delete(self, document_id: str):
        return self._json("DELETE", f"/rag/documents/{document_id}")

    def rag_search(self, query: str, top_k: int, min_score: float | None):
        params = {
            "q": query,
            "top_k": top_k,
            **({} if min_score is None else {"min_score": min_score}),
        }
        return self._json("GET", "/rag/search", params=params)

    def rag_answer(self, question: str, top_k: int, min_score: float | None):
        body = {"question": question, "top_k": top_k, "min_score": min_score}
        return self._json("POST", "/rag/answer", json=body)
