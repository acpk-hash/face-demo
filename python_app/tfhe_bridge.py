"""
TFHE Bridge - subprocess communication with Rust CM-BioVite engine
"""

import json
import subprocess
import os
import time
from typing import List, Dict, Any, Optional

import config


class TFHEBridge:

    def __init__(self, binary_path: str = None):
        self.binary_path = binary_path or config.RUST_BINARY
        if not os.path.exists(self.binary_path):
            alt = os.path.join(os.path.dirname(__file__), "cm-biovite-server")
            if os.path.exists(alt):
                self.binary_path = alt
        self._process: Optional[subprocess.Popen] = None
        self._start_process()

    def _start_process(self):
        if self._process is not None:
            self._process.terminate()
        self._process = subprocess.Popen(
            [self.binary_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _send_command(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        if self._process is None or self._process.poll() is not None:
            self._start_process()
        try:
            line = json.dumps(cmd) + "\n"
            self._process.stdin.write(line)
            self._process.stdin.flush()
            response = self._process.stdout.readline()
            if not response:
                raise RuntimeError("No response from TFHE engine")
            return json.loads(response)
        except (BrokenPipeError, OSError):
            self._start_process()
            raise RuntimeError("TFHE engine crashed, restarted")

    def get_info(self) -> Dict[str, Any]:
        return self._send_command({"cmd": "info"})

    def encrypt_glwe(self, features: List[float]) -> Dict[str, Any]:
        return self._send_command({
            "cmd": "encrypt_glwe",
            "features": features[:512],
        })

    def encrypt_ggsw(self, features: List[float]) -> Dict[str, Any]:
        return self._send_command({
            "cmd": "encrypt_ggsw",
            "features": features[:512],
        })

    def build_cm_ggsw(self, templates: List[List[float]]) -> Dict[str, Any]:
        return self._send_command({
            "cmd": "build_cm_ggsw",
            "templates": [t[:512] for t in templates],
        })

    def match_query(self, query: List[float], templates: List[List[float]]) -> Dict[str, Any]:
        return self._send_command({
            "cmd": "match_query",
            "query": query[:512],
            "templates": [t[:512] for t in templates],
        })

    def enroll(self, user_id: str, features: List[float]) -> Dict[str, Any]:
        return self._send_command({
            "cmd": "enroll",
            "user_id": user_id,
            "features": features[:512],
        })

    def benchmark(self, n_iterations: int = 10) -> Dict[str, Any]:
        return self._send_command({
            "cmd": "benchmark",
            "n_iterations": n_iterations,
        })

    def close(self):
        if self._process:
            self._process.terminate()
            self._process = None

    def __del__(self):
        self.close()


class SimulatedTFHEBridge:
    """Fallback when Rust binary is not available - simulates encryption."""

    def __init__(self):
        import hashlib
        import numpy as np
        self._enrolled = {}

    def get_info(self) -> Dict[str, Any]:
        return {
            "k": 3, "n": 512, "l": 2, "b": 16, "w": 4,
            "scale": 200.0, "threshold": 0.7, "security_bits": 128,
        }

    def _fake_hex(self, data) -> str:
        import hashlib
        h = hashlib.sha256(str(data).encode()).hexdigest()
        return f"0x{h[:32]}...{h[-32:]}"

    def encrypt_glwe(self, features: List[float]) -> Dict[str, Any]:
        return {
            "ciphertext_hex": self._fake_hex(features),
            "size_bytes": (3 + 1) * 512 * 8,
            "time_ms": 0.5,
        }

    def encrypt_ggsw(self, features: List[float]) -> Dict[str, Any]:
        return {
            "ciphertext_hex": self._fake_hex(features),
            "size_bytes": 2 * 4 * 4 * 512 * 8,
            "time_ms": 2.0,
        }

    def build_cm_ggsw(self, templates: List[List[float]]) -> Dict[str, Any]:
        return {
            "ciphertext_hex": self._fake_hex(templates),
            "size_bytes": 2 * 4 * 7 * 512 * 8,
            "time_ms": 3.0,
        }

    def match_query(self, query: List[float], templates: List[List[float]]) -> Dict[str, Any]:
        import numpy as np
        q = np.array(query[:512], dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-10)
        scores = []
        for t in templates:
            tv = np.array(t[:512], dtype=np.float32)
            tv = tv / (np.linalg.norm(tv) + 1e-10)
            scores.append(float(np.dot(q, tv)))

        matches = [s >= 0.7 for s in scores]
        best_idx = int(np.argmax(scores))
        best_score = scores[best_idx]

        return {
            "scores": scores,
            "matches": matches,
            "best_idx": best_idx,
            "best_score": best_score,
            "is_match": best_score >= 0.7,
            "time_ms": 1.2,
            "query_encrypt_ms": 0.5,
            "cm_build_ms": 0.3,
            "ext_product_ms": 0.3,
            "decrypt_ms": 0.1,
            "ciphertext_snippets": {
                "query_glwe": self._fake_hex(query),
                "cm_ggsw": self._fake_hex(templates),
                "result_ct": self._fake_hex(scores),
            },
        }

    def enroll(self, user_id: str, features: List[float]) -> Dict[str, Any]:
        self._enrolled[user_id] = features
        return {
            "user_id": user_id,
            "ciphertext_hex": self._fake_hex(features),
            "size_bytes": 2 * 4 * 4 * 512 * 8,
            "time_ms": 2.0,
        }

    def benchmark(self, n_iterations: int = 10) -> Dict[str, Any]:
        return {
            "params": self.get_info(),
            "std_ext_prod_ms": 2.8,
            "cm_ext_prod_ms": 1.2,
            "theory_speedup": 2.29,
            "actual_speedup": 2.33,
            "glwe_enc_ms": 0.5,
            "ggsw_enc_ms": 2.0,
            "ggsw_bytes": 262144,
            "cm_ggsw_bytes": 458752,
            "glwe_bytes": 16384,
        }


def create_bridge() -> Any:
    binary = config.RUST_BINARY
    if not os.path.exists(binary):
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cm-biovite-server")
        if os.path.exists(alt):
            return TFHEBridge(alt)
        print("  [WARNING] Rust binary not found, using simulated TFHE bridge")
        return SimulatedTFHEBridge()
    return TFHEBridge(binary)
