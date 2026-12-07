from pathlib import Path
from pydantic import BaseModel, PrivateAttr
from typing import Any
import json
from .error import CallmeMaybeerror


class OutputWriter(BaseModel):
    """ Class that generate the ouput of the code"""
    output_dir: Path = Path("data/output")
    filename: str = "function_calling_results.json"

    _results: list[dict[str, Any]] = PrivateAttr(default_factory=list)

    def add(self, prompt: str, raw_output: str) -> None:
        """Parth the model output and add this output to the results"""
        try:
            call = json.loads(raw_output)
            self._results.append({
                "prompt": prompt,
                "name": call["name"],
                "parameters": call["parameters"],
            })
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            raise CallmeMaybeerror(
                f"Sortie du modèle invalide : {raw_output!r} ({e})"
            ) from e

    def save(self) -> Path:
        """Wright all results in data/output"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / self.filename
        with path.open("w", encoding="utf-8") as f:
            json.dump(self._results, f, indent=2, ensure_ascii=False)
        return path
