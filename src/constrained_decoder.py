import re
import json
from typing import Any, Callable
from .error import CallmeMaybeerror
from llm_sdk import Small_LLM_Model


class ConstrainedDecoder:
    """Class for the constrained decoding"""

    def __init__(
        self,
        llm: Small_LLM_Model,
        tools: dict[str, dict[str, Any]],
        max_value_tokens: int = 40,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._max_value_tokens = max_value_tokens
        self._vocab: list[str] = []
        self._max_string_tokens: int = 120

    def _load_vocab(self, size: int) -> None:
        """Stock the correspondant Token Text in a List one Time"""
        if self._vocab:
            return
        for tid in range(size):
            try:
                self._vocab.append(self._llm.decode([tid]))
            except Exception:
                self._vocab.append("")

    def _force(self, ids: list[int], text: str) -> None:
        """Force the correspondant text to be written on the Json"""
        ids.extend(self._llm.encode(text)[0].tolist())

    def _pick(self, ids: list[int], ok: Callable[[str], bool]) -> int:
        """Function that force the LLM to choose a valide name
        in the functions"""
        logits = self._llm.get_logits_from_input_ids(ids)
        self._load_vocab(len(logits))
        best_id, best_score = -1, float("-inf")
        for tid, tok in enumerate(self._vocab):
            if tok and logits[tid] > best_score and ok(tok):
                best_id, best_score = tid, logits[tid]
        if best_id < 0:
            raise CallmeMaybeerror("Aucun token valide à cette étape")
        return best_id

    def _generate_name(self, ids: list[int]) -> str:
        """ Function that Generate the name of function to use"""
        names = list(self._tools)
        partial = ""
        while True:
            def ok(tok: str) -> bool:
                if partial in names and tok == '"':
                    return True
                return any(n.startswith(partial + tok) for n in names)

            tid = self._pick(ids, ok)
            tok = self._vocab[tid]
            if tok == '"':
                return partial
            ids.append(tid)
            partial += tok

    def _extract_numbers(self, user_prompt: str) -> list[str]:
        "Function  that extract a number, used for the negatif"
        return re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", user_prompt)

    def _generate_number(
        self, ids: list[int], integer: bool, end_char: str,
        allowed: list[str],
    ) -> str:
        "Function that find the number and put them in arguments"
        pattern = r"-?\d*" if integer else r"-?\d*\.?\d*"
        candidates = [
            a for a in dict.fromkeys(allowed)
            if re.fullmatch(pattern, a)
        ]
        partial = ""

        def ok(tok: str) -> bool:
            """Function that verify if the numbers are the right candidate
            , for ambiguous questions"""
            if tok == end_char:
                if not any(c.isdigit() for c in partial):
                    return False
                return not candidates or partial in candidates
            cand = partial + tok
            if re.fullmatch(pattern, cand) is None:
                return False
            if candidates:
                return any(a.startswith(cand) for a in candidates)
            return True

        for _ in range(self._max_value_tokens):
            tid = self._pick(ids, ok)
            tok = self._vocab[tid]
            if tok == end_char:
                break
            ids.append(tid)
            partial += tok
        return partial

    def _generate_string(self, ids: list[int]) -> str:
        "Function that look for strings output"
        partial = ""
        for _ in range(self._max_string_tokens):
            def ok(tok: str) -> bool:
                return "\n" not in tok

            tid = self._pick(ids, ok)
            tok = self._vocab[tid]

            if '"' in tok:
                before = tok.split('"')[0]
                if before:
                    self._force(ids, before)
                    partial += before
                return partial

            ids.append(tid)
            partial += tok

        raise CallmeMaybeerror(f"Chaîne non terminée : {partial!r}")

    def generate(self, prompt: str, question: str) -> str:
        """ Generate the final result, with constraining"""
        ids = self._llm.encode(prompt)[0].tolist()

        self._force(ids, '{"name": "')
        name = self._generate_name(ids)
        self._force(ids, '", "parameters": {')

        params = list(self._tools[name]["parameters"].items())
        values: dict[str, Any] = {}
        for i, (pname, spec) in enumerate(params):
            sep = "" if i == 0 else ", "
            end_char = "}" if i == len(params) - 1 else ","
            ptype = spec["type"]

            if ptype == "string":
                self._force(ids, f'{sep}"{pname}": "')
                values[pname] = self._generate_string(ids)
                self._force(ids, '"')
            elif ptype in ("number", "integer"):
                self._force(ids, f'{sep}"{pname}": ')
                allowed = self._extract_numbers(question)
                raw = self._generate_number(
                    ids, ptype == "integer", end_char, allowed
                )
                try:
                    if ptype == "integer":
                        values[pname] = int(raw)
                    else:
                        values[pname] = float(raw) if "." in raw else int(raw)
                except ValueError as e:
                    raise CallmeMaybeerror(f"Nombre invalide : {raw!r}") from e
            else:
                raise CallmeMaybeerror(f"Type non géré : {ptype}")

        self._force(ids, "}}")
        return json.dumps({"name": name, "parameters": values})
