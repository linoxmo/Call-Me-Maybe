from llm_sdk import Small_LLM_Model
from pydantic import BaseModel, Field, PrivateAttr
from typing import Any
from .constrained_decoder import ConstrainedDecoder
import json


class ModelLoader(BaseModel):
    model_name: str = "Qwen/Qwen3-0.6B"
    max_new_tokens: int = Field(default=60, gt=0)

    _llm: Small_LLM_Model | None = PrivateAttr(default=None)

    def load(self) -> None:
        self._llm = Small_LLM_Model(self.model_name)
        print(f"Model charge : {self.model_name}")

    def _get_llm(self) -> Small_LLM_Model:
        if self._llm is None:
            raise RuntimeError("Call load() before testing the model")
        return self._llm

    def test_encode_decode(self, text: str) -> None:
        llm = self._get_llm()
        ids = llm.encode(text)
        print("Tokens :", ids[0].tolist())
        print("Decode :", llm.decode(ids[0]))

    def test_logits(self, text: str) -> None:
        llm = self._get_llm()
        # la méthode attend une list[int]
        ids = llm.encode(text)[0].tolist()
        logits = llm.get_logits_from_input_ids(ids)
        best_id = max(range(len(logits)), key=logits.__getitem__)
        print(f"Taille du vocabulaire : {len(logits)}")
        print(
            f"Token le plus probable : {best_id} -> {llm.decode([best_id])!r}")

    def generate_json(self, prompt: str) -> str:
        """Gluttonous generation: take the maxe value of token
        at every step"""
        llm = self._get_llm()
        ids = llm.encode(prompt)[0].tolist()
        prompt_len = len(ids)
        depth = 0
        started = False

        for _ in range(self.max_new_tokens):
            logits = llm.get_logits_from_input_ids(ids)
            next_id = max(range(len(logits)), key=logits.__getitem__)
            ids.append(next_id)

            piece = llm.decode([next_id])
            for ch in piece:
                if ch == "{":
                    depth += 1
                    started = True
                elif ch == "}":
                    depth -= 1
            if started and depth == 0:
                break

        return llm.decode(ids[prompt_len:])

    def build_decoder(
        self, tools: dict[str, dict[str, Any]]
    ) -> ConstrainedDecoder:
        return ConstrainedDecoder(self._get_llm(), tools)


class PromptBuilder(BaseModel):
    tools: dict[str, dict[str, Any]]

    def _example(self) -> str:
        """Exemple construit à partir de la première vraie fonction."""
        samples: dict[str, Any] = {
            "string": "example", "number": 1.5, "integer": 1, "boolean": True,
        }
        name, spec = next(iter(self.tools.items()))
        params = {
            p: samples.get(s["type"], "example")
            for p, s in spec["parameters"].items()
        }
        return json.dumps({"name": name, "parameters": params})

    def build(self, user_prompt: str) -> str:
        tools_json = json.dumps(self.tools, indent=2)
        return (
            "You are a function calling system. "
            "Choose one function from the list and extract its arguments.\n"
            "Available functions:\n"
            f"{tools_json}\n\n"
            "Answer with one JSON object, as in the example.\n"
            f"Example answer: {self._example()}\n\n"
            f"User: {user_prompt}\n"
            "Answer: "
            "Rules:\n"
            "- Copy string arguments exactly from the user's message.\n"
            "- Regular expressions use Python syntax: "
            "[0123456789] matches numbers, "
            "[aeiouAEIOU] matches vowels, \\w+ matches words.\n"
            "- Keep arguments short: a regex is one pattern, a "
            "- complex caracters must be written, asterix = *"
            "replacement is one short string.\n\n"
        )
