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

    def _examples(self) -> str:
        known: list[tuple[str, str, dict[str, Any]]] = [
            (
                "fn_add_numbers",
                "I bought 5 apples. What is the sum of 12 and 30?",
                {"a": 12, "b": 30},
            ),
            (
                "fn_add_numbers",
                "What is the sum of -1 and -1",
                {"a": -1, "b": -1},
            ),
            (
                "fn_get_square_root",
                "There are 4 people here. What is the square root of 144?",
                {"a": 144},
            ),
            (
                "fn_greet",
                "Greet Maria, she is 30 years old.",
                {"name": "Maria"},
            ),
        ]

        lines = [
            f"User: {question}\n"
            f"Answer: {json.dumps({'name': name, 'parameters': params})}"
            for name, question, params in known
            if name in self.tools
        ]

        return "\n\n".join(lines)

    def build(self, user_prompt: str) -> str:
        tools_json = json.dumps(self.tools, indent=2)
        return (
            "You are a function calling system. "
            "Choose one function from the list and extract its arguments.\n\n"
            "Available functions:\n"
            f"{tools_json}\n\n"
            "Rules:\n"
            "- Copy string arguments exactly from the user's message.\n"
            "- For numbers, use only the numbers the question asks about. "
            "Ignore numbers that are only background information.\n"
            "- Regular expressions use Python syntax: "
            "[0123456789] matches numbers, "
            "[aeiouAEIOU] matches vowels, \\w+ matches words.\n"
            "- To match all numbers or digits, use the regex [0-9]+ "
            "(never a specific number).\n"
            "- To remove something, use an empty replacement string.\n"
            "- Keep arguments short: a regex is one pattern, "
            "a replacement is one short string.\n"
            "- Write special characters literally, for example asterisk = *"
            ".\n\n"
            "Examples:\n"
            f"{self._examples()}\n\n"
            f"User: {user_prompt}\n"
            "Answer: "
        )
