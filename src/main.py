from llm_sdk import Small_LLM_Model
from pydantic import BaseModel, Field, PrivateAttr
from Jsonvalidator import App
from typing import Any
import json

class CallmeMaybeerror(Exception):
    pass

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
        ids = llm.encode(text)[0].tolist()     # la méthode attend une list[int]
        logits = llm.get_logits_from_input_ids(ids)
        best_id = max(range(len(logits)), key=logits.__getitem__)
        print(f"Taille du vocabulaire : {len(logits)}")
        print(f"Token le plus probable : {best_id} -> {llm.decode([best_id])!r}")

    def generate_json(self, prompt: str) -> str:
            """Génération gloutonne : à chaque étape, on prend le token au logit maximal."""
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

class PromptBuilder(BaseModel):
    app: App = App()
    app.run()
    tools: dict[str, dict[str, Any]] = app.get_functions_by_name()

    def build(self, user_prompt: str) -> str:
        tools_json = json.dumps(self.tools, indent=2)
        return (
            "You are a function calling system. "
            "Choose one function from the list and extract its arguments.\n"
            "Available functions:\n"
            f"{tools_json}\n\n"
            "Write the answer as the Example is set, no more, no less"
            "Example:\n"
            "User: What is the sum of 40 and 2?\n"
            'Answer: {"name": "add_numbers", '
            '"parameters": {"a": 40, "b": 2}}\n\n'
            f"User: {user_prompt}\n"
            "Answer: {{"
        )



if __name__ == '__main__':
    try:
        tester = ModelLoader()
        tester.load()
        prompt = PromptBuilder()
        print(tester.generate_json(prompt.build("What is the sum of 2 + 3")))
    except CallmeMaybeerror as e:
        print(e)

    